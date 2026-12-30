"""Execution guard, M2a.4b (milestone 3, stage 2a; research doc 13.13): run_guarded against real PostgreSQL.

The session database of tests/conftest.py (all migrations, the least-privilege bm_twin login). Each test
inserts its own synthetic building, models, twin model and ACTIVE pairing (synthetic uuids, building
b-syn), writes synthetic artefacts below the test artefact root, approves them in a monkeypatched
manifest, and removes all of it afterwards. The real load_verified reads those files. Locks are observed
from separate connections (FOR UPDATE NOWAIT probes, blocked writers, pg_blocking_pids), never inferred
from SQL text. No real model id, artefact, hash or production row is used.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType

import joblib
import psycopg
import pytest
from psycopg.types.json import Jsonb

from bm_common import db
from bm_common.problems import ApiError
from twin import execution_guard as eg
from twin import manifest, verified_loader
from twin.execution_guard import CompatiblePairing, run_guarded
from tests.test_bundle_validation import BUILDING, CV, THERMAL_ID, TV
from tests.test_execution_guard import (CONTROL_ID, OTHER_ID, PAIRING_ID, SCORED, c_entry, control_raw, t_entry,
                                        thermal_raw)

# The rows run_guarded locks, in its fixed order.
ORDER = [("twin.model_pairing", PAIRING_ID), ("ml.model", THERMAL_ID), ("twin.twin_model", THERMAL_ID),
         ("ml.model", CONTROL_ID)]
TOUCH = {"twin.model_pairing": "note = note", "ml.model": "metrics = metrics", "twin.twin_model": "version = version"}
WAIT = 5.0                                                               # bound for every wait on another thread


class SpyConn:
    """Delegates to the guard's real connection and records rollback / commit / close."""

    def __init__(self, conn, events):
        self._conn, self.events, self.pid = conn, events, conn.info.backend_pid

    def execute(self, *args, **kwargs):
        return self._conn.execute(*args, **kwargs)

    def rollback(self):
        self.events.append((self.pid, "rollback"))
        self._conn.rollback()

    def commit(self):
        self.events.append((self.pid, "commit"))
        self._conn.commit()

    def close(self):
        self.events.append((self.pid, "close"))
        self._conn.close()

    @property
    def closed(self):
        return self._conn.closed


class Guarded:
    """One synthetic, ACTIVE pairing in the session database, with helpers to observe it."""

    def __init__(self, pg, admin):
        self.pg, self.admin = pg, admin
        self.events: list[tuple] = []
        self.pids: list[int] = []
        self.exits: list[bool] = []

    def other(self, autocommit: bool = False) -> psycopg.Connection:
        return psycopg.connect(host=self.pg["host"], port=self.pg["port"], user="postgres", password="postgres",
                               dbname="buildingmind", autocommit=autocommit)

    def locked(self, table: str, key: str) -> bool:
        """True if another transaction holds a lock on the row that conflicts with FOR UPDATE."""
        with self.other() as conn:
            try:
                conn.execute(f"SELECT 1 FROM {table} WHERE id = %s FOR UPDATE NOWAIT", (key,))
                return False
            except psycopg.errors.LockNotAvailable:
                return True
            finally:
                conn.rollback()

    def write_blocked(self, table: str, key: str) -> bool:
        """True if a no-op UPDATE of the row times out on a lock (200 ms). Never commits."""
        with self.other() as conn:
            try:
                conn.execute("SET LOCAL lock_timeout = '200ms'")
                conn.execute(f"UPDATE {table} SET {TOUCH[table]} WHERE id = %s", (key,))
                return False
            except psycopg.errors.LockNotAvailable:
                return True
            finally:
                conn.rollback()

    def locks(self) -> list[bool]:
        return [self.locked(t, k) for t, k in ORDER]

    def twin_backends(self) -> int:
        return self.admin.execute("SELECT count(*) FROM pg_stat_activity WHERE usename = 'bm_twin'").fetchone()[0]

    def all_closed(self, timeout: float = WAIT) -> bool:
        """No connection of the service is left. PostgreSQL ends a session a moment after the client has closed it, so
        this waits for zero; a connection that is really still open stays counted and makes it False."""
        return wait_for(lambda: self.twin_backends() == 0, timeout)

    def state(self, pid: int) -> str | None:
        row = self.admin.execute("SELECT state FROM pg_stat_activity WHERE pid = %s", (pid,)).fetchone()
        return None if row is None else row[0]

    def blocked_by(self, pid: int) -> list[int]:
        return [r[0] for r in self.admin.execute(
            "SELECT pid FROM pg_stat_activity WHERE %s = ANY(pg_blocking_pids(pid))", (pid,)).fetchall()]

    def sql(self, statement: str, *params) -> None:
        self.admin.execute(statement, params)

    def assert_clean(self) -> None:
        """Every guard connection rolled back and closed (never committed), nothing left locked or open."""
        assert self.pids and all(self.exits)
        for pid in self.pids:
            calls = [e for p, e in self.events if p == pid]
            assert "commit" not in calls and "rollback" in calls and calls[-1] == "close", calls
        assert self.all_closed()
        assert self.locks() == [False] * 4


def wait_for(condition, timeout: float = WAIT) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture()
def guarded(env, pg, monkeypatch, caplog):
    admin = env
    root = Path(os.environ["BM_ARTEFACT_ROOT"])
    g = Guarded(pg, admin)
    created_building = admin.execute(
        "INSERT INTO core.building (id, name, timezone) VALUES (%s, 'Synthetic', 'Europe/Zurich') "
        "ON CONFLICT DO NOTHING RETURNING id", (BUILDING,)).fetchone() is not None
    digests = {}
    for model_id, bundle in ((THERMAL_ID, thermal_raw()), (CONTROL_ID, control_raw("m2.1"))):
        path = root / "models" / "digital-twin" / model_id / "model.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, path, compress=3)
        digests[model_id] = hashlib.sha256(path.read_bytes()).hexdigest()
    g.root, g.digests = root, digests
    g.t_entry, g.c_entry = t_entry(artefact_sha256=digests[THERMAL_ID]), c_entry(artefact_sha256=digests[CONTROL_ID])
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS",
                        MappingProxyType({THERMAL_ID: g.t_entry, CONTROL_ID: g.c_entry}))
    try:
        for model_id, name, version, algorithm, metrics in (
                (THERMAL_ID, f"{BUILDING}-twin-rc", TV, "rc", {"kind": "thermal", "test_scored_at": SCORED}),
                (CONTROL_ID, f"{BUILDING}-twin-control", CV, "pi",
                 {"kind": "control", "test_scored_at": SCORED, "protocol": "m2.1", "thermal_model_id": THERMAL_ID})):
            admin.execute("""INSERT INTO ml.model (id, module, building_id, name, version, algorithm, status, metrics,
                                                   artefact_uri, artefact_sha256, trained_at)
                             VALUES (%s, 'digital-twin', %s, %s, %s, %s, 'READY', %s, %s, %s, now())""",
                          (model_id, BUILDING, name, version, algorithm, Jsonb(metrics),
                           f"models/digital-twin/{model_id}/model.joblib", digests[model_id]))
        admin.execute("INSERT INTO twin.twin_model (id, building_id, backend, version) "
                      "VALUES (%s, %s, 'DATA_DRIVEN', %s)",
                      (THERMAL_ID, BUILDING, TV))
        admin.execute("""INSERT INTO twin.model_pairing (id, building_id, thermal_model_id, control_model_id, status,
                                                         protocol, composed_at, activated_at, note, created_by)
                         VALUES (%s, %s, %s, %s, 'ACTIVE', 'm2.1', now(), now(), 'synthetic', 'test')""",
                      (PAIRING_ID, BUILDING, THERMAL_ID, CONTROL_ID))

        real_connect = db.connect

        @contextmanager
        def spy(*args, **kwargs):
            with real_connect(*args, **kwargs) as conn:
                proxy = SpyConn(conn, g.events)
                g.pids.append(proxy.pid)
                yield proxy
                g.exits.append(conn.closed)                       # closed before psycopg's exit: no commit

        monkeypatch.setattr(db, "connect", spy)
        caplog.set_level(logging.WARNING)                         # every logger: leaks are checked in all
        g.caplog = caplog
        yield g
    finally:
        admin.execute("DELETE FROM twin.model_pairing WHERE building_id = %s", (BUILDING,))
        admin.execute("DELETE FROM twin.twin_model WHERE building_id = %s", (BUILDING,))
        admin.execute("DELETE FROM ml.model WHERE building_id = %s", (BUILDING,))
        if created_building:
            admin.execute("DELETE FROM core.building WHERE id = %s", (BUILDING,))
        for model_id in (THERMAL_ID, CONTROL_ID):
            shutil.rmtree(root / "models" / "digital-twin" / model_id, ignore_errors=True)


def refused(g: Guarded, reason: str, fn=None, pairing: str = PAIRING_ID, code: str = "MODEL_NOT_READY") -> None:
    calls = []
    g.caplog.clear()
    with pytest.raises(ApiError) as exc:
        run_guarded(pairing, fn or calls.append)
    err = exc.value
    detail = eg.GUARD_DETAIL if code == "MODEL_NOT_READY" else eg.DB_DETAIL
    assert (err.code, err.detail, err.errors, err.extra) == (code, detail, [], {})
    assert err.__cause__ is None and err.__context__ is None
    for secret in (PAIRING_ID, THERMAL_ID, CONTROL_ID, BUILDING, *g.digests.values(), str(g.root)):
        assert secret not in f"{err!r} {err} {vars(err)}"
    assert calls == []
    messages = [r.getMessage() for r in g.caplog.records if r.name == eg.__name__]
    assert f"execution guard refused: {reason}" in messages, messages
    leak_check(g)


def leak_check(g: Guarded) -> None:
    """No log record of any logger (guard, loader, validator, psycopg) names an id, building, digest,
    path, SQL or database error text, in its message or attached exception."""
    secrets = (PAIRING_ID, THERMAL_ID, CONTROL_ID, BUILDING, *g.digests.values(), str(g.root), "SELECT",
               "FOR SHARE", "lock timeout", "tuple", "ml.model", "model_pairing", "twin_model")
    for record in g.caplog.records:
        text = record.getMessage() + (logging.Formatter().formatException(record.exc_info) if record.exc_info else "")
        for secret in secrets:
            assert secret not in text, (record.name, secret)


# ---------------------------------------------------------------- success, locks held during fn

def test_guarded_run_holds_shared_locks_on_all_four_rows_during_fn(guarded):
    g = guarded
    seen = {}

    def fn(pair):
        guard_pid = g.pids[-1]
        seen["state"] = g.state(guard_pid)
        seen["preflight_closed"] = g.state(g.pids[0]) is None
        seen["locks"] = g.locks()
        seen["writes"] = [g.write_blocked(t, k) for t, k in ORDER]
        seen["pair"] = pair
        return "result"

    assert g.locks() == [False] * 4
    assert run_guarded(PAIRING_ID, fn) == "result"
    assert seen["state"] == "idle in transaction"                 # the locked transaction is open during fn
    assert seen["preflight_closed"] is True
    assert seen["locks"] == [True] * 4
    assert seen["writes"] == [True] * 4
    pair = seen["pair"]
    assert type(pair) is CompatiblePairing and pair.thermal.model == g.t_entry and pair.control.model == g.c_entry
    assert pair.snapshot.pairing_id == PAIRING_ID and pair.snapshot.protocol == "m2.1"
    assert len(g.pids) == 2
    g.assert_clean()                                                # released after fn returned
    row = g.admin.execute("SELECT status, note FROM twin.model_pairing WHERE id = %s", (PAIRING_ID,)).fetchone()
    assert row == ("ACTIVE", "synthetic")


def test_locks_are_released_after_fn_raises(guarded):
    g = guarded
    boom = RuntimeError("callback failure")
    held = []

    def fn(pair):
        held.append(g.locks())
        raise boom

    with pytest.raises(RuntimeError) as exc:
        run_guarded(PAIRING_ID, fn)
    assert exc.value is boom and held == [[True] * 4]
    g.assert_clean()


def test_locks_are_released_after_an_interrupt_in_fn(guarded):
    g = guarded

    def fn(pair):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_guarded(PAIRING_ID, fn)
    g.assert_clean()


def test_a_writer_waits_for_fn_and_proceeds_after_it(guarded):
    """A status change of the control model blocks on the guard's FOR SHARE lock until fn returns."""
    g = guarded
    observed = {}

    def writer():
        with g.other() as conn:
            conn.execute("SET LOCAL lock_timeout = '10s'")
            conn.execute("UPDATE ml.model SET status = 'RETIRED' WHERE id = %s", (CONTROL_ID,))
            observed["done_at"] = time.monotonic()

    pool = ThreadPoolExecutor(1)                                       # outlives fn: the writer waits for it

    def fn(pair):
        guard_pid = g.pids[-1]
        observed["future"] = pool.submit(writer)
        observed["blocked"] = wait_for(lambda: bool(g.blocked_by(guard_pid)))
        observed["not_done"] = not observed["future"].done()
        observed["returned_at"] = time.monotonic()
        return "ok"

    try:
        assert run_guarded(PAIRING_ID, fn) == "ok"
        observed["future"].result(timeout=WAIT)
    finally:
        pool.shutdown(wait=True)
    assert observed["blocked"] and observed["not_done"] and observed["done_at"] >= observed["returned_at"]
    status = g.admin.execute("SELECT status FROM ml.model WHERE id = %s", (CONTROL_ID,)).fetchone()[0]
    assert status == "RETIRED"                                         # applied once the locks were released
    g.assert_clean()


def test_a_second_guarded_run_is_not_blocked_by_the_first(guarded):
    """Shared locks: a nested guarded run of the same pairing (other connections) succeeds while fn runs."""
    g = guarded

    def outer(pair):
        return run_guarded(PAIRING_ID, lambda inner: (pair.snapshot == inner.snapshot, len(g.pids)))

    assert run_guarded(PAIRING_ID, outer) == (True, 4)
    g.assert_clean()


def test_the_open_connection_check_sees_a_connection_left_open(guarded):
    with db.connect():
        assert not guarded.all_closed(timeout=0.5)
    assert guarded.all_closed()


def test_no_guard_connection_is_open_while_artefacts_load(guarded, monkeypatch):
    g = guarded
    real = verified_loader.load_verified
    during = []

    def load(model_id):
        during.append((model_id, g.all_closed(), g.locks()))
        return real(model_id)

    monkeypatch.setattr(verified_loader, "load_verified", load)
    run_guarded(PAIRING_ID, lambda pair: None)
    assert during == [(THERMAL_ID, True, [False] * 4), (CONTROL_ID, True, [False] * 4)]
    g.assert_clean()


# ---------------------------------------------------------------- lock order and timeout

@pytest.mark.parametrize("held", range(4), ids=[f"{t}:{k[:4]}" for t, k in ORDER])
def test_rows_are_locked_in_the_fixed_order(guarded, held):
    """Another transaction holds row `held` FOR UPDATE: the guard waits there, holding every earlier row
    and none of the later ones."""
    g = guarded
    table, key = ORDER[held]
    calls = []
    blocker = g.other()
    pool = ThreadPoolExecutor(1)
    try:
        blocker.execute(f"SELECT 1 FROM {table} WHERE id = %s FOR UPDATE", (key,))
        blocker_pid = blocker.info.backend_pid
        future = pool.submit(run_guarded, PAIRING_ID, calls.append)
        assert wait_for(lambda: bool(g.blocked_by(blocker_pid)), timeout=2.5)
        before = [g.locked(t, k) for t, k in ORDER[:held]]
        after = [g.locked(t, k) for t, k in ORDER[held + 1:]]
        assert calls == []
        blocker.rollback()
        future.result(timeout=WAIT)
    finally:
        blocker.rollback()                                             # release first: the guard never hangs
        blocker.close()
        pool.shutdown(wait=True)
    assert before == [True] * held and after == [False] * (3 - held)
    assert len(calls) == 1                                             # released in time: the run went on
    g.assert_clean()


def test_lock_timeout_refuses_after_three_seconds(guarded):
    g = guarded
    blocker = g.other()
    pool = ThreadPoolExecutor(1)
    try:
        blocker.execute("SELECT 1 FROM ml.model WHERE id = %s FOR UPDATE", (CONTROL_ID,))
        started = time.monotonic()
        # bounded: a guard without a lock timeout would wait for the blocker forever
        pool.submit(refused, g, "lock_timeout").result(timeout=10)
        elapsed = time.monotonic() - started
        earlier = [g.locked(t, k) for t, k in ORDER[:3]]
    finally:
        blocker.rollback()
        blocker.close()
        pool.shutdown(wait=True)
    assert 2.9 <= elapsed < 8.0, elapsed
    assert earlier == [False] * 3                                      # the refused run released its locks
    g.assert_clean()
    assert run_guarded(PAIRING_ID, lambda pair: "recovered") == "recovered"   # M2a.4c: usable again at once


# ---------------------------------------------------------------- changes between the preflight and the lock

def _between(monkeypatch, action) -> None:
    real = verified_loader.load_verified

    def load(model_id):
        if model_id == THERMAL_ID:
            action()
        return real(model_id)
    monkeypatch.setattr(verified_loader, "load_verified", load)


CHANGES = {
    "pairing_retired": (["UPDATE twin.model_pairing SET status = 'RETIRED' WHERE id = %s"], PAIRING_ID,
                        "pairing_inactive"),
    "pairing_reactivated": (["UPDATE twin.model_pairing SET status = 'RETIRED' WHERE id = %s",
                             "UPDATE twin.model_pairing SET status = 'ACTIVE', activated_at = now() + interval '1 s' "
                             "WHERE id = %s"], PAIRING_ID, "changed"),
    "pairing_deleted": (["DELETE FROM twin.model_pairing WHERE id = %s"], PAIRING_ID, "pairing_missing"),
    "thermal_retired": (["UPDATE ml.model SET status = 'RETIRED' WHERE id = %s"], THERMAL_ID, "model_status"),
    "thermal_activated": (["UPDATE ml.model SET status = 'ACTIVE' WHERE id = %s"], THERMAL_ID, "changed"),
    "control_failed": (["UPDATE ml.model SET status = 'FAILED' WHERE id = %s"], CONTROL_ID, "model_status"),
    "thermal_rescored": (["UPDATE ml.model SET metrics = metrics || '{\"test_scored_at\": \"2026-02-02T00:00:00\"}' "
                          "WHERE id = %s"], THERMAL_ID, "changed"),
    "control_unscored": (["UPDATE ml.model SET metrics = metrics - 'test_scored_at' WHERE id = %s"], CONTROL_ID,
                         "not_test_scored"),
    "twin_version": (["UPDATE twin.twin_model SET version = 'rc-20260101000000-ffffffff' WHERE id = %s"], THERMAL_ID,
                     "model_identity"),
    "thermal_version": (["UPDATE ml.model SET version = 'rc-20260101000000-ffffffff' WHERE id = %s"], THERMAL_ID,
                        "model_identity"),
    "control_refitted": (["UPDATE ml.model SET metrics = metrics || jsonb_build_object('thermal_model_id', "
                          f"'{OTHER_ID}') WHERE id = %s"], CONTROL_ID, "model_identity"),
    "control_protocol": (["UPDATE ml.model SET metrics = metrics || '{\"protocol\": \"m2\"}' WHERE id = %s"],
                         CONTROL_ID, "protocol"),
}


@pytest.mark.parametrize("name", list(CHANGES))
def test_a_change_committed_between_the_phases_is_refused_under_the_locks(guarded, monkeypatch, name):
    g = guarded
    statements, key, reason = CHANGES[name]
    _between(monkeypatch, lambda: [g.sql(s, key) for s in statements])
    refused(g, reason)
    assert len(g.pids) == 2                                            # passed the preflight, refused locked
    g.assert_clean()


def test_an_unrelated_column_change_between_the_phases_is_accepted(guarded, monkeypatch):
    g = guarded
    _between(monkeypatch, lambda: g.sql("UPDATE twin.model_pairing SET note = 'edited' WHERE id = %s", PAIRING_ID))
    assert run_guarded(PAIRING_ID, lambda pair: "ok") == "ok"
    g.assert_clean()


def test_a_manifest_change_between_the_phases_is_refused(guarded, monkeypatch):
    g = guarded
    _between(monkeypatch, lambda: monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS",
                                                      MappingProxyType({THERMAL_ID: g.t_entry})))
    refused(g, "artefact")                                             # the control load is refused first
    g.assert_clean()


# ---------------------------------------------------------------- refusals in the preflight

def test_missing_pairing_is_refused(guarded):
    refused(guarded, "pairing_missing", pairing=OTHER_ID)
    guarded.assert_clean()


@pytest.mark.parametrize("status", ["DRAFT", "RETIRED"])
def test_non_active_pairing_is_refused(guarded, status):
    guarded.sql("UPDATE twin.model_pairing SET status = %s WHERE id = %s", status, PAIRING_ID)
    refused(guarded, "pairing_inactive")
    guarded.assert_clean()


def test_the_empty_production_manifest_refuses_the_pairing(guarded, monkeypatch):
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({}))
    refused(guarded, "not_approved")
    guarded.assert_clean()


def test_row_digest_differing_from_the_manifest_is_refused(guarded):
    guarded.sql("UPDATE ml.model SET artefact_sha256 = repeat('c', 64) WHERE id = %s", CONTROL_ID)
    refused(guarded, "model_identity")
    guarded.assert_clean()


def test_manifest_entry_differing_from_the_row_is_refused(guarded, monkeypatch):
    g = guarded
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({
        THERMAL_ID: t_entry(artefact_sha256=g.digests[THERMAL_ID], version="rc-20260101000000-ffffffff"),
        CONTROL_ID: g.c_entry}))
    refused(g, "model_identity")
    g.assert_clean()


@pytest.mark.parametrize("damage", ["append", "delete"])
def test_a_damaged_artefact_is_refused(guarded, damage):
    g = guarded
    path = g.root / "models" / "digital-twin" / CONTROL_ID / "model.joblib"
    if damage == "append":
        with path.open("ab") as f:
            f.write(b"\0")
    else:
        path.unlink()
    refused(g, "artefact")
    g.assert_clean()


def test_an_incompatible_control_bundle_is_refused(guarded, monkeypatch):
    """A control artefact fitted on another thermal version, approved under its own digest."""
    g = guarded
    bundle = control_raw("m2.1")
    bundle["thermal_version"] = "rc-20260101000000-0123abce"
    path = g.root / "models" / "digital-twin" / CONTROL_ID / "model.joblib"
    joblib.dump(bundle, path, compress=3)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    g.sql("UPDATE ml.model SET artefact_sha256 = %s WHERE id = %s", digest, CONTROL_ID)
    g.digests[CONTROL_ID] = digest
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({
        THERMAL_ID: g.t_entry, CONTROL_ID: c_entry(artefact_sha256=digest)}))
    refused(g, "compatibility")
    g.assert_clean()


def test_an_unreachable_database_is_dependency_unavailable(guarded, monkeypatch):
    from bm_common.settings import get_settings
    with psycopg.connect(host=guarded.pg["host"], port=guarded.pg["port"], user="postgres", password="postgres",
                         dbname="buildingmind") as probe:
        probe.execute("SELECT 1")
    monkeypatch.setenv("BM_DB_PORT", "1")                             # nothing listens there
    get_settings.cache_clear()
    try:
        refused(guarded, "db_connect", code="DEPENDENCY_UNAVAILABLE")
    finally:
        get_settings.cache_clear()
    assert guarded.all_closed()


# ---------------------------------------------------------------- M2a.4c: concurrency and regression closure

def test_a_retirement_queued_behind_running_guards_never_lands_under_a_callback(guarded):
    """pairing.retire (the real life-cycle path, FOR UPDATE then UPDATE) waits while a guarded fn runs.
    A second guarded run started meanwhile is not queued behind the waiting writer: PostgreSQL grants its
    FOR SHARE alongside the first, so it runs to completion while the retirement is still uncommitted
    (safe: the state it verified is still current). The retirement lands only after both fns end, and the
    next guarded run is refused."""
    from psycopg.rows import dict_row
    from twin import pairing

    g = guarded
    observed = {}
    pool = ThreadPoolExecutor(2)

    def retire():
        with psycopg.connect(host=g.pg["host"], port=g.pg["port"], user="postgres", password="postgres",
                             dbname="buildingmind", row_factory=dict_row) as conn:
            conn.execute("SET lock_timeout = '10s'")
            observed["retired"] = pairing.retire(conn, PAIRING_ID)["status"]
            observed["retired_at"] = time.monotonic()

    def second(pair):
        observed["second_ran_at"] = time.monotonic()
        observed["second_saw_writer_waiting"] = not observed["writer"].done()
        return "second"

    def first(pair):
        first_pid = g.pids[-1]
        observed["writer"] = pool.submit(retire)
        observed["blocked"] = wait_for(lambda: bool(g.blocked_by(first_pid)))
        observed["second"] = pool.submit(run_guarded, PAIRING_ID, second).result(timeout=WAIT)
        observed["first_returned_at"] = time.monotonic()
        return "first"

    try:
        assert run_guarded(PAIRING_ID, first) == "first"
        observed["writer"].result(timeout=WAIT)
    finally:
        pool.shutdown(wait=True)
    assert observed["blocked"] and observed["second"] == "second" and observed["second_saw_writer_waiting"]
    assert observed["retired"] == "RETIRED"
    assert observed["second_ran_at"] < observed["first_returned_at"] <= observed["retired_at"]
    refused(g, "pairing_inactive")
    g.assert_clean()


def test_the_evaluation_lock_order_cannot_deadlock_with_a_waiting_guard(guarded):
    """training.evaluate locks ml.model FOR UPDATE and then updates twin.twin_model of the same model.
    With that lock held, a guard holds the pairing and waits on the thermal ml.model row; it has not
    touched twin.twin_model (locked after ml.model by design), so the evaluation's twin.twin_model update
    and commit go through, and the guard then proceeds. No deadlock, no timeout on either side."""
    g = guarded
    calls = []
    evaluation = g.other()
    pool = ThreadPoolExecutor(1)
    try:
        evaluation.execute("SET LOCAL lock_timeout = '5s'")
        evaluation.execute("SELECT 1 FROM ml.model WHERE id = %s FOR UPDATE", (THERMAL_ID,))
        future = pool.submit(run_guarded, PAIRING_ID, lambda pair: calls.append(pair) or "ran")
        assert wait_for(lambda: bool(g.blocked_by(evaluation.info.backend_pid)), timeout=2.5)
        started = time.monotonic()
        evaluation.execute("UPDATE ml.model SET metrics = metrics || '{\"test_rmse\": 0.5}' WHERE id = %s",
                           (THERMAL_ID,))
        evaluation.execute("UPDATE twin.twin_model SET validation_metrics = validation_metrics || "
                           "'{\"test\": {\"rmse\": 0.5}}' WHERE id = %s", (THERMAL_ID,))
        evaluation.commit()
        assert time.monotonic() - started < 1.0                        # never waited on the guard
        assert future.result(timeout=WAIT) == "ran"
    finally:
        evaluation.rollback()
        evaluation.close()
        pool.shutdown(wait=True)
    assert len(calls) == 1
    g.assert_clean()


def test_locks_outlive_the_lock_timeout_while_fn_runs(guarded):
    """lock_timeout bounds waiting for a lock, not holding one: a writer queued at the start of a 3.5 s fn
    is still blocked at its end."""
    g = guarded
    observed = {}
    pool = ThreadPoolExecutor(1)

    def writer():
        with g.other() as conn:
            conn.execute("SET LOCAL lock_timeout = '10s'")
            conn.execute("UPDATE ml.model SET status = 'RETIRED' WHERE id = %s", (CONTROL_ID,))

    def fn(pair):
        future = pool.submit(writer)
        assert wait_for(lambda: bool(g.blocked_by(g.pids[-1])))
        time.sleep(3.5)
        observed["held"] = g.locks()
        observed["writer_waiting"] = not future.done() and bool(g.blocked_by(g.pids[-1]))
        observed["future"] = future
        return "long"

    try:
        assert run_guarded(PAIRING_ID, fn) == "long"
        observed["future"].result(timeout=WAIT)
    finally:
        pool.shutdown(wait=True)
    assert observed["held"] == [True] * 4 and observed["writer_waiting"]
    g.assert_clean()


def test_a_connection_lost_during_fn_discards_the_result(guarded):
    """If the server ends the guard's session while fn runs, its locks are gone from that moment (a waiting
    writer proceeds at once). The rollback after fn then fails and run_guarded refuses with
    DEPENDENCY_UNAVAILABLE instead of returning a result computed without the locks (M2a.4c fix)."""
    g = guarded
    observed = {}
    pool = ThreadPoolExecutor(1)

    def writer():
        with g.other() as conn:
            conn.execute("SET LOCAL lock_timeout = '10s'")
            conn.execute("UPDATE twin.model_pairing SET note = 'written' WHERE id = %s", (PAIRING_ID,))

    def fn(pair):
        guard_pid = g.pids[-1]
        future = pool.submit(writer)
        assert wait_for(lambda: bool(g.blocked_by(guard_pid)))
        g.admin.execute("SELECT pg_terminate_backend(%s)", (guard_pid,))
        future.result(timeout=WAIT)                                    # locks released mid-fn
        observed["writer_done_inside_fn"] = True
        return "computed without locks"

    try:
        refused(g, "connection_lost", fn=fn, code="DEPENDENCY_UNAVAILABLE")
    finally:
        pool.shutdown(wait=True)
    assert observed == {"writer_done_inside_fn": True}
    assert g.all_closed() and g.locks() == [False] * 4
    assert all("commit" not in e for _, e in g.events)


@pytest.mark.parametrize("control_fixture", ["control_trained", "control_m21_trained"], ids=["m2", "m2.1"])
def test_genuinely_trained_bundles_pass_the_verified_path(env, trained, control_fixture, request, monkeypatch):
    """Regression on real training output (the session's synthetic b-twin models, trained by the real
    training code): load_verified -> validate_bundle -> _compatible accepts the thermal model with its
    m2 and m2.1 controllers, with real floats, zone sets and switch-over values; a wrong pairing protocol
    is refused. Read-only on the shared rows."""
    from bm_common.problems import ApiError as _ApiError
    from twin import bundle_validation, pairing
    from twin.execution_guard import GuardRefused, PairingSnapshot, _compatible

    control_summary = request.getfixturevalue(control_fixture)
    rows = {r[0]: r for r in env.execute(
        "SELECT id::text, building_id, version, artefact_sha256, metrics ->> 'kind', metrics ->> 'protocol' "
        "FROM ml.model WHERE id = ANY(%s::uuid[])", ([trained["model_id"], control_summary["model_id"]],)).fetchall()}
    t_id, c_id = trained["model_id"], control_summary["model_id"]
    t, c = rows[t_id], rows[c_id]
    protocol = c[5] or "m2"
    assert (t[4], c[4]) == ("thermal", "control")
    entries = {t_id: manifest.ApprovedModel(model_id=t_id, module="digital-twin", kind="thermal", building_id=t[1],
                                            version=t[2], protocol=None, artefact_sha256=t[3]),
               c_id: manifest.ApprovedModel(model_id=c_id, module="digital-twin", kind="control", building_id=c[1],
                                            version=c[2], protocol=protocol, artefact_sha256=c[3])}
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType(entries))
    thermal = bundle_validation.validate_bundle(verified_loader.load_verified(t_id))
    control_view = bundle_validation.validate_bundle(verified_loader.load_verified(c_id))
    snap = PairingSnapshot(pairing_id=pairing.pairing_id(t_id, c_id), building_id=t[1], thermal_model_id=t_id,
                           control_model_id=c_id, protocol=protocol)
    result = _compatible(snap, thermal, control_view)
    assert type(result) is CompatiblePairing and result.control.protocol == protocol
    assert set(control_view.zones) | set(control_view.skipped) == set(thermal.zones)
    other = "m2.1" if protocol == "m2" else "m2"
    with pytest.raises(GuardRefused) as exc:
        _compatible(PairingSnapshot(pairing_id=snap.pairing_id, building_id=t[1], thermal_model_id=t_id,
                                    control_model_id=c_id, protocol=other), thermal, control_view)
    assert exc.value.reason == "protocol"
    with pytest.raises(_ApiError):                                     # the empty production manifest
        monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({}))
        verified_loader.load_verified(t_id)

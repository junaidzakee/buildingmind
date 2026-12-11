"""Milestone 3, stage 1: migrations V10 and V11, thermal-controller pairings and their CLI.

The session database has every migration (V10 and V11 on a clean database). V10 on an existing database
is tested on a second container migrated to V9, and V11 on a third migrated to V10, both seeded with
model rows shaped like the real ones.
"""

from __future__ import annotations

import json
import sys
import warnings

import psycopg
import pytest
from psycopg.types.json import Jsonb

from tests.conftest import MIGRATIONS

V10 = next(m for m in MIGRATIONS if m.name.startswith("V10__"))
V11 = next(m for m in MIGRATIONS if m.name.startswith("V11__"))

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from testcontainers.postgres import PostgresContainer


def _snapshot(conn, ids) -> list[tuple]:
    """Every column of the model rows (ml.model and twin.twin_model), as text."""
    a = conn.execute("SELECT id::text, m::text FROM ml.model m WHERE id = ANY(%s::uuid[]) ORDER BY id", (list(ids),)).fetchall()
    b = conn.execute("SELECT id::text, t::text FROM twin.twin_model t WHERE id = ANY(%s::uuid[]) ORDER BY id", (list(ids),)).fetchall()
    return [tuple(r) for r in a + b]


@pytest.fixture()
def scored(env, trained, control_trained, control_m21_trained):
    """The session models, test-scored once (by the test-once tests, or here if run alone)."""
    from twin import training
    ids = {"thermal": trained["model_id"], "m2": control_trained["model_id"], "m21": control_m21_trained["model_id"]}
    for mid in ids.values():
        m = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (mid,)).fetchone()[0]
        if not m.get("test_scored_at"):
            training.evaluate([mid], "test")
    return ids


@pytest.fixture()
def copies(env, scored):
    """Copies of the session's model rows (same artefacts) with changed metadata, deleted afterwards."""
    made: list[str] = []

    def copy(model_id: str, drop: tuple[str, ...] = (), thermal_row: bool = False, **patch) -> str:
        new = env.execute("""INSERT INTO ml.model (id, module, building_id, name, version, algorithm, status, dataset_id,
                                                   feature_set, metrics, artefact_uri, artefact_sha256, trained_at)
                             SELECT gen_random_uuid(), module, building_id, name, version || '-copy-' || substr(md5(random()::text), 1, 8),
                                    algorithm, 'READY', dataset_id, feature_set, (metrics - %s::text[]) || %s, artefact_uri,
                                    artefact_sha256, trained_at
                               FROM ml.model WHERE id = %s RETURNING id::text""",
                          (list(drop), Jsonb(patch), model_id)).fetchone()[0]
        if thermal_row:
            env.execute("""INSERT INTO twin.twin_model (id, building_id, backend, version)
                           SELECT %s, building_id, backend, version || '-copy' FROM twin.twin_model WHERE id = %s""", (new, model_id))
        made.append(new)
        return new

    yield copy
    env.execute("DELETE FROM twin.model_pairing WHERE thermal_model_id = ANY(%s::uuid[]) OR control_model_id = ANY(%s::uuid[])",
                (made, made))
    env.execute("DELETE FROM twin.twin_model WHERE id = ANY(%s::uuid[])", (made,))
    env.execute("DELETE FROM ml.model WHERE id = ANY(%s::uuid[])", (made,))


@pytest.fixture(autouse=True)
def no_pairings(pg):
    pg["admin"].execute("DELETE FROM twin.model_pairing WHERE building_id = 'b-twin'")
    yield


def _twin_conn(pg):
    return psycopg.connect(host=pg["host"], port=pg["port"], user="bm_twin", password="twin-test", dbname="buildingmind",
                           autocommit=True)


def _composed(scored, key="m21"):
    from bm_common import db
    from twin import pairing
    with db.connect() as conn:
        row = pairing.create(conn, "b-twin", scored["thermal"], scored[key])
        conn.commit()
        return pairing.compose(conn, row["pairing_id"])


# ---------------------------------------------------------------- migration V10

def test_v10_on_a_clean_database(env):
    cols = {r[0] for r in env.execute("""SELECT column_name FROM information_schema.columns
                                          WHERE table_schema = 'twin' AND table_name = 'model_pairing'""").fetchall()}
    assert {"thermal_model_id", "control_model_id", "status", "building_id", "scope", "scenario_envelope"} <= cols
    nullable = dict(env.execute("""SELECT column_name, is_nullable FROM information_schema.columns
                                    WHERE table_schema = 'twin' AND table_name = 'scenario_result'
                                      AND column_name IN ('energy_kwh', 'peak_kw', 'comfort_violation_zone_h')""").fetchall())
    assert nullable == {"energy_kwh": "YES", "peak_kw": "YES", "comfort_violation_zone_h": "NO"}
    scen = {r[0] for r in env.execute("""SELECT column_name FROM information_schema.columns
                                          WHERE table_schema = 'twin' AND table_name = 'scenario'""").fetchall()}
    assert {"twin_model_id", "pairing_id", "request", "inputs_sha256", "engine_version"} <= scen


@pytest.fixture(scope="module")
def v9_db():
    with PostgresContainer("postgres:16.16-alpine", username="postgres", password="postgres", dbname="buildingmind") as c:
        conn = psycopg.connect(host=c.get_container_host_ip(), port=c.get_exposed_port(5432), user="postgres",
                               password="postgres", dbname="buildingmind", autocommit=True)
        for m in MIGRATIONS:
            if m.name.startswith("V10__"):
                break
            conn.execute(m.read_text())
        yield conn
        conn.close()


def test_v10_on_an_existing_database_backfills_drafts_and_changes_no_model_row(v9_db):
    from twin import pairing
    db = v9_db
    db.execute("INSERT INTO core.building (id, name, timezone) VALUES ('b-x', 'X', 'UTC')")
    db.execute("INSERT INTO core.zone (id, building_id, code) VALUES ('z-x', 'b-x', 'z-x')")
    ids = {k: f"00000000-0000-0000-0000-00000000000{i}" for i, k in enumerate(("thermal", "old", "m2", "m21", "failed", "orphan"), 1)}

    def model(key, kind, status, **metrics):
        db.execute("""INSERT INTO ml.model (id, module, building_id, name, version, algorithm, status, metrics, trained_at)
                      VALUES (%s, 'digital-twin', 'b-x', %s, %s, %s, %s, %s, now())""",
                   (ids[key], f"b-x-{kind}", key, "rc" if kind == "thermal" else "pi", status, Jsonb({"kind": kind, **metrics})))

    model("thermal", "thermal", "ACTIVE", test_scored_at="2026-12-09T08:58:48+00:00")
    model("old", "thermal", "RETIRED")
    for key in ("thermal", "old"):
        db.execute("INSERT INTO twin.twin_model (id, building_id, backend, version) VALUES (%s, 'b-x', 'DATA_DRIVEN', %s)", (ids[key], key))
    model("m2", "control", "READY", thermal_model_id=ids["thermal"], test_scored_at="2026-12-09T09:48:39+00:00")
    model("m21", "control", "READY", thermal_model_id=ids["thermal"], protocol="m2.1", test_scored_at="2026-12-09T10:45:34+00:00")
    model("failed", "control", "FAILED", thermal_model_id=ids["thermal"])
    model("orphan", "control", "READY", thermal_model_id="11111111-1111-1111-1111-111111111111")
    sid = "22222222-2222-2222-2222-222222222222"
    db.execute("INSERT INTO twin.scenario (id, twin_model_id, start_ts, horizon_min) VALUES (%s, %s, now(), 60)", (sid, ids["old"]))
    db.execute("""INSERT INTO twin.scenario_result (scenario_id, baseline, result, energy_kwh, peak_kw, comfort_violation_zone_h,
                                                    in_distribution) VALUES (%s, '{}', '{}', 1.5, 0.5, 0, true)""", (sid,))
    before = _snapshot(db, ids.values())
    scen_before = db.execute("SELECT s::text FROM twin.scenario s").fetchall() + db.execute("SELECT r::text FROM twin.scenario_result r").fetchall()

    db.execute(V10.read_text())

    assert _snapshot(db, ids.values()) == before                                         # no model row changed
    rows = db.execute("""SELECT id::text, thermal_model_id::text, control_model_id::text, status, protocol, created_by
                           FROM twin.model_pairing ORDER BY protocol""").fetchall()
    assert rows == [(pairing.pairing_id(ids["thermal"], ids["m2"]), ids["thermal"], ids["m2"], "DRAFT", "m2", "V10"),
                    (pairing.pairing_id(ids["thermal"], ids["m21"]), ids["thermal"], ids["m21"], "DRAFT", "m2.1", "V10")]
    # the old scenario keeps its thermal model and its numbers; its new columns are empty
    assert [r[0] for r in db.execute("SELECT twin_model_id::text FROM twin.scenario").fetchall()] == [ids["old"]]
    after = db.execute("SELECT twin_model_id::text, pairing_id, request, energy_kwh, peak_kw, energy_basis FROM twin.scenario "
                       "JOIN twin.scenario_result ON scenario_id = id").fetchone()
    assert after == (ids["old"], None, None, 1.5, 0.5, None)
    assert len(scen_before) == 2


# ---------------------------------------------------------------- database constraints

def test_database_rejects_inconsistent_pairings(env, pg, scored, copies):
    other_thermal = copies(scored["thermal"], thermal_row=True)
    unscored = copies(scored["m21"], drop=("test_scored_at",))
    ins = ("INSERT INTO twin.model_pairing (id, building_id, thermal_model_id, control_model_id, status, protocol, "
           "composed_at, activated_at) VALUES (gen_random_uuid(), %s, %s, %s, %s, 'm2.1', now(), now())")
    with _twin_conn(pg) as twin:                         # as the service's own login
        bad = [("b-short", scored["thermal"], scored["m21"], "DRAFT"),       # models of another building
               ("b-twin", other_thermal, scored["m21"], "DRAFT"),            # fitted against another thermal model
               ("b-twin", scored["m21"], scored["m2"], "DRAFT"),             # a control model as thermal model
               ("b-twin", scored["thermal"], unscored, "ACTIVE")]           # unscored model ACTIVE
        for args in bad:
            with pytest.raises(psycopg.Error) as exc:
                twin.execute(ins, args)
            assert isinstance(exc.value, (psycopg.errors.CheckViolation, psycopg.errors.ForeignKeyViolation)), args
        twin.execute(ins, ("b-twin", scored["thermal"], scored["m21"], "ACTIVE"))
        with pytest.raises(psycopg.errors.UniqueViolation):                 # a second ACTIVE pairing
            twin.execute(ins.replace("'m2.1'", "'m2'"), ("b-twin", scored["thermal"], scored["m2"], "ACTIVE"))
        with pytest.raises(psycopg.errors.CheckViolation):                  # models of a pairing never change
            twin.execute("UPDATE twin.model_pairing SET control_model_id = %s WHERE building_id = 'b-twin'", (scored["m2"],))
        with pytest.raises(psycopg.errors.CheckViolation):                  # ACTIVE needs activated_at and composed_at
            twin.execute("INSERT INTO twin.model_pairing (id, building_id, thermal_model_id, control_model_id, status, protocol) "
                         "VALUES (gen_random_uuid(), 'b-twin', %s, %s, 'ACTIVE', 'm2')", (scored["thermal"], scored["m2"]))


def test_scenario_rows_need_a_consistent_pairing_and_typed_energy(env, pg, scored, copies):
    pid = _composed(scored)["pairing_id"]
    other_thermal = copies(scored["thermal"], thermal_row=True)
    ins = "INSERT INTO twin.scenario (id, twin_model_id, start_ts, horizon_min, pairing_id, request, inputs_sha256, engine_version) " \
          "VALUES (%s, %s, now(), 60, %s, %s, %s, %s)"
    with _twin_conn(pg) as twin:
        with pytest.raises(psycopg.errors.ForeignKeyViolation):             # thermal model differs from the pairing's
            twin.execute(ins, ("33333333-0000-0000-0000-000000000001", other_thermal, pid, Jsonb({}), "a" * 64, "m3"))
        with pytest.raises(psycopg.errors.CheckViolation):                  # a pairing without request and hash
            twin.execute(ins, ("33333333-0000-0000-0000-000000000002", scored["thermal"], pid, None, None, None))
        sid = "33333333-0000-0000-0000-000000000003"
        twin.execute(ins, (sid, scored["thermal"], pid, Jsonb({"building_id": "b-twin"}), "a" * 64, "m3"))
        res = ("INSERT INTO twin.scenario_result (scenario_id, baseline, result, energy_kwh, peak_kw, comfort_violation_zone_h, "
               "in_distribution, energy_basis) VALUES (%s, '{}', '{}', %s, %s, 0, true, %s)")
        for energy, peak, basis in ((1.0, None, "UNAVAILABLE"), (None, None, "HVAC_THERMAL"), (None, None, None), (1.0, None, None)):
            with pytest.raises(psycopg.errors.CheckViolation):
                twin.execute(res, (sid, energy, peak, basis))
        twin.execute(res, (sid, None, None, "UNAVAILABLE"))                 # unavailable energy is stored as NULL
        twin.execute("DELETE FROM twin.scenario WHERE id = %s", (sid,))


def test_twin_login_cannot_read_s2_tables(pg):
    with _twin_conn(pg) as twin:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            twin.execute("SELECT count(*) FROM occ.comfort_survey")
        twin.execute("SELECT count(*) FROM twin.model_pairing")             # its own schema stays writable


# ---------------------------------------------------------------- pairing rules (twin/pairing.py)

def test_create_rejects_invalid_pairings_with_clear_errors(env, scored, copies):
    from bm_common import db
    from bm_common.problems import ApiError
    from twin import pairing
    other_thermal = copies(scored["thermal"], thermal_row=True)
    cases = [(("b-short", scored["thermal"], scored["m21"]), "VALIDATION_FAILED", "same_building"),
             (("b-twin", other_thermal, scored["m21"]), "VALIDATION_FAILED", "control_fitted_on_thermal"),
             (("b-twin", scored["m2"], scored["m21"]), "VALIDATION_FAILED", "thermal_is_thermal_model"),
             (("b-twin", scored["thermal"], scored["thermal"]), "VALIDATION_FAILED", "control_is_control_model"),
             (("b-robod", scored["thermal"], scored["m21"]), "VALIDATION_FAILED", "building_not_excluded"),
             (("b-twin", scored["thermal"], "not-a-uuid"), "VALIDATION_FAILED", "uuid"),
             (("b-twin", scored["thermal"], "44444444-0000-0000-0000-000000000000"), "NOT_FOUND", "")]
    for args, code, word in cases:
        with db.connect() as conn, pytest.raises(ApiError) as exc:
            pairing.create(conn, *args)
        assert exc.value.code == code, args
        assert word in exc.value.detail, (args, exc.value.detail)
    assert env.execute("SELECT count(*) FROM twin.model_pairing WHERE building_id = 'b-twin'").fetchone()[0] == 0
    with db.connect() as conn:
        pairing.create(conn, "b-twin", scored["thermal"], scored["m21"])
    with db.connect() as conn, pytest.raises(ApiError) as exc:                # the same models twice
        pairing.create(conn, "b-twin", scored["thermal"], scored["m21"])
    assert exc.value.code == "CONFLICT"


def test_compose_stores_scope_and_a_training_only_envelope(env, scored):
    from tests.conftest import SPLIT
    from twin import control
    row = _composed(scored)
    scope, env_ = row["scope"], row["scenario_envelope"]
    assert row["status"] == "DRAFT" and row["protocol"] == "m2.1" and row["composed_at"] is not None
    assert scope["zones"] and set(scope["zones"]) <= {"z-1r", "z-2r"}
    assert scope["excluded_zones"]["z-nov"].startswith("no controller")
    for z, zs in scope["zones"].items():
        assert zs["actions"] == ["NO_ACTION", "HVAC_REDUCE", "HVAC_OFF"] and zs["setpoint"] == "unsupported"
    assert "SCHEDULE_SHIFT" in scope["unsupported_actions"]
    assert scope["energy"]["basis"] == "HVAC_THERMAL" and scope["energy"]["power_structure"] in control.OFFSET_FREE
    assert scope["energy"]["zero_valve_kw"] == 0.0
    assert (env_["split"], env_["start"][:10], env_["end"][:10]) == ("train", SPLIT["train"]["start"][:10], SPLIT["train"]["end"][:10])
    for z in scope["zones"]:
        ze = env_["zones"][z]
        assert ze["heating"]["steps"] > 0 and ze["cooling"]["steps"] > 0
        lo, hi, n = ze["heating"]["outdoor_temperature_degc"]
        assert lo <= hi and n > 0
    m2 = _composed(scored, "m2")["scope"]
    assert m2["protocol"] == "m2"
    if m2["energy"]["power_structure"] not in control.OFFSET_FREE:
        assert any("offset" in n for n in m2["energy"]["notes"])


def test_dfab_policy_allows_assumption_dependent_setpoints_only():
    from twin import pairing
    tb = {"zones": {"z-a": {"plausibility": {"plausible": True}, "kind": "mixed", "structure": "2r2c"},
                    "z-b": {"plausibility": {"plausible": False}, "kind": "mixed", "structure": "1r1c"}}}
    cb = {"zones": {"z-a": {"plausibility": {"plausible": True}, "structure": "p_lag", "setpoint_evidence": "consistent",
                            "lag": {"selected": True, "valve_time_constant_h": 3.04}}},
          "skipped": {"z-b": "frozen thermal model is physically implausible"}, "power": None}
    dfab = pairing.compose_scope("b-dfab", tb, cb, "m2.1")
    assert dfab["zones"]["z-a"]["actions"][-1] == "SET_SETPOINT" and dfab["zones"]["z-a"]["setpoint"] == "assumption_dependent"
    assert dfab["excluded_zones"] == {"z-b": "thermal model physically implausible"}
    assert dfab["energy"]["basis"] == "UNAVAILABLE"
    for b in ("b-solace", "b-umar"):
        s = pairing.compose_scope(b, tb, cb, "m2.1")
        assert "SET_SETPOINT" not in s["zones"]["z-a"]["actions"]
    assert any("weak" in n for n in pairing.compose_scope("b-umar", tb, cb, "m2.1")["notes"])


def test_activation_needs_test_scores_and_one_active_pairing_per_building(env, scored, copies):
    from bm_common import db
    from bm_common.problems import ApiError
    from twin import pairing
    before = _snapshot(env, scored.values())
    unscored = copies(scored["m21"], drop=("test_scored_at",))
    with db.connect() as conn:
        row = pairing.create(conn, "b-twin", scored["thermal"], unscored)      # a DRAFT of an unscored model is allowed
        conn.commit()
        pairing.compose(conn, row["pairing_id"])
    with db.connect() as conn, pytest.raises(ApiError) as exc:
        pairing.activate(conn, row["pairing_id"])
    assert exc.value.code == "CONFLICT" and "control_test_scored" in exc.value.detail
    first = _composed(scored)["pairing_id"]
    with db.connect() as conn, pytest.raises(ApiError) as exc:                  # not composed
        draft = pairing.create(conn, "b-twin", scored["thermal"], scored["m2"])
        conn.commit()
        pairing.activate(conn, draft["pairing_id"])
    assert "composed" in exc.value.detail
    with db.connect() as conn:
        assert pairing.activate(conn, first)["status"] == "ACTIVE"
    with db.connect() as conn:
        pairing.compose(conn, draft["pairing_id"])
    with db.connect() as conn, pytest.raises(ApiError) as exc:                  # a second ACTIVE pairing
        pairing.activate(conn, draft["pairing_id"])
    assert exc.value.code == "CONFLICT" and first in exc.value.detail
    with db.connect() as conn:
        assert pairing.activate(conn, draft["pairing_id"], replace=True)["status"] == "ACTIVE"
        assert pairing.get(conn, first)["status"] == "RETIRED"
    with db.connect() as conn:
        assert pairing.retire(conn, draft["pairing_id"])["status"] == "RETIRED"
        assert pairing.list_pairings(conn, "b-twin", "ACTIVE") == []
    assert _snapshot(env, scored.values()) == before                            # M1/M2/M2.1 rows byte-identical


def test_a_failed_activation_rolls_back_the_replacement(env, scored, copies, monkeypatch):
    from bm_common import db
    from twin import pairing
    unscored = copies(scored["m21"], drop=("test_scored_at",))
    first = _composed(scored)["pairing_id"]
    with db.connect() as conn:
        pairing.activate(conn, first)
        row = pairing.create(conn, "b-twin", scored["thermal"], unscored)
        conn.commit()
        pairing.compose(conn, row["pairing_id"])
    real = pairing.check
    monkeypatch.setattr(pairing, "check", lambda *a, **k: {**real(*a, **k), "ok": True, "failed": []})   # skip the Python check
    with db.connect() as conn, pytest.raises(psycopg.errors.CheckViolation):  # the trigger refuses after the retirement
        pairing.activate(conn, row["pairing_id"], replace=True)
    st = dict(env.execute("SELECT id::text, status FROM twin.model_pairing WHERE building_id = 'b-twin'").fetchall())
    assert st == {first: "ACTIVE", row["pairing_id"]: "DRAFT"}


def test_pairing_ids_match_the_v10_backfill_rule(env):
    from twin import pairing
    a, b = "2445844f-3c9e-4463-9054-bd40721e5b99", "90c0fa5c-c8f2-4d9a-a058-afec4e15f82c"
    sql = env.execute("SELECT md5('model_pairing:' || %s || ':' || %s)::uuid::text", (a, b)).fetchone()[0]
    assert pairing.pairing_id(a, b) == sql


# ---------------------------------------------------------------- controller protocols (V11)

def test_unapproved_controller_protocols_are_refused_at_create_compose_and_activate(env, pg, scored, copies):
    from bm_common import db
    from bm_common.problems import ApiError
    from twin import pairing
    before = _snapshot(env, scored.values())
    assert pairing.APPROVED_CONTROL_PROTOCOLS == ("m2", "m2.1")
    for protocol in ("m2.2", "m9"):                                          # rejected R2 and an unknown protocol
        model = copies(scored["m21"], protocol=protocol)
        with db.connect() as conn, pytest.raises(ApiError) as exc:
            pairing.create(conn, "b-twin", scored["thermal"], model)
        assert exc.value.code == "VALIDATION_FAILED" and "control_protocol_approved" in exc.value.detail
        assert protocol in exc.value.detail
        with db.connect() as conn:
            report = pairing.check(conn, "b-twin", scored["thermal"], model, for_activation=True)
        assert not report["ok"] and "control_protocol_approved" in report["failed"]
        # a DRAFT written past the application (the database allows DRAFT): compose and activate still refuse
        pid = pairing.pairing_id(scored["thermal"], model)
        with _twin_conn(pg) as twin:
            twin.execute("INSERT INTO twin.model_pairing (id, building_id, thermal_model_id, control_model_id, status, protocol) "
                         "VALUES (%s, 'b-twin', %s, %s, 'DRAFT', %s)", (pid, scored["thermal"], model, protocol))
        for step in (pairing.compose, pairing.activate):
            with db.connect() as conn, pytest.raises(ApiError) as exc:
                step(conn, pid)
            assert exc.value.code == "VALIDATION_FAILED" and "control_protocol_approved" in exc.value.detail, step
        with db.connect() as conn:
            assert pairing.validate(conn, pid)["ok"] is False
            conn.commit()
            assert pairing.get(conn, pid)["status"] == "DRAFT"
        with pytest.raises(ApiError) as exc:
            pairing.compose_scope("b-dfab", {"zones": {}}, {"zones": {}, "skipped": {}, "power": None}, protocol)
        assert exc.value.code == "VALIDATION_FAILED"
    assert env.execute("SELECT count(*) FROM twin.model_pairing WHERE status = 'ACTIVE' AND building_id = 'b-twin'").fetchone()[0] == 0
    assert _snapshot(env, scored.values()) == before


def test_approved_protocols_still_pass_the_protocol_check(env, scored):
    from bm_common import db
    from twin import pairing
    with db.connect() as conn:
        for key, protocol in (("m2", "m2"), ("m21", "m2.1")):
            report = pairing.check(conn, "b-twin", scored["thermal"], scored[key], for_activation=True)
            assert report["checks"]["control_protocol_approved"]["ok"], key
            assert protocol in report["checks"]["control_protocol_approved"]["detail"]
            assert report["ok"], report["failed"]
    for protocol in ("m2", "m2.1"):
        scope = pairing.compose_scope("b-twin", {"zones": {}}, {"zones": {}, "skipped": {}, "power": None}, protocol)
        assert scope["protocol"] == protocol


def test_database_refuses_unapproved_and_mislabelled_protocols(env, pg, scored, copies):
    r22, unknown = copies(scored["m21"], protocol="m2.2"), copies(scored["m21"], protocol="m9")
    ins = ("INSERT INTO twin.model_pairing (id, building_id, thermal_model_id, control_model_id, status, protocol, "
           "composed_at, activated_at) VALUES (gen_random_uuid(), 'b-twin', %s, %s, %s, %s, now(), now()) RETURNING id::text")
    th = scored["thermal"]
    with _twin_conn(pg) as twin:                                             # as the service's own login
        for model, protocol in ((r22, "m2.2"), (unknown, "m9")):
            with pytest.raises(psycopg.errors.CheckViolation) as exc:        # ACTIVE with an unapproved protocol
                twin.execute(ins, (th, model, "ACTIVE", protocol))
            assert "not approved" in str(exc.value)
        for model, label in ((r22, "m2.1"), (r22, "m2"), (scored["m2"], "m2.1"), (scored["m21"], "m2"), (unknown, "m2.1")):
            with pytest.raises(psycopg.errors.CheckViolation) as exc:        # a label other than the model's protocol
                twin.execute(ins, (th, model, "DRAFT", label))
            assert "trained under protocol" in str(exc.value), (model, label)
        draft = twin.execute(ins, (th, r22, "DRAFT", "m2.2")).fetchone()[0]  # a consistent research DRAFT is stored ...
        with pytest.raises(psycopg.errors.CheckViolation):                   # ... but never becomes ACTIVE
            twin.execute("UPDATE twin.model_pairing SET status = 'ACTIVE' WHERE id = %s", (draft,))
        assert twin.execute("SELECT status FROM twin.model_pairing WHERE id = %s", (draft,)).fetchone()[0] == "DRAFT"
        ok = twin.execute(ins, (th, scored["m21"], "ACTIVE", "m2.1")).fetchone()[0]   # approved protocols still work
        twin.execute("UPDATE twin.model_pairing SET status = 'RETIRED' WHERE id = %s", (ok,))
        ok2 = twin.execute(ins, (th, scored["m2"], "ACTIVE", "m2")).fetchone()[0]
        twin.execute("UPDATE twin.model_pairing SET status = 'RETIRED' WHERE id = %s", (ok2,))
    # the constraint alone refuses an ACTIVE research pairing, even with the trigger disabled (rolled back)
    with psycopg.connect(host=pg["host"], port=pg["port"], user="postgres", password="postgres", dbname="buildingmind") as admin:
        admin.execute("ALTER TABLE twin.model_pairing DISABLE TRIGGER model_pairing_check")
        with pytest.raises(psycopg.errors.CheckViolation) as exc:
            admin.execute(ins, (th, r22, "ACTIVE", "m2.2"))
        assert exc.value.diag.constraint_name == "model_pairing_active_protocol_ck"
        admin.rollback()
    assert env.execute("""SELECT tgenabled FROM pg_trigger WHERE tgname = 'model_pairing_check'
                            AND tgrelid = 'twin.model_pairing'::regclass""").fetchone()[0] == "O"


@pytest.fixture(scope="module")
def v10_db():
    with PostgresContainer("postgres:16.16-alpine", username="postgres", password="postgres", dbname="buildingmind") as c:
        conn = psycopg.connect(host=c.get_container_host_ip(), port=c.get_exposed_port(5432), user="postgres",
                               password="postgres", dbname="buildingmind", autocommit=True)
        for m in MIGRATIONS:
            if m.name.startswith("V11__"):
                break
            conn.execute(m.read_text())
        yield conn
        conn.close()


def _schema_state(db) -> dict:
    return {"function": db.execute("SELECT md5(pg_get_functiondef('twin.check_model_pairing'::regproc))").fetchone()[0],
            "constraints": sorted(r[0] for r in db.execute(
                "SELECT conname FROM pg_constraint WHERE conrelid = 'twin.model_pairing'::regclass").fetchall()),
            "trigger": db.execute("""SELECT tgfoid::regproc::text, tgenabled FROM pg_trigger
                                      WHERE tgname = 'model_pairing_check' AND NOT tgisinternal""").fetchall()}


def test_v11_preflight_refuses_bad_pairings_then_applies_cleanly_keeping_every_row(v10_db):
    db = v10_db
    scored_at = "2026-12-09T10:45:34+00:00"
    ids: dict[str, str] = {}

    def model(key, building, kind, **metrics):
        ids[key] = f"00000000-0000-0000-0000-0000000001{len(ids):02d}"
        db.execute("""INSERT INTO ml.model (id, module, building_id, name, version, algorithm, status, metrics, trained_at)
                      VALUES (%s, 'digital-twin', %s, %s, %s, %s, 'READY', %s, now())""",
                   (ids[key], building, f"{building}-{kind}", key, "rc" if kind == "thermal" else "pi",
                    Jsonb({"kind": kind, "test_scored_at": scored_at, **metrics})))
        if kind == "thermal":
            db.execute("INSERT INTO twin.twin_model (id, building_id, backend, version) VALUES (%s, %s, 'DATA_DRIVEN', %s)",
                       (ids[key], building, key))

    def pair(key, building, thermal, control, status, protocol):
        ids[key] = f"00000000-0000-0000-0000-0000000002{len(ids):02d}"
        db.execute("""INSERT INTO twin.model_pairing (id, building_id, thermal_model_id, control_model_id, status, protocol,
                                                      composed_at, activated_at, created_by)
                      VALUES (%s, %s, %s, %s, %s, %s, now(), CASE WHEN %s = 'ACTIVE' THEN now() END, 'test')""",
                   (ids[key], building, ids[thermal], ids[control], status, protocol, status))

    for b in ("b-p", "b-q"):
        db.execute("INSERT INTO core.building (id, name, timezone) VALUES (%s, %s, 'UTC')", (b, b))
    model("tp", "b-p", "thermal")
    model("m2", "b-p", "control", thermal_model_id=ids["tp"])
    model("m21", "b-p", "control", thermal_model_id=ids["tp"], protocol="m2.1")
    model("m22", "b-p", "control", thermal_model_id=ids["tp"], protocol="m2.2")
    model("tq", "b-q", "thermal")
    model("q22", "b-q", "control", thermal_model_id=ids["tq"], protocol="m2.2")
    pair("p_m21", "b-p", "tp", "m21", "ACTIVE", "m2.1")                      # like the local database:
    pair("p_m2", "b-p", "tp", "m2", "DRAFT", "m2")                           # ACTIVE m2.1, DRAFT m2
    pair("p_m22", "b-p", "tp", "m22", "DRAFT", "m2.2")                       # research DRAFT: allowed by V11
    # rows V10 accepts but V11 must refuse: an m2.2 model labelled m2.1, and an ACTIVE m2.2 pairing
    model("q22b", "b-q", "control", thermal_model_id=ids["tq"], protocol="m2.2")
    pair("bad_label", "b-q", "tq", "q22", "DRAFT", "m2.1")
    pair("bad_active", "b-q", "tq", "q22b", "ACTIVE", "m2.2")
    bad = [ids["bad_label"], ids["bad_active"]]

    def rows():
        return (db.execute("SELECT id::text, p::text FROM twin.model_pairing p ORDER BY id").fetchall(),
                db.execute("SELECT id::text, m::text FROM ml.model m ORDER BY id").fetchall(),
                db.execute("SELECT id::text, t::text FROM twin.twin_model t ORDER BY id").fetchall())

    schema, data = _schema_state(db), rows()
    with pytest.raises(psycopg.errors.CheckViolation) as exc:
        db.execute(V11.read_text())
    assert "V11 pre-flight failed" in str(exc.value)
    assert bad[0] in str(exc.value) and bad[1] in str(exc.value)
    assert ids["p_m21"] not in str(exc.value) and ids["p_m22"] not in str(exc.value)
    assert _schema_state(db) == schema and rows() == data                   # nothing changed

    db.execute("DELETE FROM twin.model_pairing WHERE id = ANY(%s::uuid[])", (bad,))   # test rows, resolved by hand
    schema, data = _schema_state(db), rows()
    db.execute(V11.read_text())
    assert rows() == data                                                     # every pairing and model row kept
    after = _schema_state(db)
    assert after["constraints"] == sorted([*schema["constraints"], "model_pairing_active_protocol_ck"])
    assert after["function"] != schema["function"]
    assert after["trigger"] == schema["trigger"] == [("twin.check_model_pairing", "O")]
    status = dict(db.execute("SELECT id::text, status FROM twin.model_pairing").fetchall())
    assert status == {ids["p_m21"]: "ACTIVE", ids["p_m2"]: "DRAFT", ids["p_m22"]: "DRAFT"}
    db.execute("UPDATE twin.model_pairing SET status = 'RETIRED' WHERE id = %s", (ids["p_m21"],))
    with pytest.raises(psycopg.errors.CheckViolation):                       # the research DRAFT never becomes ACTIVE
        db.execute("UPDATE twin.model_pairing SET status = 'ACTIVE', activated_at = now() WHERE id = %s", (ids["p_m22"],))


# ---------------------------------------------------------------- protocol resolution and adversarial cases (R3-P10)

@pytest.mark.parametrize(("metrics", "expected", "approved"), [
    ({}, "m2", True),                                  # milestone-2 models carry no protocol
    ({"protocol": None}, "m2", True),                  # JSON null: m2, as COALESCE(metrics ->> 'protocol', 'm2')
    (None, "m2", True),
    ({"protocol": "m2"}, "m2", True),
    ({"protocol": "m2.1"}, "m2.1", True),
    ({"protocol": "m2.2"}, "m2.2", False),
    ({"protocol": "m9"}, "m9", False),
    ({"protocol": " m2.1"}, " m2.1", False),           # padded values are not normalised into approval
])
def test_control_protocol_resolution_matches_the_database_default(metrics, expected, approved):
    from twin import pairing
    assert pairing.control_protocol({"metrics": metrics}) == expected
    assert (expected in pairing.APPROVED_CONTROL_PROTOCOLS) is approved


def test_json_null_protocol_is_m2_in_both_layers(env, pg, scored, copies):
    from bm_common import db
    from twin import pairing
    model = copies(scored["m2"], protocol=None)
    assert env.execute("SELECT metrics -> 'protocol' = 'null'::jsonb FROM ml.model WHERE id = %s", (model,)).fetchone()[0]
    with db.connect() as conn:
        row = pairing.create(conn, "b-twin", scored["thermal"], model)
        conn.commit()
    assert row["protocol"] == "m2" and row["status"] == "DRAFT"              # the trigger accepted the label m2


def test_padded_protocols_are_refused_in_both_layers(env, pg, scored, copies):
    from bm_common import db
    from bm_common.problems import ApiError
    from twin import pairing
    padded = copies(scored["m21"], protocol=" m2.1")
    with db.connect() as conn, pytest.raises(ApiError) as exc:
        pairing.create(conn, "b-twin", scored["thermal"], padded)
    assert exc.value.code == "VALIDATION_FAILED" and "control_protocol_approved" in exc.value.detail
    ins = ("INSERT INTO twin.model_pairing (id, building_id, thermal_model_id, control_model_id, status, protocol, "
           "composed_at, activated_at) VALUES (gen_random_uuid(), 'b-twin', %s, %s, 'ACTIVE', %s, now(), now())")
    with _twin_conn(pg) as twin:
        for model, label in ((scored["m21"], " m2.1"), (scored["m21"], "m2.1 "), (padded, " m2.1")):
            with pytest.raises(psycopg.errors.CheckViolation):
                twin.execute(ins, (scored["thermal"], model, label))
    assert env.execute("SELECT count(*) FROM twin.model_pairing WHERE building_id = 'b-twin'").fetchone()[0] == 0


def test_twin_login_cannot_switch_off_the_safeguards(env, pg):
    attempts = ["ALTER TABLE twin.model_pairing DISABLE TRIGGER model_pairing_check",
                "ALTER TABLE twin.model_pairing DISABLE TRIGGER ALL",
                "ALTER TABLE twin.model_pairing DROP CONSTRAINT model_pairing_active_protocol_ck",
                "DROP TRIGGER model_pairing_check ON twin.model_pairing",
                "CREATE OR REPLACE FUNCTION twin.check_model_pairing() RETURNS trigger LANGUAGE plpgsql AS $$BEGIN RETURN NEW; END$$",
                "SET session_replication_role = replica"]
    with _twin_conn(pg) as twin:
        for sql in attempts:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                twin.execute(sql)
    state = env.execute("""SELECT t.tgenabled, t.tgfoid::regproc::text,
                                  (SELECT count(*) FROM pg_constraint WHERE conname = 'model_pairing_active_protocol_ck')
                             FROM pg_trigger t WHERE t.tgname = 'model_pairing_check'""").fetchone()
    assert tuple(state) == ("O", "twin.check_model_pairing", 1)


@pytest.fixture(scope="module")
def v10_db_preflight():
    with PostgresContainer("postgres:16.16-alpine", username="postgres", password="postgres", dbname="buildingmind") as c:
        conn = psycopg.connect(host=c.get_container_host_ip(), port=c.get_exposed_port(5432), user="postgres",
                               password="postgres", dbname="buildingmind", autocommit=True)
        for m in MIGRATIONS:
            if m.name.startswith("V11__"):
                break
            conn.execute(m.read_text())
        yield conn
        conn.close()


@pytest.mark.parametrize("condition", ["mislabelled_draft", "active_m22", "active_unknown"])
def test_each_v11_preflight_condition_alone_stops_the_migration(v10_db_preflight, condition):
    """V11 never succeeds on this database: every case leaves it at V10, unchanged."""
    db = v10_db_preflight
    n = {"mislabelled_draft": 1, "active_m22": 2, "active_unknown": 3}[condition]
    building, thermal, control, pid = (f"b-pf{n}", f"00000000-0000-0000-0000-0000000003{n}0",
                                       f"00000000-0000-0000-0000-0000000003{n}1", f"00000000-0000-0000-0000-0000000003{n}2")
    model_protocol, label, status = {"mislabelled_draft": ("m2.2", "m2.1", "DRAFT"),
                                     "active_m22": ("m2.2", "m2.2", "ACTIVE"),
                                     "active_unknown": ("m9", "m9", "ACTIVE")}[condition]
    db.execute("INSERT INTO core.building (id, name, timezone) VALUES (%s, %s, 'UTC')", (building, building))
    for mid, kind, extra in ((thermal, "thermal", {}), (control, "control", {"thermal_model_id": thermal, "protocol": model_protocol})):
        db.execute("""INSERT INTO ml.model (id, module, building_id, name, version, algorithm, status, metrics, trained_at)
                      VALUES (%s, 'digital-twin', %s, %s, 'v', 'x', 'READY', %s, now())""",
                   (mid, building, f"{building}-{kind}", Jsonb({"kind": kind, "test_scored_at": "2026-12-09T10:45:34+00:00", **extra})))
    db.execute("INSERT INTO twin.twin_model (id, building_id, backend, version) VALUES (%s, %s, 'DATA_DRIVEN', 'v')", (thermal, building))
    db.execute("""INSERT INTO twin.model_pairing (id, building_id, thermal_model_id, control_model_id, status, protocol,
                                                  composed_at, activated_at)
                  VALUES (%s, %s, %s, %s, %s, %s, now(), CASE WHEN %s = 'ACTIVE' THEN now() END)""",
               (pid, building, thermal, control, status, label, status))
    schema = _schema_state(db)
    data = db.execute("SELECT id::text, p::text FROM twin.model_pairing p ORDER BY id").fetchall()
    with pytest.raises(psycopg.errors.CheckViolation) as exc:
        db.execute(V11.read_text())
    message = str(exc.value)
    mislabelled, unapproved = message.split("control model's: [")[1].split("]")[0], message.split("unapproved protocol: [")[1].split("]")[0]
    if condition == "mislabelled_draft":
        assert (mislabelled, unapproved) == (pid, "")
    else:
        assert (mislabelled, unapproved) == ("", pid)
    assert _schema_state(db) == schema
    assert db.execute("SELECT id::text, p::text FROM twin.model_pairing p ORDER BY id").fetchall() == data
    db.execute("DELETE FROM twin.model_pairing WHERE id = %s", (pid,))           # test rows only


# ---------------------------------------------------------------- CLI

def _cli(monkeypatch, capsys, *argv):
    from twin import experiments
    monkeypatch.setattr(sys, "argv", ["experiments", *argv])
    experiments.main()
    return json.loads(capsys.readouterr().out)


def test_cli_pairing_operations(env, scored, copies, monkeypatch, capsys):
    out = _cli(monkeypatch, capsys, "pairing-create", "--building", "b-twin", "--thermal", scored["thermal"],
               "--control", scored["m21"], "--note", "test")
    pid = out["pairing_id"]
    assert out["status"] == "DRAFT" and out["composed"] and out["energy_basis"] == "HVAC_THERMAL" and out["note"] == "test"
    report = _cli(monkeypatch, capsys, "pairing-validate", "--pairing", pid)
    assert report["ok"] and report["for_activation"] and not report["failed"]
    assert _cli(monkeypatch, capsys, "pairing-activate", "--pairing", pid)["status"] == "ACTIVE"
    listed = _cli(monkeypatch, capsys, "pairing-list", "--building", "b-twin")
    assert [(r["pairing_id"], r["status"]) for r in listed] == [(pid, "ACTIVE")]
    shown = _cli(monkeypatch, capsys, "pairing-show", "--pairing", pid)
    assert shown["thermal_model_id"] == scored["thermal"] and shown["control_model_id"] == scored["m21"]
    assert "zones" in shown["scenario_envelope"]
    assert _cli(monkeypatch, capsys, "pairing-retire", "--pairing", pid)["status"] == "RETIRED"

    unscored = copies(scored["m21"], drop=("test_scored_at",))
    out = _cli(monkeypatch, capsys, "pairing-create", "--building", "b-twin", "--thermal", scored["thermal"], "--control", unscored)
    with pytest.raises(SystemExit) as exc:                                    # failed checks: non-zero exit, report kept
        _cli(monkeypatch, capsys, "pairing-validate", "--pairing", out["pairing_id"])
    assert "control_test_scored" in str(exc.value)
    assert env.execute("SELECT checks->>'ok' FROM twin.model_pairing WHERE id = %s", (out["pairing_id"],)).fetchone()[0] == "false"
    with pytest.raises(SystemExit) as exc:
        _cli(monkeypatch, capsys, "pairing-activate", "--pairing", out["pairing_id"])
    assert str(exc.value).startswith("CONFLICT")
    with pytest.raises(SystemExit) as exc:
        _cli(monkeypatch, capsys, "pairing-create", "--building", "b-short", "--thermal", scored["thermal"], "--control", scored["m2"])
    assert str(exc.value).startswith("VALIDATION_FAILED")
    with pytest.raises(SystemExit) as exc:
        _cli(monkeypatch, capsys, "pairing-show")
    assert "--pairing" in str(exc.value)
    with pytest.raises(SystemExit):
        _cli(monkeypatch, capsys, "table")                                    # model commands still need --building

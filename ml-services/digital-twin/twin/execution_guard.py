"""Execution guard for scenario use (milestone 3, stage 2a, M2a.4; research doc 13.13 parts 2 and 9).

Two parts:
- M2a.4a, the pure cross-bundle compatibility check. _compatible(snapshot, thermal, control) decides
  whether one pairing's thermal and control models, each already verified (M2a.2) and validated into an
  immutable view (M2a.3), belong together. It returns a sealed CompatiblePairing or raises the internal
  GuardRefused.
- M2a.4b, run_guarded(pairing_id, fn): the database orchestration around it (described after the pure
  part, at "Guarded execution" below).

Why pure. The check is deterministic and runs only on the values it is given: no database, filesystem,
network, manifest lookup, artefact loading or logging, and nothing is mutated. Identity comes from the
views' manifest entries (frozen ApprovedModel values), never from a raw bundle or a database row, so
the check cannot be swayed by mutable rows or files and can be tested exhaustively without Docker. It
must not touch the database because M2a.4b owns every transaction boundary: rows are read and locked
there, and the check runs on the snapshot taken from the locked row.

Rules (they restate how control_training.train builds a control model from its thermal model; nothing
here is a new physical assumption, threshold or tolerance):
- C1 models: the pairing names exactly the views' manifest model ids; the thermal entry is a thermal
  model and the control entry a control model; the two ids differ. Every entry is re-checked with
  manifest.validate_entry (a pure format check; the manifest itself is not read).
- C2 thermal identity: the control view's thermal_model_id (the bundle-level id, which M2a.3 already
  ties to spec.thermal_model_id) equals the pairing's and the thermal entry's model id.
- C3 thermal version: the control view's thermal_version equals the thermal entry's version, exactly.
- C4 building: pairing, thermal entry and control entry name the same building, which is not excluded
  (manifest.SCENARIO_EXCLUDED_BUILDINGS).
- C5 protocol: the control view's protocol equals its entry's and the pairing's, and is one of
  manifest.SCENARIO_CONTROL_PROTOCOLS (m2, m2.1; m2.2 is never accepted). A thermal entry has no protocol.
- C6 zone sets: training turns every thermal zone into a control zone or a skipped control zone
  (control_training.py, the zone loop of train), so control zones and control skipped zones are
  disjoint and together exactly the thermal zones. Nothing missing or extra is discarded.
- C7 per control zone: the thermal zone has a valve (kind not None), the same kind, the control zone's
  thermal_structure is the thermal zone's structure, and the thermal zone is plausible (training skips
  zones without a valve and implausible thermal zones).
- C8 switch-over and power: each control zone's switch_over_trm_degc is exactly
  control.switch_over(kind, thermal params) (fit_zone stores that very value; same function, same
  floats, so equality is exact, as M2a.3 compares the valve time constant). Every power zone is a thermal
  zone with a valve (control_training.fit_power).

Failures. Any refusal raises GuardRefused carrying one fixed reason code from REASONS and nothing else:
no id, building, version, zone, path or hash. It is raised outside any exception handler, so it has no
cause or context. GuardRefused is internal and is not an API error: M2a.4b turns it into the generic
MODEL_NOT_READY response and logs the reason code only. A wrong argument type is a caller defect and
raises TypeError (as validate_bundle).

What _compatible cannot check itself, run_guarded enforces:
- thermal and control come from validate_bundle(load_verified(model_id)) in the same guarded call; a
  view is never built any other way, and no VerifiedArtefact is constructed in production code;
- the views' entries equal what manifest.approved() returns for the pairing's model ids at lock time;
- the snapshot is taken from the twin.model_pairing row read under FOR SHARE (canonical id::text values),
  after checking it exists and is ACTIVE, and the model rows' status, test-scored state and identity are
  checked against the same entries in that transaction;
- GuardRefused never leaves the guard: it becomes ApiError("MODEL_NOT_READY", "Pairing unavailable or
  failed verification"), raised outside the handler.

Guarded execution (M2a.4b). run_guarded(pairing_id, fn) returns fn(CompatiblePairing) only after three
phases have accepted the pairing:
1. Preflight: one short read-only transaction without row locks reads the pairing row, both ml.model
   rows and the thermal twin.twin_model row, and checks them against the manifest entries (approved() for
   the pairing's model ids): pairing ACTIVE with an allowed protocol; each model row present, of the
   entry's module, kind, building, version and artefact hash, READY or ACTIVE, and test-scored; the
   control row's protocol (missing = m2, as V11) and thermal model id equal to the entries'. The state
   compared later is captured in frozen values. The connection is rolled back and closed before step 2.
2. Artefacts, with no database connection open: load_verified (manifest digest, one read, one
   deserialization) and validate_bundle for each model, then _compatible. Loading can take long and runs
   untrusted-size work; holding a transaction (and so a snapshot and possibly locks) open across it would
   block writers such as test evaluation and keep row versions alive for no benefit.
3. Locked recheck and callback: a new transaction sets lock_timeout to 3 s (SET LOCAL) and takes FOR SHARE
   locks in a fixed order: pairing, thermal ml.model, thermal twin.twin_model, control ml.model. The rows
   are re-read under those locks and must pass every preflight check again and equal the preflight state
   exactly (status, activation time, versions, test-scored stamps, ...); approved() must still return the
   same entries, equal to the views' entries; _compatible runs again on the locked snapshot. Only then is
   fn called, while the transaction and its locks are still held.
Why shared locks: FOR SHARE blocks UPDATE and DELETE of those rows (retiring the pairing, a model status or
metrics change, test scoring, which locks ml.model FOR UPDATE) for as long as fn runs, while other guarded
runs and readers proceed. Why this order: training.evaluate locks ml.model FOR UPDATE and then updates
twin.twin_model, so the thermal ml.model row is locked before its twin.twin_model row here too; with one
global order no two guards, and no guard and evaluation, can wait on each other in a cycle. lock_timeout
bounds the wait: a row held by a writer for 3 s refuses the run instead of hanging. Why fn runs under the
locks: the rows fn's result depends on cannot change between the last check and the end of fn. Why the
transaction always rolls back: the guard writes nothing, and nothing done on its connection may ever be
committed; it is rolled back and closed whether fn returns or raises, which also releases the locks.
fn receives only the CompatiblePairing (sealed snapshot and immutable views), never the connection or a
raw bundle dict.

Failures. Every pairing, model, manifest, artefact, bundle, compatibility and lock-timeout failure raises
ApiError("MODEL_NOT_READY", GUARD_DETAIL); settings and database failures raise
ApiError("DEPENDENCY_UNAVAILABLE", DB_DETAIL). Both are raised outside any exception handler, carry no
id, path, hash, row content, SQL or exception text, and are logged as one fixed code from GUARD_REASONS
(plus the GuardRefused code for compatibility). Exceptions raised by fn propagate unchanged after the
rollback. If the rollback after a successful fn fails, the connection was lost while fn ran (terminated
session, idle-in-transaction timeout, network failure): the server then ended the transaction and released
its locks at an unknown point during fn, so fn's result is discarded and DEPENDENCY_UNAVAILABLE is raised
(fail closed; reason connection_lost). Programming defects (TypeError for a non-str pairing id or a
non-callable fn, AttributeError, ...) and KeyboardInterrupt / SystemExit are not converted.

Limits. The verification pins are in memory and last one call: nothing is cached, the next call verifies
again. Shared locks do not queue behind a waiting writer: overlapping guarded runs keep a retirement or
model change waiting (it never lands under a running fn) until no fn holds the rows. The locks cover only
the four rows named above; the artefact files are not locked, which is safe because fn only receives the
views verified in step 2 (the files are never reopened). The views are
sealed against ordinary construction and assignment, not against deliberate tampering in the same
process (object.__setattr__); fn is trusted code. A matching SHA-256 proves the bytes are the ones the
manifest approves; it does not make pickle/joblib deserialization safe (verified_loader's trust boundary
applies unchanged). The production manifest is empty in stage 2a, so run_guarded refuses every pairing.

Stage 2a boundary (13.13 part 3): no CLI, HTTP route, scenario execution or persistence; nothing outside
the tests calls run_guarded.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, TypeVar

from bm_common.problems import ApiError
from twin import bundle_validation, control, manifest, verified_loader
from twin.bundle_validation import ControlView, ThermalView
from twin.manifest import ApprovedModel

# The database modules (psycopg, bm_common.db, bm_common.settings) are imported inside the guarded-execution
# functions only: importing this module for the pure check stays free of database dependencies.

log = logging.getLogger(__name__)
T = TypeVar("T")

# The only reason codes GuardRefused ever carries.
REASONS = frozenset({
    "bad_snapshot", "model_identity", "thermal_identity", "thermal_version", "building", "protocol",
    "zones", "zone_kind", "thermal_structure", "plausibility", "switch_over", "power"})

_SEAL = object()


@dataclass(frozen=True, slots=True)
class PairingSnapshot:
    """The identity fields of one twin.model_pairing row, as M2a.4b reads them (id::text values).
    Its fields are checked by _compatible, not on construction, so a malformed row is refused there."""
    pairing_id: str
    building_id: str
    thermal_model_id: str
    control_model_id: str
    protocol: str


@dataclass(frozen=True, slots=True)
class CompatiblePairing:
    """Proof that _compatible accepted these exact inputs. Sealed: only _compatible creates one."""
    snapshot: PairingSnapshot
    thermal: ThermalView
    control: ControlView
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._seal is not _SEAL:
            raise TypeError("CompatiblePairing is created only by the execution guard")


class GuardRefused(Exception):
    """Internal fail-closed refusal; args are exactly (reason,), a code from REASONS. Never an API error."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class _Incompatible(Exception):
    """Internal only: carries a fixed reason code; never leaves this module."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _compatible(snapshot: PairingSnapshot, thermal: ThermalView, control_view: ControlView) -> CompatiblePairing:
    """The sealed CompatiblePairing if the pairing and its two validated views belong together
    (C1-C8 above); otherwise GuardRefused with a fixed reason code. Pure: reads only its arguments."""
    if type(snapshot) is not PairingSnapshot:
        raise TypeError("_compatible needs a PairingSnapshot")
    if type(thermal) is not ThermalView or type(control_view) is not ControlView:
        raise TypeError("_compatible needs a ThermalView and a ControlView from validate_bundle")
    reason = None
    try:
        _check(snapshot, thermal, control_view)
    except _Incompatible as refused:
        reason = refused.reason
    if reason is not None:                               # raised outside the handler: no cause, no context
        raise GuardRefused(reason)
    return CompatiblePairing(snapshot=snapshot, thermal=thermal, control=control_view, _seal=_SEAL)


def _check(snapshot: PairingSnapshot, thermal: ThermalView, control_view: ControlView) -> None:
    _snapshot_format(snapshot)
    t, c = _entry(thermal.model), _entry(control_view.model)
    # C1: the pairing's models are the views' manifest models, of the right kinds, and distinct.
    if t.kind != "thermal" or c.kind != "control" or t.model_id == c.model_id:
        raise _Incompatible("model_identity")
    if snapshot.thermal_model_id != t.model_id or snapshot.control_model_id != c.model_id:
        raise _Incompatible("model_identity")
    # C4: one building, not excluded.
    if not snapshot.building_id == t.building_id == c.building_id \
            or snapshot.building_id in manifest.SCENARIO_EXCLUDED_BUILDINGS:
        raise _Incompatible("building")
    # C5: one approved controller protocol; thermal models carry none.
    if t.protocol is not None or control_view.protocol not in manifest.SCENARIO_CONTROL_PROTOCOLS \
            or not snapshot.protocol == control_view.protocol == c.protocol:
        raise _Incompatible("protocol")
    # C2, C3: the control model was fitted against exactly this thermal model and version.
    if not control_view.thermal_model_id == snapshot.thermal_model_id == t.model_id:
        raise _Incompatible("thermal_identity")
    if control_view.thermal_version != t.version:
        raise _Incompatible("thermal_version")
    _zones(thermal, control_view)


def _canonical_uuid(value: str) -> bool:
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _snapshot_format(snapshot: PairingSnapshot) -> None:
    """Exact str fields (checked before any comparison), canonical lowercase uuids for the three ids,
    and a non-empty building and protocol (their values are then matched against the entries)."""
    values = (snapshot.pairing_id, snapshot.building_id, snapshot.thermal_model_id, snapshot.control_model_id,
              snapshot.protocol)
    if any(type(v) is not str for v in values):
        raise _Incompatible("bad_snapshot")
    ids = (snapshot.pairing_id, snapshot.thermal_model_id, snapshot.control_model_id)
    if not all(_canonical_uuid(v) for v in ids) or not snapshot.building_id or not snapshot.protocol:
        raise _Incompatible("bad_snapshot")


def _entry(entry: object) -> ApprovedModel:
    """The view's manifest entry, re-checked for format (manifest.validate_entry reads only its argument)."""
    if type(entry) is not ApprovedModel:
        raise _Incompatible("model_identity")
    try:
        manifest.validate_entry(entry)
    except ApiError:
        raise _Incompatible("model_identity") from None
    return entry


def _zones(thermal: ThermalView, control_view: ControlView) -> None:
    controlled, skipped = control_view.zones.keys(), control_view.skipped.keys()
    # C6: every thermal zone is exactly one of a control zone or a skipped control zone.
    if controlled & skipped or (controlled | skipped) != thermal.zones.keys():
        raise _Incompatible("zones")
    for z, cz in control_view.zones.items():
        tz = thermal.zones[z]
        # C7: same valve kind (a valve is required), same thermal structure, plausible thermal zone.
        if tz.kind is None or cz.kind != tz.kind:
            raise _Incompatible("zone_kind")
        if cz.thermal_structure != tz.structure:
            raise _Incompatible("thermal_structure")
        if tz.plausible is not True:
            raise _Incompatible("plausibility")
        # C8: the switch-over training stored is the one the thermal parameters give.
        expected = control.switch_over(tz.kind, tz.params)
        if (expected is None) != (cz.switch_over_trm_degc is None) or \
                (expected is not None and cz.switch_over_trm_degc != expected):
            raise _Incompatible("switch_over")
    power = control_view.power
    if power is not None:
        for z in power.zones:
            tz = thermal.zones.get(z)
            if tz is None or tz.kind is None:            # C8: power zones are thermal zones with a valve
                raise _Incompatible("power")


# ---------------------------------------------------------------- guarded execution (M2a.4b)

GUARD_DETAIL = "Pairing unavailable or failed verification"
DB_DETAIL = "Database unavailable"
LOCK_TIMEOUT = "3s"                      # SET LOCAL lock_timeout in the locked phase
USABLE = ("READY", "ACTIVE")             # model statuses a pairing may use (pairing.USABLE, the V10 trigger)
DEFAULT_PROTOCOL = "m2"                  # a control model without a protocol (pairing.DEFAULT_PROTOCOL, V11)
# Failures answered with DEPENDENCY_UNAVAILABLE; every other reason is MODEL_NOT_READY.
_DB_REASONS = frozenset({"config_error", "db_connect", "db_error", "connection_lost"})
# The only values ever logged by run_guarded (a compatibility refusal also logs its REASONS code).
GUARD_REASONS = frozenset({
    "bad_pairing_id", "pairing_missing", "pairing_inactive", "pairing_protocol", "pairing_identity",
    "not_approved", "model_missing", "model_identity", "model_status", "not_test_scored", "protocol",
    "artefact", "bundle", "manifest_changed", "compatibility", "changed", "lock_timeout", *_DB_REASONS})

# One shape per row, as compared between the preflight and the locked phase (id::text, as pairing.py reads).
_PAIRING_SQL = """SELECT id::text AS pairing_id, building_id, thermal_model_id::text AS thermal_model_id,
                         control_model_id::text AS control_model_id, status, protocol, activated_at
                    FROM twin.model_pairing WHERE id = %s::uuid"""
_MODEL_SQL = """SELECT id::text AS model_id, module, building_id, version, status, artefact_sha256,
                       metrics ->> 'kind' AS kind, metrics ->> 'test_scored_at' AS test_scored_at,
                       metrics ->> 'protocol' AS protocol, metrics ->> 'thermal_model_id' AS thermal_model_id
                  FROM ml.model WHERE id = %s::uuid"""
_TWIN_SQL = """SELECT id::text AS model_id, building_id, version FROM twin.twin_model WHERE id = %s::uuid"""
_SHARE = " FOR SHARE"


@dataclass(frozen=True, slots=True)
class _PairingRow:
    pairing_id: str
    building_id: str
    thermal_model_id: str
    control_model_id: str
    status: str
    protocol: str
    activated_at: datetime | None


@dataclass(frozen=True, slots=True)
class _ModelRow:
    model_id: str
    module: str
    building_id: str | None
    version: str
    status: str
    artefact_sha256: str | None
    kind: str | None
    test_scored_at: str | None
    protocol: str | None
    thermal_model_id: str | None


@dataclass(frozen=True, slots=True)
class _TwinRow:
    model_id: str
    building_id: str
    version: str


@dataclass(frozen=True, slots=True)
class _State:
    """Everything the locked phase compares with the preflight: the four rows and the two entries."""
    pairing: _PairingRow
    thermal: _ModelRow
    twin: _TwinRow
    control: _ModelRow
    thermal_entry: ApprovedModel
    control_entry: ApprovedModel

    def snapshot(self) -> PairingSnapshot:
        p = self.pairing
        return PairingSnapshot(pairing_id=p.pairing_id, building_id=p.building_id,
                               thermal_model_id=p.thermal_model_id, control_model_id=p.control_model_id,
                               protocol=p.protocol)


class _Refused(Exception):
    """Internal only: carries a fixed reason code from GUARD_REASONS; never leaves this module."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def run_guarded(pairing_id: str, fn: Callable[[CompatiblePairing], T]) -> T:
    """fn(CompatiblePairing) for an ACTIVE, approved, verified and compatible pairing, called while the
    pairing's rows are locked FOR SHARE in a transaction that is always rolled back afterwards. Refusals are
    MODEL_NOT_READY (GUARD_DETAIL) or DEPENDENCY_UNAVAILABLE (DB_DETAIL); fn's own exceptions propagate."""
    if type(pairing_id) is not str:
        raise TypeError("run_guarded needs the pairing id as a str")
    if not callable(fn):
        raise TypeError("run_guarded needs a callable")
    reason = None
    try:
        key = _pairing_key(pairing_id)
        state = _preflight(key)                                   # phase 1: rows, no locks; closed after
        thermal, control_view = _verify_artefacts(state)          # phase 2: no connection open
        _compatible_or_refuse(state.snapshot(), thermal, control_view)
    except _Refused as refused:
        reason = refused.reason
    if reason is not None:
        _refuse(reason)
    with ExitStack() as stack:                                    # phase 3: locks, recheck, callback
        try:
            conn = _connect(stack)
            compatible = _locked_recheck(conn, key, state, thermal, control_view)
        except _Refused as refused:
            reason = refused.reason
        if reason is not None:
            _refuse(reason)                                       # the stack still rolls back and closes
        result = fn(compatible)                                   # locks held; rolled back on any exit
        if not _rolled_back(conn):                                # locks possibly lost during fn: discard
            _refuse("connection_lost")
        return result


def _refuse(reason: str) -> None:
    """Raise the generic refusal for a fixed reason (outside any handler: no cause, no context)."""
    log.warning("execution guard refused: %s", reason if reason in GUARD_REASONS else "unknown")
    if reason in _DB_REASONS:
        raise ApiError("DEPENDENCY_UNAVAILABLE", DB_DETAIL)
    raise ApiError("MODEL_NOT_READY", GUARD_DETAIL)


def _pairing_key(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError:
        raise _Refused("bad_pairing_id") from None


def _compatible_or_refuse(snapshot: PairingSnapshot, thermal: ThermalView,
                          control_view: ControlView) -> CompatiblePairing:
    try:
        return _compatible(snapshot, thermal, control_view)
    except GuardRefused as refused:
        log.warning("execution guard compatibility refusal: %s",
                    refused.reason if refused.reason in REASONS else "unknown")
        raise _Refused("compatibility") from None


# ---------------------------------------------------------------- database access

def _connect(stack: ExitStack) -> Any:
    """A connection (bm_common.db) whose transaction is always rolled back and which is always closed when
    stack exits: never committed, whatever happens inside."""
    import psycopg
    from bm_common import db
    from bm_common.settings import get_settings
    try:
        settings = get_settings()
    except Exception:                                             # e.g. a malformed BM_* value
        raise _Refused("config_error") from None
    try:
        conn = stack.enter_context(db.connect(settings))
    except psycopg.Error:
        raise _Refused("db_connect") from None
    stack.callback(_discard, conn)                                # runs before db.connect's exit
    return conn


def _rolled_back(conn: Any) -> bool:
    """Roll back after fn returned. False if that fails: the connection was lost while fn ran, so the
    transaction (and its locks) may have ended before fn did."""
    import psycopg
    try:
        conn.rollback()
    except psycopg.Error:
        return False
    return True


def _discard(conn: Any) -> None:
    """Roll back and close. A closed connection makes db.connect's exit a no-op, so nothing is committed.
    A failed rollback is logged and the connection closed anyway (closing aborts the transaction)."""
    import psycopg
    try:
        conn.rollback()
    except psycopg.Error:
        log.warning("execution guard: rollback failed; closing the connection")
    finally:
        conn.close()


def _row(conn: Any, sql: str, value: str) -> dict[str, Any] | None:
    import psycopg
    try:
        return conn.execute(sql, (value,)).fetchone()
    except psycopg.errors.LockNotAvailable:                       # lock_timeout elapsed
        raise _Refused("lock_timeout") from None
    except psycopg.Error:
        raise _Refused("db_error") from None


def _statement(conn: Any, sql: str) -> None:
    import psycopg
    try:
        conn.execute(sql)
    except psycopg.Error:
        raise _Refused("db_error") from None


def _preflight(key: str) -> _State:
    """Phase 1: one read-only transaction, no row locks; rolled back and closed before returning."""
    with ExitStack() as stack:
        conn = _connect(stack)
        _statement(conn, "SET TRANSACTION READ ONLY")
        return _read_state(conn, key, "")


def _locked_recheck(conn: Any, key: str, before: _State, thermal: ThermalView,
                    control_view: ControlView) -> CompatiblePairing:
    """Phase 3: the same rows under FOR SHARE, in the fixed order, must pass every check again and equal
    the preflight state; the manifest must still give the views' entries."""
    _statement(conn, f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    now = _read_state(conn, key, _SHARE)
    if now != before:
        raise _Refused("changed")
    if thermal.model != now.thermal_entry or control_view.model != now.control_entry:
        raise _Refused("manifest_changed")
    return _compatible_or_refuse(now.snapshot(), thermal, control_view)


def _read_state(conn: Any, key: str, lock: str) -> _State:
    """Reads (and with lock, locks) pairing, thermal ml.model, thermal twin.twin_model and control ml.model,
    in this order, checking each against the manifest before the next is touched."""
    pairing = _pairing_row(_row(conn, _PAIRING_SQL + lock, key), key)
    thermal_entry = _approved(pairing.thermal_model_id, "thermal")
    control_entry = _approved(pairing.control_model_id, "control")
    thermal = _model_row(_row(conn, _MODEL_SQL + lock, thermal_entry.model_id), thermal_entry)
    twin = _twin_row(_row(conn, _TWIN_SQL + lock, thermal_entry.model_id), thermal_entry)
    control_row = _model_row(_row(conn, _MODEL_SQL + lock, control_entry.model_id), control_entry)
    if (control_row.protocol or DEFAULT_PROTOCOL) != control_entry.protocol \
            or control_entry.protocol != pairing.protocol:
        raise _Refused("protocol")
    if control_row.thermal_model_id != thermal_entry.model_id:
        raise _Refused("model_identity")
    return _State(pairing=pairing, thermal=thermal, twin=twin, control=control_row,
                  thermal_entry=thermal_entry, control_entry=control_entry)


# ---------------------------------------------------------------- row checks (pure)

def _pairing_row(row: dict[str, Any] | None, key: str) -> _PairingRow:
    if row is None:
        raise _Refused("pairing_missing")
    try:
        pairing = _PairingRow(**row)
    except TypeError:                                             # an unexpected column set
        raise _Refused("db_error") from None
    if pairing.pairing_id != key:
        raise _Refused("pairing_identity")
    if pairing.status != "ACTIVE":
        raise _Refused("pairing_inactive")
    if pairing.protocol not in manifest.SCENARIO_CONTROL_PROTOCOLS:
        raise _Refused("pairing_protocol")
    return pairing


def _approved(model_id: str, kind: str) -> ApprovedModel:
    """The manifest entry for a model the pairing names; the manifest is the trust anchor, not the row."""
    try:
        entry = manifest.approved(model_id)
    except ApiError:                                              # FORBIDDEN or VALIDATION_FAILED
        raise _Refused("not_approved") from None
    if entry.kind != kind or entry.model_id != model_id:
        raise _Refused("model_identity")
    return entry


def _model_row(row: dict[str, Any] | None, entry: ApprovedModel) -> _ModelRow:
    if row is None:
        raise _Refused("model_missing")
    try:
        model = _ModelRow(**row)
    except TypeError:
        raise _Refused("db_error") from None
    if (model.model_id, model.module, model.building_id, model.version, model.kind, model.artefact_sha256) \
            != (entry.model_id, entry.module, entry.building_id, entry.version, entry.kind, entry.artefact_sha256):
        raise _Refused("model_identity")
    if model.status not in USABLE:
        raise _Refused("model_status")
    if not model.test_scored_at:
        raise _Refused("not_test_scored")
    return model


def _twin_row(row: dict[str, Any] | None, entry: ApprovedModel) -> _TwinRow:
    if row is None:
        raise _Refused("model_missing")
    try:
        twin = _TwinRow(**row)
    except TypeError:
        raise _Refused("db_error") from None
    if (twin.model_id, twin.building_id, twin.version) != (entry.model_id, entry.building_id, entry.version):
        raise _Refused("model_identity")
    return twin


# ---------------------------------------------------------------- artefacts (no connection open)

def _verify_artefacts(state: _State) -> tuple[ThermalView, ControlView]:
    """Phase 2: manifest approval -> load_verified -> validate_bundle, per model. Only the immutable views
    are kept; the deserialized bundle dicts are dropped here."""
    thermal = _view(state.thermal_entry)
    control_view = _view(state.control_entry)
    if type(thermal) is not ThermalView or type(control_view) is not ControlView:
        raise _Refused("bundle")
    return thermal, control_view


def _view(entry: ApprovedModel) -> ThermalView | ControlView:
    try:
        artefact = verified_loader.load_verified(entry.model_id)
    except ApiError:                                              # MODEL_NOT_READY, FORBIDDEN, VALIDATION_FAILED
        raise _Refused("artefact") from None
    if artefact.model != entry:                                   # the manifest changed since the preflight
        raise _Refused("manifest_changed")
    try:
        return bundle_validation.validate_bundle(artefact)
    except ApiError:
        raise _Refused("bundle") from None

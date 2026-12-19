"""Execution guard for scenario use (milestone 3, stage 2a, M2a.4; research doc 13.13 parts 2 and 9).

M2a.4a, this module so far: the pure cross-bundle compatibility check. _compatible(snapshot, thermal,
control) decides whether one pairing's thermal and control models, each already verified (M2a.2) and
validated into an immutable view (M2a.3), belong together. It returns a sealed CompatiblePairing or
raises the internal GuardRefused. The database orchestration (M2a.4b: run_guarded, the pairing and model
row checks, FOR SHARE locks, loading) is not implemented here.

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

Assumptions M2a.4b must enforce (not checkable here):
- thermal and control come from validate_bundle(load_verified(model_id)) in the same guarded call; a
  view is never built any other way, and no VerifiedArtefact is constructed in production code;
- the views' entries equal what manifest.approved() returns for the pairing's model ids at lock time;
- the snapshot is taken from the twin.model_pairing row read under FOR SHARE (canonical id::text values),
  after checking it exists and is ACTIVE, and the model rows' status, test-scored state and identity are
  checked against the same entries in that transaction;
- GuardRefused never leaves the guard: it becomes ApiError("MODEL_NOT_READY", "Pairing unavailable or
  failed verification"), raised outside the handler.

Stage 2a boundary (13.13 part 3): no CLI, HTTP route, scenario execution or persistence; nothing outside
the tests uses this module.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from bm_common.problems import ApiError
from twin import control, manifest
from twin.bundle_validation import ControlView, ThermalView
from twin.manifest import ApprovedModel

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

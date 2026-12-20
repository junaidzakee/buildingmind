"""Capability, validity and per-step timelines for parsed scenario requests (milestone 3, stage 2b.2).

Works on a ScenarioRequest from twin.scenario_request; ends where the 2b.1 simulator begins: the result
of zone_timeline is the twin.scenario_timeline.Timeline that simulate_timeline takes. Nothing here runs
a model, reads a pairing or touches data; the caller passes the pairing's scope (the mapping
pairing.compose_scope builds and stores) and, for setpoint actions, the run's measured setpoint.

check_capability (approved decisions D6 and D12):
  * the request must name the scope's building and zones the scope lists (otherwise 400
    VALIDATION_FAILED); a zone the scope excludes is 422 CAPABILITY_MISSING with the stored reason;
  * backend: null (the building default, which is the data-driven twin) or DATA_DRIVEN; BOPTEST and
    ENERGYPLUS are 422 CAPABILITY_MISSING;
  * any non-null weather_override is 422 CAPABILITY_MISSING (no override or forecast capability);
  * SCHEDULE_SHIFT is 422 CAPABILITY_MISSING; any other action type must be one the zone's scope lists;
  * the scope's controller protocol must be in manifest.SCENARIO_CONTROL_PROTOCOLS, and every zone
    used must have a thermal structure, controller structure and valve kind the 2b.1 simulator supports.
    These re-check the scope; they never widen it. The scope is data, not proof of model identity: that
    stays with the stage 2a execution guard.

assess_validity: horizons over 24 h are out of distribution (approved milestone-3 design, research doc
section 11). The result is flagged (in_distribution False, with notes); only when the request sets
reject_out_of_distribution is it refused (422 OUT_OF_DISTRIBUTION, docs/architecture/API_CONTRACTS.md).
The 6-h HVAC_OFF / HVAC_REDUCE duration rule (decision 9) is NOT applied: using it in stage 2b is
decision D9, which is unapproved (research doc 13.13 part 6, 13.14 part 4).

zone_timeline (approved decision D5), over the action's half-open step window:
  * SET_SETPOINT: sp_delta = value - measured setpoint, step by step. The simulator adds the delta to the
    measured setpoint, so the controller sees sp + (value - sp): exactly value when value lies within
    [sp / 2, 2 sp] (the subtraction is then exact), otherwise within one unit in the last place of value
    (accepted, option A of the 2b.2 plan). The controller's integral start still reads the measured
    step-0 setpoint (control.integral_start), as in control.closed_loop.
  * HVAC_REDUCE: u_scale = value, the fraction of the delivered valve heat kept (0..1).
  * HVAC_OFF: valve_off. The controller's integral and the valve state keep running (2b.1), so a zone can
    rebound when the action ends: model behaviour, not a predicted real effect.
  * NO_ACTION: nothing.
A zone without actions gets the baseline timeline (Timeline.constant).

Software only: none of this says how well an intervention is predicted (no intervention ground truth;
what-if results are extrapolations).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from bm_common.problems import ApiError
from twin import rc
from twin.manifest import SCENARIO_CONTROL_PROTOCOLS
from twin.scenario_request import STEP_MIN, ScenarioRequest
from twin.scenario_timeline import CONTROLLER_STRUCTURES, SUPPORTED_KINDS, Timeline

SUPPORTED_BACKENDS = (None, "DATA_DRIVEN")
MAX_HORIZON_IN_DISTRIBUTION_MIN = 1440            # approved milestone-3 design (research doc 11)
NO_GROUND_TRUTH = "no intervention ground truth: intervention results are extrapolations"
ASSUMPTION_DEPENDENT = "assumption_dependent"


@dataclass(frozen=True, slots=True)
class ZoneCapability:
    zone_id: str
    actions: tuple[str, ...]
    setpoint: str
    valve_kind: str
    thermal_structure: str
    controller_structure: str


@dataclass(frozen=True, slots=True)
class Capability:
    backend: str                                  # resolved: DATA_DRIVEN
    protocol: str
    zones: Mapping[str, ZoneCapability]           # the zones the request's actions use (read-only)
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Validity:
    in_distribution: bool
    notes: tuple[str, ...]


def check_capability(request: ScenarioRequest, scope: Mapping) -> Capability:
    """The request against the pairing's scope: ApiError 400 VALIDATION_FAILED (building or zone not in
    the scope) or 422 CAPABILITY_MISSING, with every error of that kind; else the zones used."""
    if type(request) is not ScenarioRequest:
        raise TypeError("request must come from scenario_request.parse_request")
    building, protocol, zones, excluded, unsupported, scope_notes = _scope(scope)
    invalid: list[dict[str, str]] = []
    missing: list[dict[str, str]] = []
    if request.building_id != building:
        invalid.append(_error("building_id", "not the building of the scenario's pairing"))
    if request.backend not in SUPPORTED_BACKENDS:
        missing.append(_error("backend", "only the data-driven twin (DATA_DRIVEN) is available"))
    if request.has_weather_override:
        missing.append(_error("weather_override", "weather override is not supported"))
    if protocol not in SCENARIO_CONTROL_PROTOCOLS:
        missing.append(_error("pairing", "the pairing's controller protocol is not approved for scenarios"))
    used: dict[str, ZoneCapability] = {}
    for a in request.actions:
        path = f"actions[zone {a.zone_id!r}, {a.action_type}, start {a.start_offset_min}]"
        if a.zone_id in excluded:
            missing.append(_error(path, f"zone excluded from scenarios: {excluded[a.zone_id]}"))
            continue
        if a.zone_id not in zones:
            invalid.append(_error(path, "zone not in the pairing's scope"))
            continue
        zone = _zone(a.zone_id, zones[a.zone_id])
        if zone is None:
            missing.append(_error(path, "zone configuration not supported by the simulator"))
            continue
        used[a.zone_id] = zone
        if a.action_type == "SCHEDULE_SHIFT":
            missing.append(_error(path, "SCHEDULE_SHIFT: " + str(unsupported.get(
                "SCHEDULE_SHIFT", "not supported by the data-driven twin"))))
        elif a.action_type not in zone.actions:
            missing.append(_error(path, f"{a.action_type} is not supported for this zone"))
    _raise("VALIDATION_FAILED", "Scenario request does not match the pairing", invalid)
    _raise("CAPABILITY_MISSING", "Scenario request needs a capability the twin does not have", missing)
    notes = list(scope_notes)
    for zone_id in sorted(used):
        if used[zone_id].setpoint == ASSUMPTION_DEPENDENT and any(
                a.action_type == "SET_SETPOINT" for a in request.zone_actions(zone_id)):
            notes.append(f"zone {zone_id}: SET_SETPOINT results are assumption-dependent")
    if NO_GROUND_TRUTH not in notes:
        notes.append(NO_GROUND_TRUTH)
    return Capability(backend="DATA_DRIVEN", protocol=protocol, zones=MappingProxyType(dict(sorted(used.items()))),
                      notes=tuple(notes))


def assess_validity(request: ScenarioRequest) -> Validity:
    """Request-level validity: the horizon rule only (D9 not applied). Raises 422 OUT_OF_DISTRIBUTION
    only when the request sets reject_out_of_distribution."""
    if type(request) is not ScenarioRequest:
        raise TypeError("request must come from scenario_request.parse_request")
    flags: list[dict[str, str]] = []
    notes: list[str] = []
    if request.horizon_min > MAX_HORIZON_IN_DISTRIBUTION_MIN:
        flags.append(_error("horizon_min", "horizons over 24 h are out of distribution"))
    for a in request.actions:
        if a.action_type == "HVAC_REDUCE" and a.value == 1.0:
            notes.append(f"zone {a.zone_id}: HVAC_REDUCE with value 1 at minute {a.start_offset_min} "
                         "changes nothing")
    if flags and request.reject_out_of_distribution:
        _raise("OUT_OF_DISTRIBUTION", "Scenario is out of distribution", flags)
    return Validity(in_distribution=not flags,
                    notes=tuple(f"out of distribution: {f['message']}" for f in flags) + tuple(notes))


def zone_timeline(request: ScenarioRequest, zone_id: str, runs: int,
                  measured_setpoint: np.ndarray | None = None) -> Timeline:
    """The zone's per-step what-if inputs for runs x request.steps steps.

    measured_setpoint is the runs' measured setpoint (control.Runs.sp) for this zone. It is required when
    the zone has a SET_SETPOINT action and is checked whenever it is given: a numpy floating array (at
    most 64-bit) of exactly shape [runs, steps] (no broadcasting) with every value finite (_setpoint).
    Alignment is the caller's responsibility and is not, and cannot be, verified here: that row i is run
    i of the same control.Runs passed to simulate_timeline, that column k is step k of the request's
    horizon (the run's start equal to request.start), and that the setpoint is this zone's. A NumPy
    array's shape cannot prove any of these; a misaligned array of the right shape gives a wrong delta
    without an error. The 2b.1 interface is unchanged and no data access is added to check it."""
    if type(request) is not ScenarioRequest:
        raise TypeError("request must come from scenario_request.parse_request")
    if type(zone_id) is not str:
        raise TypeError("zone_id must be a str")
    if type(runs) is not int or runs < 0:
        raise TypeError("runs must be an int >= 0")
    steps = request.steps
    sp_measured = None if measured_setpoint is None else _setpoint(measured_setpoint, runs, steps)
    actions = request.zone_actions(zone_id)
    if any(a.action_type == "SET_SETPOINT" for a in actions) and sp_measured is None:
        raise ValueError("a SET_SETPOINT action needs the runs' measured setpoint")
    sp_delta = np.zeros((runs, steps))
    u_scale = np.ones((runs, steps))
    valve_off = np.zeros((runs, steps), dtype=bool)
    taken = np.zeros(steps, dtype=bool)
    for a in actions:
        if a.action_type not in ("SET_SETPOINT", "HVAC_REDUCE", "HVAC_OFF", "NO_ACTION"):
            raise ValueError("unsupported action type (run check_capability first)")
        if not a.effectful:
            continue
        lo, hi = a.first_step, a.end_step
        if not 0 <= lo < hi <= steps or taken[lo:hi].any():
            raise ValueError("action windows must lie within the horizon and not overlap")
        taken[lo:hi] = True
        if a.action_type == "SET_SETPOINT":
            sp_delta[:, lo:hi] = a.value - sp_measured[:, lo:hi]
        elif a.action_type == "HVAC_REDUCE":
            u_scale[:, lo:hi] = a.value
        else:
            valve_off[:, lo:hi] = True
    return Timeline(sp_delta=sp_delta, u_scale=u_scale, valve_off=valve_off)


# ---------------------------------------------------------------- helpers

def _scope(scope: object) -> tuple[str, str, Mapping, Mapping, Mapping, tuple[str, ...]]:
    """The fields of a stored pairing scope (pairing.compose_scope) this module reads; a malformed scope
    is the caller's error (ValueError), not the request's."""
    if not isinstance(scope, Mapping):
        raise TypeError("scope must be a mapping (pairing.compose_scope)")
    try:
        building, protocol = scope["building_id"], scope["protocol"]
        zones, excluded = scope["zones"], scope["excluded_zones"]
    except KeyError:
        raise ValueError("scope lacks building_id, protocol, zones or excluded_zones") from None
    unsupported = scope.get("unsupported_actions", {})
    notes = scope.get("notes", [])
    if (type(building) is not str or type(protocol) is not str or not isinstance(zones, Mapping)
            or not isinstance(excluded, Mapping) or not isinstance(unsupported, Mapping)
            or not isinstance(notes, (list, tuple)) or not all(type(n) is str for n in notes)):
        raise ValueError("malformed scope")
    return building, protocol, zones, excluded, unsupported, tuple(notes)


def _zone(zone_id: str, raw: object) -> ZoneCapability | None:
    if not isinstance(raw, Mapping):
        raise ValueError("malformed scope zone")
    actions = raw.get("actions")
    if not isinstance(actions, (list, tuple)) or not all(type(x) is str for x in actions):
        raise ValueError("malformed scope zone")
    if (raw.get("thermal_structure") not in rc.STRUCTURES
            or raw.get("controller_structure") not in CONTROLLER_STRUCTURES
            or raw.get("valve_kind") not in SUPPORTED_KINDS):
        return None
    setpoint = raw.get("setpoint", "unsupported")
    if type(setpoint) is not str:
        raise ValueError("malformed scope zone")
    return ZoneCapability(zone_id=zone_id, actions=tuple(actions), setpoint=setpoint, valve_kind=raw["valve_kind"],
                          thermal_structure=raw["thermal_structure"],
                          controller_structure=raw["controller_structure"])


def _setpoint(value: object, runs: int, steps: int) -> np.ndarray:
    """Type, dtype, exact shape [runs, steps] and finiteness only; a float64 copy. Temporal, run and zone
    alignment are the caller's responsibility (see zone_timeline)."""
    if type(value) is not np.ndarray:
        raise TypeError("measured_setpoint must be a numpy.ndarray")
    if value.dtype.kind != "f" or value.dtype.itemsize > 8:
        raise TypeError("measured_setpoint must be a floating array (at most 64-bit)")
    if value.shape != (runs, steps):
        raise ValueError("measured_setpoint must have shape [runs, steps]")
    if not np.isfinite(value).all():
        raise ValueError("measured_setpoint must be finite")
    return np.array(value, dtype=np.float64, copy=True)


def _error(path: str, message: str) -> dict[str, str]:
    return {"field": path, "message": message}


def _raise(code: str, detail: str, errors: list[dict[str, str]]) -> None:
    if errors:
        unique = sorted({(e["field"], e["message"]) for e in errors})
        raise ApiError(code, detail, errors=[{"field": f, "message": m} for f, m in unique])

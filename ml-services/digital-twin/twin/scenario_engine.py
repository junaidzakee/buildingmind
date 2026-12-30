"""In-memory scenario orchestrator (milestone 3, stage 2b.5; research doc 13.15 and 13.17).

run_scenario(raw_request, pairing_id) runs one what-if scenario end to end, in memory:

1. parse_request and assess_validity (stage 2b.2), and the engine's own action gate (ENABLED_ACTIONS;
   SET_SETPOINT was enabled by amendment 8, research doc 13.20, and stays limited to the zones whose
   stored scope lists it), all before any database access;
2. execution_guard.run_guarded (stage 2a): the pairing must be ACTIVE, approved in the production manifest,
   verified (artefact hashes) and compatible; the callback runs while its rows are locked FOR SHARE;
3. inside the callback: the pairing's stored scope is read and cross-checked against the verified views
   (building, protocol, and every scope zone's valve kind, thermal structure and controller structure);
   check_capability (2b.2); the zones to simulate (the action zones, plus every power zone when the control
   model has a power model); load_inputs (2b.3) on a separate read-only connection;
4. per zone, the baseline (constant timeline) and the what-if (zone_timeline) through simulate_timeline
   (2b.1), with the verified thermal parameters and controller;
5. energy and peak (2b.4) from the simulated valves of every power zone, and the delta.

Nothing is persisted, hashed or logged here: twin.scenario_service adds the comfort check, the training-range
check, storage and the HTTP answer around this engine. Only the models listed in
manifest.APPROVED_SCENARIO_MODELS can run; every other pairing is refused by the guard.

Outcome boundary (research doc 13.15 part 4). Results are simulated digital-twin outputs on historical
replay inputs (the training split only, option A): never measurements, never forecasts, and never
evidence of an intervention effect or a saving. seg.Y is not used. D9 (the 6-h HVAC_OFF rule) is not
applied; its absence is stated in the notes.

Errors: request errors are 400/422 from 2b.2; guard refusals MODEL_NOT_READY or DEPENDENCY_UNAVAILABLE;
policy and history refusals from 2b.3 (fixed payloads). A stored scope that does not match the verified
models is refused with the guard's generic MODEL_NOT_READY detail. Engine refusals carry fixed messages.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from bm_common import db
from bm_common.problems import ApiError
from twin import execution_guard
from twin import scenario_actions as sa
from twin import scenario_inputs as si
from twin import scenario_kpis as kp
from twin.execution_guard import CompatiblePairing
from twin.scenario_request import ScenarioRequest, parse_request
from twin.scenario_timeline import Timeline, simulate_timeline

ENGINE_VERSION = "m3-3"
ENABLED_ACTIONS = ("NO_ACTION", "HVAC_REDUCE", "HVAC_OFF", "SET_SETPOINT")
CAPABILITY_DETAIL = "Scenario request needs a capability the twin does not have"
NOT_APPLIED = "not applied: the 6-h HVAC_OFF rule (D9)"
ENGINE_NOTE = "digital-twin simulation on historical replay inputs: not a forecast and not a measurement"


@dataclass(frozen=True, slots=True)
class ZoneResult:
    zone_id: str
    has_actions: bool
    min_temp_degc: float              # simulated what-if air temperature over the horizon
    max_temp_degc: float
    max_abs_pmv: None                 # comfort is added by scenario_service, outside the guard's transaction
    baseline_T: np.ndarray | None     # trajectories [H], read-only, only when the request asks for them
    baseline_u: np.ndarray | None
    result_T: np.ndarray | None
    result_u: np.ndarray | None


@dataclass(frozen=True, slots=True)
class ScenarioOutcome:
    engine_version: str
    pairing_id: str
    building_id: str
    protocol: str
    thermal_model_id: str
    thermal_version: str
    control_model_id: str
    control_version: str
    request: ScenarioRequest
    baseline: kp.Kpis
    result: kp.Kpis
    delta: kp.KpiDelta
    zones: tuple[ZoneResult, ...]
    in_distribution: bool
    validity_notes: tuple[str, ...]
    notes: tuple[str, ...]
    inputs: si.Provenance


def _capability_refused(field: str, message: str) -> ApiError:
    return ApiError("CAPABILITY_MISSING", CAPABILITY_DETAIL, [{"field": field, "message": message}])


def _model_not_ready() -> ApiError:
    return ApiError("MODEL_NOT_READY", execution_guard.GUARD_DETAIL)


def enabled_actions(request: ScenarioRequest) -> None:
    """The engine's action gate: an effectful action type outside ENABLED_ACTIONS is refused (422).
    SCHEDULE_SHIFT is left to check_capability, which gives the scope's own reason."""
    if type(request) is not ScenarioRequest:
        raise TypeError("request must come from scenario_request.parse_request")
    for a in request.actions:
        if a.effectful and a.action_type not in ENABLED_ACTIONS:
            raise _capability_refused("actions", f"{a.action_type} is not enabled for scenario execution")


def check_scope(scope: object, compatible: CompatiblePairing) -> Mapping[str, Any]:
    """The stored scope, if it agrees with the verified views; else the guard's generic refusal."""
    if type(compatible) is not CompatiblePairing:
        raise TypeError("compatible must come from the execution guard")
    snap, thermal, control = compatible.snapshot, compatible.thermal, compatible.control
    ok = (isinstance(scope, Mapping) and scope.get("building_id") == snap.building_id
          and scope.get("protocol") == snap.protocol and isinstance(scope.get("zones"), Mapping))
    if ok:
        for zone, raw in scope["zones"].items():
            cz, tz = control.zones.get(zone), thermal.zones.get(zone)
            if (not isinstance(raw, Mapping) or cz is None or tz is None or raw.get("valve_kind") != cz.kind
                    or raw.get("thermal_structure") != cz.thermal_structure
                    or raw.get("thermal_structure") != tz.structure
                    or raw.get("controller_structure") != cz.structure):
                ok = False
                break
    if not ok:
        raise _model_not_ready()
    return scope


def simulation_zones(capability: sa.Capability, compatible: CompatiblePairing, scope: Mapping[str, Any]) -> tuple[str, ...]:
    """The action zones, plus every power zone when the control model has a power model; each must be a
    scope zone with a verified controller (building energy needs every power zone)."""
    zones = set(capability.zones)
    power = compatible.control.power
    if power is not None:
        missing = [z for z in power.zones if z not in scope["zones"] or z not in compatible.control.zones]
        if missing:
            raise _capability_refused("energy", "building energy needs a supported zone controller for every "
                                                "power zone")
        zones |= set(power.zones)
    return tuple(sorted(zones))


def power_spec(compatible: CompatiblePairing) -> kp.PowerSpec | None:
    power = compatible.control.power
    if power is None:
        return None
    fit = power.fits[power.structure]
    return kp.PowerSpec(structure=power.structure, zones=tuple(power.zones), C=tuple(fit.C_kwh_per_k),
                        p0=fit.p0_kw)


def _readonly(a: np.ndarray) -> np.ndarray:
    out = np.array(a, copy=True)
    out.flags.writeable = False
    return out


def simulate(request: ScenarioRequest, validity: sa.Validity, compatible: CompatiblePairing,
             scope: Mapping[str, Any], capability: sa.Capability, inputs: si.ScenarioInputs) -> ScenarioOutcome:
    """Steps 4 and 5 (pure): baseline and what-if per zone, KPIs and the outcome."""
    for value, cls, name in ((request, ScenarioRequest, "request"), (validity, sa.Validity, "validity"),
                             (compatible, CompatiblePairing, "compatible"), (capability, sa.Capability, "capability"),
                             (inputs, si.ScenarioInputs, "inputs")):
        if type(value) is not cls:
            raise TypeError(f"{name} has the wrong type")
    # The inputs must be exactly the ones the request needs (audit F1): same building, start and horizon,
    # and exactly the zones to simulate. A loader that returns another start, a missing zone or an extra
    # zone is a broken invariant: the whole request is refused before any simulation or KPI, never a
    # partial or UNAVAILABLE result.
    if (inputs.building_id != request.building_id or inputs.steps != request.steps
            or inputs.start != pd.Timestamp(request.start)
            or set(inputs.zones) != set(simulation_zones(capability, compatible, scope))):
        raise AssertionError("inputs do not belong to the request")
    thermal, control = compatible.thermal, compatible.control
    H = request.steps
    base_u: dict[str, np.ndarray] = {}
    zone_results = []
    heat_base: dict[str, np.ndarray] = {}
    heat_result: dict[str, np.ndarray] = {}
    for zone, zi in inputs.zones.items():
        tz, cz = thermal.zones[zone], control.zones[zone]
        if zi.kind != cz.kind:
            raise AssertionError("inputs were built for another valve kind")
        r = zi.runs

        def run(timeline: Timeline):
            return simulate_timeline(tz.structure, tz.params, cz.kind, cz.controller, r, timeline,
                                     controller_structure=cz.structure)

        base = run(Timeline.constant(1, H))
        actions = request.zone_actions(zone)
        effectful = any(a.effectful for a in actions)
        what_if = run(sa.zone_timeline(request, zone, 1, r.sp)) if effectful else base
        base_u[zone] = base.u
        heat_base[zone] = kp.valve_heat(base.u, tz.params, r.seg.Trm)
        heat_result[zone] = kp.valve_heat(what_if.u, tz.params, r.seg.Trm)
        traj = request.include_trajectories
        zone_results.append(ZoneResult(
            zone_id=zone, has_actions=bool(actions), min_temp_degc=float(what_if.T.min()),
            max_temp_degc=float(what_if.T.max()), max_abs_pmv=None,
            baseline_T=_readonly(base.T[0]) if traj else None, baseline_u=_readonly(base.u[0]) if traj else None,
            result_T=_readonly(what_if.T[0]) if traj else None, result_u=_readonly(what_if.u[0]) if traj else None))
    spec = power_spec(compatible)
    baseline = kp.kpis(spec, heat_base)
    result = kp.kpis(spec, heat_result)
    snap = compatible.snapshot
    notes = tuple(dict.fromkeys((*capability.notes, *inputs.provenance.notes, ENGINE_NOTE, *baseline.notes,
                                 NOT_APPLIED)))
    return ScenarioOutcome(
        engine_version=ENGINE_VERSION, pairing_id=snap.pairing_id, building_id=snap.building_id,
        protocol=snap.protocol, thermal_model_id=thermal.model.model_id, thermal_version=thermal.model.version,
        control_model_id=control.model.model_id, control_version=control.model.version, request=request,
        baseline=baseline, result=result, delta=kp.delta(baseline, result), zones=tuple(zone_results),
        in_distribution=validity.in_distribution, validity_notes=validity.notes, notes=notes,
        inputs=inputs.provenance)


def read_scope(pairing_id: str) -> object:
    """The pairing's stored scope (read-only; the guard holds the row FOR SHARE while this runs)."""
    with db.connect() as conn:
        row = conn.execute("SELECT scope FROM twin.model_pairing WHERE id = %s::uuid", (pairing_id,)).fetchone()
    return None if row is None else row["scope"]


def load(request: ScenarioRequest, zone_kinds: Mapping[str, str]) -> si.ScenarioInputs:
    with db.connect() as conn:
        return si.load_inputs(conn, request, zone_kinds)


def execute(request: ScenarioRequest, validity: sa.Validity, compatible: CompatiblePairing, *,
            scope_reader: Callable[[str], object] = read_scope,
            loader: Callable[[ScenarioRequest, Mapping[str, str]], si.ScenarioInputs] = load) -> ScenarioOutcome:
    """Step 3 and the simulation, for a pairing the guard has accepted."""
    if type(compatible) is not CompatiblePairing:
        raise TypeError("compatible must come from the execution guard")
    scope = check_scope(scope_reader(compatible.snapshot.pairing_id), compatible)
    capability = sa.check_capability(request, scope)
    zones = simulation_zones(capability, compatible, scope)
    if not zones:
        raise _capability_refused("actions", "the scenario names no zone and the building has no power model")
    kinds = MappingProxyType({z: compatible.control.zones[z].kind for z in zones})
    inputs = loader(request, kinds)
    return simulate(request, validity, compatible, scope, capability, inputs)


def run_scenario(raw_request: object, pairing_id: str) -> ScenarioOutcome:
    """One what-if scenario, in memory, through the execution guard (module docstring)."""
    if type(pairing_id) is not str:
        raise TypeError("pairing_id must be a str")
    request = parse_request(raw_request)
    validity = sa.assess_validity(request)
    enabled_actions(request)
    return execution_guard.run_guarded(pairing_id, lambda compatible: execute(request, validity, compatible))

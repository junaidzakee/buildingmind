"""What-if scenarios as a service (contract runScenario, runScenarioBatch, getScenario; research doc 13.20).

Around the in-memory engine (twin.scenario_engine) this module adds, per scenario:
1. the building's ACTIVE pairing (409 MODEL_NOT_READY without one), run through the execution guard;
2. the training-range check: is the start, the weather, a setpoint or the length of an HVAC_OFF outside what the
   zone's model saw in training (the pairing's stored scenario_envelope, 1st to 99th percentile)? Such a result
   is flagged (in_distribution false, with the reason), or refused if the request asks for that;
3. comfort of the baseline and of the what-if, from S2 (twin.comfort), over the zones simulated;
4. storage: twin.scenario, scenario_action, scenario_result, and the trajectories as Parquet files when asked for.
   inputs_sha256 covers the engine version, the models, the request and every input array, so an equal hash
   means the same calculation.

Comfort and storage run after the guard has released its locks. Occupancy is used only where a zone measures it;
otherwise S2 treats the zone as occupied, which can only overstate discomfort. The synthetic occupancy schedule is
never used. Results are simulations: there is no intervention ground truth.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from bm_common import db
from bm_common.problems import ApiError
from bm_common.settings import get_settings
from twin import CONTRACT_VERSION, SERVICE, carry, comfort, control, daily_energy, execution_guard, rc
from twin import control_training as ct
from twin import scenario_actions as sa
from twin import scenario_engine as se
from twin import scenario_inputs as si
from twin.data import LOOKBACK, building_info, load
from twin.execution_guard import CompatiblePairing
from twin.scenario_request import INVALID, STEP_MIN, ScenarioRequest, parse_request

MAX_SYNC_CANDIDATES = 200          # contract runScenarioBatch
MAX_CANDIDATES = 2000
MAX_TRAJECTORY_CANDIDATES = 20
STEP_H = STEP_MIN / 60
TOLERANCE_H = 1e-9
BATCH_FIELDS = {"building_id", "start", "horizon_min", "candidates", "backend", "weather_override",
                "include_trajectories", "reject_out_of_distribution", "store"}
DEFERRED_NOTE = ("the action leaves the building warmer or cooler than the baseline at the end of the horizon "
                 "(final_temp_delta_degc): energy to make up for that comes later and is not in this result")
CARRIED_NOTE = ("temperatures include part of the error the twin made over the 24 h before the start, equally with and "
                "without the actions")
OCCUPANCY_ASSUMPTION = {"field": "occupancy", "value": None, "unit": None,
                        "reason": "occupancy not measured at every step and zone; treated as occupied"}


@dataclass(frozen=True)
class Run:
    """One simulated scenario: the engine's outcome, what it was computed from, and its range flags."""
    raw: dict[str, Any]                                  # the caller's request, one candidate's actions
    candidate_id: str | None
    outcome: se.ScenarioOutcome
    inputs: si.ScenarioInputs
    flags: tuple[str, ...]
    daily_weights: tuple[float, ...] | None = None       # the control model's daily energy weights, 24-h runs only
    day_before: tuple[float, float, float] | None = None  # metered kWh of the 24 h before, changes in weather since
    carry: Mapping[str, tuple[float, float]] | None = None  # per zone (k, tau), where the control model has them
    carried: Mapping[str, float] | None = None           # per zone, the error (K) carried into the temperatures


def _iso(ts: Any) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").isoformat().replace("+00:00", "Z")


def _round(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else round(float(x), digits) + 0.0


# ---------------------------------------------------------------- pairing and simulation

def active_pairing(conn: psycopg.Connection, building_id: str) -> dict[str, Any]:
    if conn.execute("SELECT 1 FROM core.building WHERE id = %s", (building_id,)).fetchone() is None:
        raise ApiError("NOT_FOUND", f"Building '{building_id}' not found")
    row = conn.execute("""SELECT p.id::text AS id, p.scenario_envelope, m.dataset_id FROM twin.model_pairing p
                            JOIN ml.model m ON m.id = p.thermal_model_id
                           WHERE p.building_id = %s AND p.status = 'ACTIVE'""", (building_id,)).fetchone()
    if row is None:
        raise ApiError("MODEL_NOT_READY", f"Building '{building_id}' has no active digital twin")
    return row


def range_flags(request: ScenarioRequest, compatible: CompatiblePairing, inputs: si.ScenarioInputs,
                envelope: Mapping[str, Any]) -> tuple[str, ...]:
    """What lies outside the training range (1st to 99th percentile of the zone's heating or cooling steps) for
    the zones with actions. A zone or variable without a stored range cannot be checked and is flagged as such."""
    flags: list[str] = []
    ranges = envelope.get("zones") or {}
    for zone in sorted({a.zone_id for a in request.actions if a.effectful}):
        seg = inputs.zones[zone].runs.seg
        tz = compatible.thermal.zones[zone]
        name = "heating" if control.mode(tz.kind, tz.params, seg.Trm[0, :1])[0] > 0 else "cooling"
        env = (ranges.get(zone) or {}).get(name) or {}

        def check(key: str, label: str, value: float) -> None:
            known = env.get(key)
            if not known:
                flags.append(f"zone {zone}: no training range for the {label} in {name} mode")
            elif not known[0] <= value <= known[1]:
                flags.append(f"zone {zone}: {label} {value:.1f} is outside the training range "
                             f"{known[0]:.1f} to {known[1]:.1f} in {name} mode")

        check("air_temperature_degc", "start temperature", float(seg.T0[0]))
        check("outdoor_temperature_degc", "mean outdoor temperature", float(seg.To.mean()))
        for a in request.zone_actions(zone):
            if a.action_type == "SET_SETPOINT":
                check("setpoint_degc", "setpoint", a.value)
            if a.action_type == "HVAC_OFF" or (a.action_type == "HVAC_REDUCE" and a.value == 0.0):
                longest = (ranges.get(zone) or {}).get("valve_closed_longest_h")
                if longest is None or a.duration_min / 60 > longest:
                    flags.append(f"zone {zone}: the HVAC was never off this long in training")
    return tuple(dict.fromkeys(flags))


def simulate(raws: list[dict[str, Any]], candidate_ids: list[str | None], shared_zones: bool) -> tuple[list[Run], dict[str, Any]]:
    """Every request (same building, start and horizon) through one guarded call. shared_zones: each candidate
    also simulates the zones any other candidate names, so all baselines are equal."""
    def named(i: int, call):
        try:
            return call()
        except ApiError as exc:
            if candidate_ids[i] is None:
                raise
            where = f"candidates[{i}]"
            raise ApiError(exc.code, exc.detail, [{"field": f"{where}.{e['field']}" if e["field"] else where,
                                                   "message": e["message"]} for e in exc.errors]
                           or [{"field": where, "message": exc.detail}], **exc.extra) from None

    parsed = []
    for i, raw in enumerate(raws):
        request = named(i, lambda: parse_request(raw))
        parsed.append((request, named(i, lambda: sa.assess_validity(request))))
        named(i, lambda: se.enabled_actions(request))
    zones = sorted({a.zone_id for request, _ in parsed for a in request.actions}) if shared_zones else []
    requests = []
    for raw, (request, validity) in zip(raws, parsed):
        extra = [{"zone_id": z, "action_type": "NO_ACTION", "duration_min": 0}
                 for z in zones if not request.zone_actions(z)]
        requests.append((parse_request({**raw, "include_trajectories": True, "actions": [*raw["actions"], *extra]}), validity))
    with db.connect() as conn:
        pairing = active_pairing(conn, parsed[0][0].building_id)
    loaded: dict[tuple, si.ScenarioInputs] = {}

    def loader(request: ScenarioRequest, kinds: Mapping[str, str]) -> si.ScenarioInputs:
        key = tuple(sorted(kinds.items()))
        if key not in loaded:
            loaded[key] = se.load(request, kinds)
        return loaded[key]

    thermal: dict[str, Any] = {}

    def run_all(compatible: CompatiblePairing) -> list[Run]:
        runs = []
        for i, (request, validity) in enumerate(requests):
            outcome = named(i, lambda: se.execute(request, validity, compatible, loader=loader))
            inputs = loaded[tuple(sorted((z.zone_id, compatible.control.zones[z.zone_id].kind) for z in outcome.zones))]
            flags = range_flags(request, compatible, inputs, pairing["scenario_envelope"] or {})
            if flags and request.reject_out_of_distribution:
                named(i, lambda: _refuse_out_of_range(flags))
            power = compatible.control.power
            daily = power.daily_weights if power is not None and request.steps == daily_energy.STEPS else None
            carries = {z.zone_id: c for z in outcome.zones if (c := compatible.control.zones[z.zone_id].carry) is not None}
            thermal.update({z: compatible.thermal.zones[z] for z in carries})
            runs.append(Run(raws[i], candidate_ids[i], outcome, inputs, flags, daily, carry=carries or None))
        return runs

    runs = execution_guard.run_guarded(pairing["id"], run_all)
    return (with_carried_error(runs, thermal) if thermal else runs), pairing


def _refuse_out_of_range(flags: tuple[str, ...]) -> None:
    raise ApiError("OUT_OF_DISTRIBUTION", "Scenario is out of distribution",
                   [{"field": "actions", "message": f} for f in flags])


# ---------------------------------------------------------------- comfort

def measured_people(conn: psycopg.Connection, building_id: str, start: pd.Timestamp, steps: int) -> dict[str, np.ndarray]:
    """People per zone and step where measured (quality 0): the count, or 1/0 from presence; NaN where unknown."""
    grid = pd.date_range(start, periods=steps, freq=f"{STEP_MIN}min")
    rows = conn.execute("""SELECT p.zone_id, p.point_type, o.ts, max(o.value) AS value
                             FROM core.point p JOIN ts.observation o ON o.point_id = p.id
                            WHERE p.building_id = %s AND p.zone_id IS NOT NULL AND o.quality = 0 AND o.value IS NOT NULL
                              AND p.point_type IN ('occupancy_count', 'occupancy_presence') AND o.ts >= %s AND o.ts < %s
                            GROUP BY 1, 2, 3""", (building_id, start.to_pydatetime(),
                                                  (grid[-1] + pd.Timedelta(minutes=STEP_MIN)).to_pydatetime())).fetchall()
    series: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        series[r["zone_id"]][r["point_type"]][pd.Timestamp(r["ts"]).tz_convert("UTC")] = float(r["value"])
    out = {}
    for zone, kinds in series.items():
        count = pd.Series(kinds.get("occupancy_count", {}), dtype=float).reindex(grid)
        presence = pd.Series(kinds.get("occupancy_presence", {}), dtype=float).reindex(grid)
        out[zone] = count.fillna((presence > 0).astype(float).where(presence.notna())).to_numpy(float)
    return out


@dataclass(frozen=True)
class ZoneComfort:
    pmv: np.ndarray                    # per step
    violation_h: float
    max_abs_pmv: float | None          # over the steps not known to be empty
    unknown: bool                      # some step had no measured occupancy


def assess_comfort(runs: list[Run], people: Mapping[str, np.ndarray], dataset_id: str | None
                   ) -> tuple[list[dict[tuple[str, str], ZoneComfort]], list[dict[str, Any]]]:
    """Per run: (zone, 'baseline' | 'result') -> ZoneComfort; and the assumptions S2 made."""
    items: list[comfort.Item] = []
    where: list[tuple[int, str, str, int]] = []
    for i, run in enumerate(runs):
        for z in run.outcome.zones:
            outdoor = run.inputs.zones[z.zone_id].runs.seg.To[0]
            present = people.get(z.zone_id, np.full(len(outdoor), np.nan))
            for case, T in (("baseline", z.baseline_T), ("result", z.result_T)):
                where.append((i, z.zone_id, case, len(items)))
                items += [(round(float(t), 4), round(float(o), 4), None if np.isnan(n) else float(n))
                          for t, o, n in zip(T, outdoor, present)]
    results = comfort.evaluate(items, dataset_id)
    out: list[dict[tuple[str, str], ZoneComfort]] = [{} for _ in runs]
    for i, zone, case, first in where:
        part = results[first:first + len(runs[i].outcome.zones[0].baseline_T)]
        pmv = np.array([r["pmv"] for r in part], dtype=float)
        there = np.array([r["occupancy_basis"] != "UNOCCUPIED" for r in part])
        out[i][zone, case] = ZoneComfort(
            pmv=pmv, violation_h=STEP_H * sum(bool(r["occupied_violation"]) for r in part),
            max_abs_pmv=float(np.abs(pmv[there]).max()) if there.any() else None,
            unknown=any(r["occupancy_basis"] == "UNKNOWN_ASSUMED_OCCUPIED" for r in part))
    return out, _assumptions(results)


def _assumptions(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per field S2 assumed something for; the value is null where it differs between steps."""
    found: dict[str, dict[str, Any]] = {}
    for r in results:
        for a in r["assumptions"]:
            if a["field"] == "comfort_class":              # a second opinion of S2's learned model, not an input
                continue
            known = found.setdefault(a["field"], dict(a))
            if known.get("value") != a.get("value"):
                known["value"] = None
    return list(found.values())


def with_carried_error(runs: list[Run], thermal: Mapping[str, Any]) -> list[Run]:
    """The runs with each zone's recent model error carried into its temperatures (twin.carry), equally with and
    without the actions. Reads up to the start and the start temperature itself, nothing later."""
    building, start = runs[0].inputs.building_id, runs[0].inputs.start
    step = pd.Timedelta(minutes=STEP_MIN)
    with db.connect() as conn:
        loaded = load(conn, building_info(conn, building), start - carry.DAY * step - LOOKBACK, start + step)
    errors = {z: float(carry.errors_at(rc.zone_frame(loaded.weather, loaded.zones[z]),
                                       {"kind": t.kind, "structure": t.structure, "params": t.params})[-1])
              for z, t in thermal.items()}
    errors = {z: e for z, e in errors.items() if np.isfinite(e)}

    def shifted(run: Run) -> Run:
        zones = []
        for z in run.outcome.zones:
            if z.zone_id in errors and run.carry and z.zone_id in run.carry:
                add = carry.correction(np.array([errors[z.zone_id]]), *run.carry[z.zone_id], len(z.result_T))[0]
                T = z.result_T + add
                z = replace(z, baseline_T=z.baseline_T + add, result_T=T, min_temp_degc=float(T.min()), max_temp_degc=float(T.max()))
            zones.append(z)
        return replace(run, outcome=replace(run.outcome, zones=tuple(zones)), carried=errors)
    return [shifted(r) for r in runs]


def day_before(conn: psycopg.Connection, building_id: str, start: pd.Timestamp) -> tuple[float, float, float] | None:
    """The metered HVAC energy of the 24 h before the start and the change in weather since (twin.daily_energy);
    None when a meter or weather value is missing."""
    day = pd.Timedelta(days=1)
    info = building_info(conn, building_id)
    loaded = load(conn, info, start - day, start + day)
    if ct.with_net_meter(conn, info, loaded) is None:
        return None
    w = loaded.weather
    before = w["hvac_power"].to_numpy(float)[:daily_energy.STEPS]
    change = daily_energy.weather_change(w["To"].to_numpy(float), w["I"].to_numpy(float) / 1000.0,
                                         np.array([daily_energy.STEPS]))[0]
    values = (float(control.thermal_energy_kwh(before[None, :])[0]), float(change[0]), float(change[1]))
    return values if np.isfinite(values).all() else None


# ---------------------------------------------------------------- answer

def _expected_day(run: Run) -> float | None:
    """Expected energy of the day without actions (contract expected_daily_energy_kwh)."""
    if run.daily_weights is None or run.day_before is None:
        return None
    yesterday, *change = run.day_before
    return float(daily_energy.estimate(run.daily_weights, np.array([run.outcome.baseline.energy_kwh]),
                                       np.array([yesterday]), np.array([change]))[0])


def _kpis(k: Any, violation_h: float) -> dict[str, Any]:
    return {"energy_kwh": _round(k.energy_kwh), "peak_kw": _round(k.peak_kw), "energy_basis": k.energy_basis,
            "comfort_violation_zone_h": _round(violation_h), "cost": None, "co2_kg": None}


def _verdict(run: Run, zones: Mapping[tuple[str, str], ZoneComfort]) -> dict[str, Any]:
    names = [z.zone_id for z in run.outcome.zones]
    added = sum(max(zones[z, "result"].violation_h - zones[z, "baseline"].violation_h, 0.0) for z in names)
    total = sum(zones[z, "result"].violation_h for z in names)
    return {"assessment": "ACCEPTABLE" if total <= TOLERANCE_H else "WORSE" if added > TOLERANCE_H else "NOT_WORSE",
            "added_violation_zone_h": _round(added), "occupancy_known": not any(zones[z, "result"].unknown for z in names)}


def answer(run: Run, zones: Mapping[tuple[str, str], ZoneComfort], assumptions: list[dict[str, Any]],
           dataset_id: str | None, scenario_id: str, created_at: datetime) -> dict[str, Any]:
    """The contract's ScenarioResult, without trajectories."""
    o = run.outcome
    comfort_of = _verdict(run, zones)
    out_zones, deferred = [], False
    for z in o.zones:
        base, result = zones[z.zone_id, "baseline"], zones[z.zone_id, "result"]
        final = float(z.result_T[-1] - z.baseline_T[-1])
        deferred = deferred or abs(final) >= 0.05
        out_zones.append({
            "zone_id": z.zone_id, "max_abs_pmv": _round(result.max_abs_pmv), "min_temp_degc": _round(z.min_temp_degc),
            "max_temp_degc": _round(z.max_temp_degc), "trajectory_uri": None,
            "baseline_max_abs_pmv": _round(base.max_abs_pmv), "baseline_min_temp_degc": _round(z.baseline_T.min()),
            "baseline_max_temp_degc": _round(z.baseline_T.max()), "final_temp_delta_degc": _round(final),
            "comfort_violation_h": _round(result.violation_h), "baseline_comfort_violation_h": _round(base.violation_h)})
    notes = [*o.validity_notes, *(f"out of distribution: {f}" for f in run.flags), *o.notes,
             *([CARRIED_NOTE] if run.carried else []),
             *([DEFERRED_NOTE] if deferred and o.baseline.energy_kwh is not None else [])]
    unknowns = [] if comfort_of["occupancy_known"] else [OCCUPANCY_ASSUMPTION]
    return {"scenario_id": scenario_id, "candidate_id": run.candidate_id,
            "building_id": o.building_id, "start": _iso(o.request.start), "horizon_min": o.request.horizon_min,
            "actions": run.raw["actions"], "created_at": _iso(created_at),
            "baseline": _kpis(o.baseline, sum(zones[z.zone_id, "baseline"].violation_h for z in o.zones)),
            "result": _kpis(o.result, sum(zones[z.zone_id, "result"].violation_h for z in o.zones)),
            "delta": {"energy_kwh": _round(o.delta.energy_kwh), "energy_pct": _round(o.delta.energy_pct, 2),
                      "peak_kw": _round(o.delta.peak_kw)},
            "expected_daily_energy_kwh": _round(_expected_day(run)),
            "comfort": comfort_of, "zones": out_zones, "in_distribution": o.in_distribution and not run.flags,
            "validity_notes": list(dict.fromkeys(notes)), "assumptions": [*unknowns, *assumptions],
            "provenance": provenance(o, dataset_id, created_at)}


def provenance(o: se.ScenarioOutcome, dataset_id: str | None, at: datetime) -> dict[str, Any]:
    return {"module": SERVICE, "model_id": o.thermal_model_id, "model_version": f"{o.thermal_version}+{o.control_version}",
            "dataset_id": dataset_id, "generated_at": _iso(at), "contract_version": CONTRACT_VERSION}


# ---------------------------------------------------------------- storage

def inputs_sha256(run: Run) -> str:
    o = run.outcome
    h = hashlib.sha256()
    h.update(json.dumps([o.engine_version, o.pairing_id, o.thermal_model_id, o.control_model_id, o.building_id,
                         _iso(o.request.start), o.request.horizon_min,
                         [[a.zone_id, a.action_type, a.value, a.start_offset_min, a.duration_min] for a in o.request.actions]],
                        sort_keys=True).encode())
    if run.carried:
        h.update(json.dumps(dict(sorted(run.carried.items()))).encode())
    if run.day_before is not None:
        h.update(json.dumps(run.day_before).encode())
    for zone, zi in run.inputs.zones.items():
        h.update(f"|{zone}|{zi.kind}".encode())
        s = zi.runs.seg
        for a in (s.T0, s.Tw, s.uw, s.Trmw, s.To, s.I, s.u, s.Trm, zi.runs.sp, zi.runs.spw, zi.runs.Tr):
            h.update(np.asarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def _folder(scenario_id: str) -> Path:
    return get_settings().artefact_root / "twin" / "scenarios" / scenario_id


def _trajectories(run: Run, zones: Mapping[tuple[str, str], ZoneComfort], scenario_id: str) -> dict[str, str]:
    """One Parquet file per zone; zone id -> artefacts:// address."""
    folder = _folder(scenario_id)
    folder.mkdir(parents=True)
    ends = pd.date_range(run.inputs.start, periods=run.inputs.steps + 1, freq=f"{STEP_MIN}min")[1:]
    out = {}
    for z in run.outcome.zones:
        pd.DataFrame({"timestamps": ends, "baseline_temperature_degc": z.baseline_T, "result_temperature_degc": z.result_T,
                      "baseline_valve_position": z.baseline_u, "result_valve_position": z.result_u,
                      "baseline_pmv": zones[z.zone_id, "baseline"].pmv, "result_pmv": zones[z.zone_id, "result"].pmv}
                     ).to_parquet(folder / f"{z.zone_id}.parquet", index=False)
        out[z.zone_id] = f"artefacts://twin/scenarios/{scenario_id}/{z.zone_id}.parquet"
    return out


def with_trajectories(result: dict[str, Any]) -> dict[str, Any]:
    """The stored answer with its trajectories read back from the files (left out if a file is gone)."""
    zones = []
    for z in result["zones"]:
        path = _folder(result["scenario_id"]) / f"{z['zone_id']}.parquet"
        if z.get("trajectory_uri") and path.is_file():
            frame = pd.read_parquet(path)
            z = {**z, "trajectory": {c: [_iso(t) for t in frame[c]] if c == "timestamps" else
                                     [round(float(v), 4) for v in frame[c]] for c in frame.columns}}
        zones.append(z)
    return {**result, "zones": zones}


def _store(conn: psycopg.Connection, run: Run, result: dict[str, Any], requested_by: str | None) -> None:
    o, sid = run.outcome, result["scenario_id"]
    conn.execute("""INSERT INTO twin.scenario (id, twin_model_id, candidate_id, start_ts, horizon_min, requested_by, created_at,
                                              pairing_id, request, inputs_sha256, engine_version)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                 (sid, o.thermal_model_id, run.candidate_id, o.request.start, o.request.horizon_min, requested_by,
                  result["created_at"], o.pairing_id, Jsonb(run.raw), inputs_sha256(run), o.engine_version))
    with conn.cursor() as cur:
        cur.executemany("""INSERT INTO twin.scenario_action (scenario_id, zone_id, action_type, value, start_offset_min, duration_min)
                           VALUES (%s, %s, %s, %s, %s, %s)""",
                        [(sid, a["zone_id"], a["action_type"], a.get("value"), a.get("start_offset_min", 0), a["duration_min"])
                         for a in run.raw["actions"]])
    k = result["result"]
    traced = any(z["trajectory_uri"] for z in result["zones"])
    conn.execute("""INSERT INTO twin.scenario_result (scenario_id, baseline, result, energy_kwh, peak_kw, comfort_violation_zone_h,
                                                     in_distribution, trajectory_uri, energy_basis, response)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                 (sid, Jsonb(result["baseline"]), Jsonb(k), k["energy_kwh"], k["peak_kw"], k["comfort_violation_zone_h"],
                  result["in_distribution"], f"artefacts://twin/scenarios/{sid}" if traced else None, k["energy_basis"],
                  Jsonb(result)))


# ---------------------------------------------------------------- operations

def _run(raws: list[dict[str, Any]], candidate_ids: list[str | None], shared_zones: bool,
         requested_by: str | None, store: bool = True) -> list[dict[str, Any]]:
    runs, pairing = simulate(raws, candidate_ids, shared_zones)
    first = runs[0].inputs
    with db.connect() as conn:
        people = measured_people(conn, first.building_id, first.start, first.steps)
        if runs[0].daily_weights is not None:
            before = day_before(conn, first.building_id, first.start)
            runs = [replace(r, day_before=before) for r in runs]
    comforts, assumptions = assess_comfort(runs, people, pairing["dataset_id"])
    now = datetime.now(timezone.utc)
    if not store:
        return [{**answer(run, zones, assumptions, pairing["dataset_id"], "", now), "scenario_id": None}
                for run, zones in zip(runs, comforts)]
    results, folders = [], []
    try:
        with db.connect() as conn:
            for run, zones in zip(runs, comforts):
                sid = str(uuid.uuid4())
                result = answer(run, zones, assumptions, pairing["dataset_id"], sid, now)
                if run.raw.get("include_trajectories"):
                    folders.append(_folder(sid))
                    uris = _trajectories(run, zones, sid)
                    result["zones"] = [{**z, "trajectory_uri": uris[z["zone_id"]]} for z in result["zones"]]
                _store(conn, run, result, requested_by)
                results.append(result)
            conn.commit()
    except BaseException:
        for folder in folders:                             # files of scenarios that were not stored
            shutil.rmtree(folder, ignore_errors=True)
        raise
    return [with_trajectories(r) for r in results]


def run_scenario(body: Any, requested_by: str | None = None) -> dict[str, Any]:
    parse_request(body)                                     # a malformed body is refused before anything else
    return _run([dict(body)], [None], False, requested_by)[0]


def parse_batch(body: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """One raw ScenarioRequest per candidate, and the candidate ids. Checks the batch, not yet each candidate."""
    errors: list[dict[str, str]] = []
    if not isinstance(body, Mapping):
        raise ApiError("VALIDATION_FAILED", INVALID, [{"field": "", "message": "the request must be a JSON object"}])
    errors += [{"field": k if isinstance(k, str) and k.isidentifier() and len(k) <= 64 else "(unnamed)",
                "message": "unknown field"} for k in body if k not in BATCH_FIELDS]
    candidates = body.get("candidates")
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= MAX_CANDIDATES:
        errors.append({"field": "candidates", "message": f"a list of 1 to {MAX_CANDIDATES} candidates"})
        candidates = []
    ids: list[str] = []
    for i, c in enumerate(candidates):
        if not isinstance(c, Mapping) or set(c) != {"candidate_id", "actions"}:
            errors.append({"field": f"candidates[{i}]", "message": "an object with candidate_id and actions"})
        elif not isinstance(c["candidate_id"], str) or not 1 <= len(c["candidate_id"]) <= 200:
            errors.append({"field": f"candidates[{i}].candidate_id", "message": "a string of 1 to 200 characters"})
        elif c["candidate_id"] in ids:
            errors.append({"field": f"candidates[{i}].candidate_id", "message": "used by an earlier candidate"})
        else:
            ids.append(c["candidate_id"])
    if body.get("include_trajectories") is True and len(candidates) > MAX_TRAJECTORY_CANDIDATES:
        errors.append({"field": "include_trajectories", "message": f"at most {MAX_TRAJECTORY_CANDIDATES} candidates"})
    if not isinstance(body.get("store", True), bool):
        errors.append({"field": "store", "message": "true or false"})
    elif body.get("store") is False and body.get("include_trajectories") is True:
        errors.append({"field": "store", "message": "trajectories need a stored scenario"})
    if errors:
        raise ApiError("VALIDATION_FAILED", INVALID, errors[:50])
    base = {k: v for k, v in body.items() if k not in ("candidates", "store")}
    raws = [{**base, "actions": c["actions"]} for c in candidates]
    parse_request({**base, "actions": []})                  # the shared part, once, without a candidate's name
    return raws, ids


def run_batch(body: Any, requested_by: str | None = None) -> dict[str, Any]:
    raws, ids = parse_batch(body)
    results = _run(raws, ids, True, requested_by, body.get("store", True))
    return {"baseline": results[0]["baseline"], "results": results, "provenance": results[0]["provenance"]}


def get_scenario(scenario_id: str) -> dict[str, Any]:
    missing = ApiError("NOT_FOUND", f"Scenario '{scenario_id}' not found")
    try:
        key = str(uuid.UUID(scenario_id))
    except ValueError:
        raise missing from None
    with db.connect() as conn:
        row = conn.execute("SELECT response FROM twin.scenario_result WHERE scenario_id = %s", (key,)).fetchone()
    if row is None or row["response"] is None:
        raise missing
    return with_trajectories(row["response"])

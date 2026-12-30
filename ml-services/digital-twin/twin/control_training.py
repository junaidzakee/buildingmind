"""Training, selection and evaluation of zone controllers and the HVAC power model (S4 milestone 2).

The milestone-1 thermal model is frozen: it is read from the registry (SHA-256 checked) and never
refitted, replaced or re-scored. A control model records the thermal model id it was fitted against.

Protocol (as milestone 1, fixed before any real-data run):
- fitted on training rows only; selected on validation; the test split is scored once per model;
- controller structure per zone ('p' or 'pi'): mean validation RMSE of the closed-loop air
  temperature at 1 h, 6 h and 24 h; plausible structures first; 'p' unless 'pi' is at least 2 % better;
- power structure ('pooled' or 'per_zone'): validation RMSE of 15-min thermal power from measured
  valves; plausible (every capacity > 0) first; 'pooled' unless 'per_zone' is at least 2 % better;
- zones are controlled only where the frozen thermal model is physically plausible and has a valve,
  and the zone has a setpoint;
- closed-loop, open-loop (measured valve) and persistence runs share starts, start state, weather,
  setpoint and the internal-gain term; only the valve differs.

Milestone 2.1 protocol (config 'protocol': 'm2.1', the default; 'm2' reproduces milestone 2), fixed
before any milestone-2.1 fit, after the milestone-2 review (whose diagnostics used training and
validation rows only; the milestone-2 test results had been seen and are disclosed as such):
- controller: the instant structure ('p' or 'pi') is selected exactly as in milestone 2; then its
  valve-lag variant is fitted on train and selected if it is plausible, its validation valve-replay
  RMSE is at least 2 % lower (LAG_VALVE_GAIN) and its closed-loop criterion at most 2 % higher
  (LAG_T_TOLERANCE) than the instant structure's;
- power: structures ('split', 'pooled'); a structure is plausible if no capacity is pinned at zero and
  its power with every valve closed is within ZERO_VALVE_KW (0.1 kW) of zero; plausible first, 'split'
  unless 'pooled' is at least 2 % better.

Result types are kept apart in names and reports:
- measured: sensor and meter data (targets);
- fitted: model outputs compared with measured data (`*_cl_*`, `*_valve_*`, `*_power_*`, `*_energy_*`);
- extrapolated: what-if interventions (`*_whatif_*`) with no ground truth: only their direction is
  checked; their size is a model extrapolation, never an accuracy;
- synthetic: the test suite's simulated buildings (never stored as results).

Remediation R2 (config 'protocol': 'm2.2', 'mode_source': 'meter', 'base_control_model_id': a frozen
m2.1 control model; research doc 13.10, fixed before any R2 fit): each zone keeps the base model's
structure and is refitted on train with its mode from the building meter (control.meter_mode). Nothing is
selected on validation: adoption is decided beforehand by training-year cross-validation (twin.evaluation),
and validation is scored once as a confirmation (frozen base controller on the same runs, rule fixed in
advance); a candidate that fails it is saved RETIRED and must not be test-scored. The power model is the
base model's structure refitted on train. The base model is read only (SHA-256 checked) and never changed.

Research protocols are default-deny: an m2.2 model is trained or evaluated only if 'm2.2' is in
RESEARCH_TRAINING_APPROVED, which is empty. Adding it is a reviewed code change. Without it, spec()
refuses the request with 403 FORBIDDEN before any job is queued, and train_m22() and every evaluation
of an m2.2 model refuse again on their own, so a stale or hand-made job or a direct call cannot bypass it.
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from bm_common import db, registry, validation
from bm_common.problems import ApiError
from twin import SERVICE, carry, control, daily_energy, rc
from twin.data import LOOKBACK, Loaded, building_info, load, meter, window

log = logging.getLogger("bm.twin.control")
KIND = "control"
ALGORITHM = "pi"
FEATURE_SET = "SETPOINT_TEMPERATURE_MODE"
MIN_FIT_RUNS = 20
FIT_STRIDE = 48                    # 24-h fitting runs every 12 h (replay of 72 h warm-up + 24 h per run)
PARSIMONY = 0.02
SELECTION_CRITERION = "mean validation RMSE of closed-loop air temperature at 1h, 6h and 24h"
PROTOCOLS = ("m2.1", "m2", "m2.2")
RESEARCH_PROTOCOLS = ("m2.2",)                  # research-only: need RESEARCH_TRAINING_APPROVED
RESEARCH_TRAINING_APPROVED: frozenset[str] = frozenset()   # none approved; adding one is a reviewed code change
MODE_SOURCES = ("meter",)
R2_V1_GAIN = 0.02              # m2.2 R2 validation confirmation: V1 >= 2 % lower than the base (mean and >= 2/3 of zones)
R2_T_TOLERANCE = 0.02          # ... and closed-loop criterion <= 2 % higher
LAG_VALVE_GAIN = 0.02          # m2.1: lag variant must cut validation valve-replay RMSE by >= 2 %
LAG_T_TOLERANCE = 0.02         # m2.1: ... while its closed-loop criterion is at most 2 % worse
LAG_CRITERION = ("valve lag selected if plausible, validation valve-replay RMSE >= 2 % lower and closed-loop "
                 "criterion <= 2 % higher than the instant structure")
POWER_CRITERION = "validation RMSE of 15-min thermal power from measured valves"
WHATIF = {"setpoint_1k": "setpoint 1 K towards less HVAC (heating -1 K, cooling +1 K)",
          "reduce_half": "valve opening halved (HVAC_REDUCE 0.5)", "off": "valve closed (HVAC_OFF)"}


def require_research_approval(protocol: Any, action: str = "training") -> None:
    """Default-deny for research protocols: refuses (403) a protocol of RESEARCH_PROTOCOLS that is not in
    RESEARCH_TRAINING_APPROVED. Read at call time, so every caller sees the same policy."""
    if protocol in RESEARCH_PROTOCOLS and protocol not in RESEARCH_TRAINING_APPROVED:
        raise ApiError("FORBIDDEN", f"Protocol {protocol} is research-only and not approved for {action}; approval is "
                                    "a reviewed code change to RESEARCH_TRAINING_APPROVED (research doc 13.10)")


def spec(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ApiError("VALIDATION_FAILED", "Training request must be a JSON object")
    errors: validation.Errors = []
    config = payload.get("config") or {}
    if not isinstance(config, dict):
        errors.append({"field": "config", "message": "must be an object"})
        config = {}
    require_research_approval(config.get("protocol"))          # before any other check: incomplete m2.2 requests too
    building_id = payload.get("building_id")
    if not isinstance(building_id, str) or not building_id:
        errors.append({"field": "building_id", "message": "required string"})
    if payload.get("algorithm") != ALGORITHM:
        errors.append({"field": "algorithm", "message": f"'{ALGORITHM}' for controller and power models"})
    structures = config.get("structures", list(control.STRUCTURES))
    if (not isinstance(structures, list) or not structures or len(set(structures)) != len(structures)
            or any(s not in control.STRUCTURES for s in structures)):
        errors.append({"field": "config.structures", "message": f"non-empty list without duplicates from {list(control.STRUCTURES)}"})
    protocol = config.get("protocol", PROTOCOLS[0])
    if protocol not in PROTOCOLS:
        errors.append({"field": "config.protocol", "message": f"one of {list(PROTOCOLS)}"})
    thermal_id = config.get("thermal_model_id")
    if thermal_id is not None and (not isinstance(thermal_id, str) or not thermal_id):
        errors.append({"field": "config.thermal_model_id", "message": "string (default: the building's ACTIVE thermal model)"})
    allowed = ["structures", "thermal_model_id", "protocol", "base_control_model_id", "mode_source"]
    for key in config:
        if key not in allowed:
            errors.append({"field": f"config.{key}", "message": f"unknown; allowed: {allowed}"})
    base_id, mode_source = config.get("base_control_model_id"), config.get("mode_source")
    if protocol == "m2.2":
        if not isinstance(base_id, str) or not base_id:
            errors.append({"field": "config.base_control_model_id", "message": "required for m2.2: the frozen m2.1 control model"})
        if mode_source not in MODE_SOURCES:
            errors.append({"field": "config.mode_source", "message": f"required for m2.2: one of {list(MODE_SOURCES)}"})
    elif base_id is not None or mode_source is not None:
        errors.append({"field": "config", "message": "base_control_model_id and mode_source are for protocol m2.2 only"})
    if payload.get("split") not in (None, "default"):
        errors.append({"field": "split", "message": "training always fits on train and selects on validation; omit or 'default'"})
    validation.raise_if(errors, "Invalid training request")
    out = {"building_id": building_id, "algorithm": ALGORITHM, "structures": list(structures),
           "thermal_model_id": thermal_id, "protocol": protocol}
    if protocol == "m2.2":
        out.update({"base_control_model_id": base_id, "mode_source": mode_source})
    return out


def thermal_row(conn, building_id: str, thermal_id: str | None) -> dict[str, Any]:
    """The frozen thermal model: given, or the building's ACTIVE one. Read only."""
    from twin import training
    if thermal_id is None:
        row = conn.execute(f"""SELECT {registry.COLUMNS} FROM ml.model WHERE module = %s AND building_id = %s
                                 AND status = 'ACTIVE' AND metrics ->> 'kind' = %s""",
                           (SERVICE, building_id, training.KIND)).fetchone()
        if row is None:
            raise ApiError("CONFLICT", f"'{building_id}' has no ACTIVE thermal model; give config.thermal_model_id")
        return row
    row = registry.get(conn, SERVICE, thermal_id)
    if (row["metrics"] or {}).get("kind") != training.KIND or row["building_id"] != building_id:
        raise ApiError("VALIDATION_FAILED", f"model {thermal_id} is not a thermal model of '{building_id}'")
    if row["status"] not in ("READY", "ACTIVE"):
        raise ApiError("CONFLICT", f"thermal model {thermal_id} is {row['status']}")
    return row


# ---------------------------------------------------------------- scoring (validation and test)

def score_zone(frame: pd.DataFrame, rows: np.ndarray, tpart: dict[str, Any], ctrls: dict[str, dict[str, float]],
               sp_median: float) -> dict[str, Any]:
    """Closed-loop temperature errors per horizon for each controller, the open loop (measured valve)
    and persistence on the same runs; valve replay errors on 24-h runs (all steps and setpoint
    departures); saturation shares."""
    kind, st, p = tpart["kind"], tpart["structure"], tpart["params"]
    out: dict[str, Any] = {}
    for hname, H in rc.HORIZONS.items():
        r = control.runs(frame, rows, H, rc.EVAL_STRIDE, kind)
        res: dict[str, Any] = {"runs": len(r)}
        if len(r):
            res["open_loop"] = rc.errors(control.closed_loop(st, p, kind, None, r, measured_valve=True)[0][:, -1], r.seg)
            res["persistence"] = rc.errors(r.seg.T0.copy(), r.seg)
            for name, c in ctrls.items():
                res[f"cl_{name}"] = rc.errors(control.closed_loop(st, p, kind, c, r)[0][:, -1], r.seg)
        out[hname] = res
    r = control.runs(frame, rows, 96, rc.EVAL_STRIDE, kind)
    valve: dict[str, Any] = {"runs": len(r)}
    if len(r):
        depart = np.abs(r.sp - sp_median) >= control.SETPOINT_DEPARTURE_K
        valve["departure_steps"] = float(depart.sum())
        valve["persistence"] = control.valve_errors(np.repeat(r.seg.u[:, :1], r.seg.u.shape[1], axis=1), r.seg.u)
        valve["measured_saturation"] = control.saturation(r.seg.u)
        for name, c in ctrls.items():
            pred = control.replay(c, kind, p, r)
            valve[name] = control.valve_errors(pred, r.seg.u)
            valve[f"{name}_departure"] = control.valve_errors(pred, r.seg.u, depart)
            valve[f"{name}_saturation"] = control.saturation(pred)
    out["valve"] = valve
    return out


def whatif_zone(frame: pd.DataFrame, rows: np.ndarray, tpart: dict[str, Any], ctrl: dict[str, float]) -> dict[str, Any]:
    """Extrapolated interventions on 24-h closed-loop runs: change of the mean air temperature and of
    the summed |valve heat| against the unchanged closed loop. Directions are checked; sizes are model
    extrapolations (no intervention ground truth)."""
    kind, st, p = tpart["kind"], tpart["structure"], tpart["params"]
    r = control.runs(frame, rows, 96, rc.EVAL_STRIDE, kind)
    if not len(r):
        return {}
    m0 = control.run_mode(kind, p, r, ctrl)[:, 0]
    base_T, base_u = control.closed_loop(st, p, kind, ctrl, r)
    heat = lambda u: np.abs(u * (p["c"] + p["d"] * r.seg.Trm)).sum(axis=1)
    base_heat = heat(base_u)
    out: dict[str, Any] = {}
    cases = {"setpoint_1k": {"sp_delta": -m0}, "reduce_half": {"u_scale": 0.5}, "off": {"valve_off": True}}
    for name, kw in cases.items():
        T, u = control.closed_loop(st, p, kind, ctrl, r, **kw)
        dT = (T - base_T).mean(axis=1)                      # K, mean over the run
        dheat = heat(u) - base_heat
        # less HVAC: a heated zone gets cooler, a cooled zone warmer, and the valve heat does not grow
        direction = np.where(m0 > 0, dT <= 1e-9, dT >= -1e-9) & (dheat <= 1e-9)
        out[name] = {"runs": float(len(r)), "mean_dT_heating_k": float(dT[m0 > 0].mean()) if (m0 > 0).any() else None,
                     "mean_dT_cooling_k": float(dT[m0 < 0].mean()) if (m0 < 0).any() else None,
                     "heat_change_share": float(dheat.sum() / base_heat.sum()) if base_heat.sum() > 0 else None,
                     "direction_ok_share": float(direction.mean())}
    return out


def zone_q(loaded: Loaded, tbundle: dict[str, Any], zones: list[str]) -> np.ndarray:
    """Valve heat of each power zone over the grid from measured valves [n, Z] (NaN where missing)."""
    Trm = loaded.weather["Trm"].to_numpy(float)
    cols = []
    for z in zones:
        tp = tbundle["zones"][z]
        u = loaded.zones[z]["u"].to_numpy(float)
        cols.append(rc.hvac_heat(tp["structure"], tp["kind"], tp["params"], u, Trm))
    return np.column_stack(cols)


def weather_x(loaded: Loaded) -> np.ndarray:
    w = loaded.weather
    return np.column_stack([w["To"].to_numpy(float), w["Trm"].to_numpy(float), w["I"].to_numpy(float) / 1000.0])


def score_power(loaded: Loaded, rows: np.ndarray, tbundle: dict[str, Any], power: dict[str, Any],
                ctrls: dict[str, dict[str, float]] | None, frames: dict[str, pd.DataFrame],
                whatif: bool = False, arrays: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """15-min thermal power errors (measured valves) and 24-h thermal energy errors for the model
    from measured valves, the model from closed-loop valves (every power zone controlled), yesterday's
    measured energy, the weather-only regression and, where fitted, the daily energy estimate, on the same
    24-h runs. arrays, if given, receives the runs' energies and weather change (to fit that estimate)."""
    zones = power["zones"]
    P = loaded.weather["hvac_power"].to_numpy(float)
    q = zone_q(loaded, tbundle, zones)
    X = weather_x(loaded)
    ok = rows & np.isfinite(P) & np.isfinite(q).all(axis=1) & np.isfinite(X).all(axis=1)
    out: dict[str, Any] = {"steps": float(ok.sum())}
    for name, m in power["fits"].items():
        out[name] = control.power_errors(control.predict_power(m, q[ok], name), P[ok])
    out["weather_linear"] = control.power_errors(control.predict_weather_power(power["weather_linear"], X[ok]), P[ok])
    sel = power["structure"]
    out["selected"] = out[sel]

    # 24-h energy: runs where every power zone has a complete closed-loop run, meter complete over the
    # run and the 24 h before (for the persistence baseline)
    H = 96
    if not ctrls or any(z not in ctrls for z in zones):
        out["energy"] = {"runs": 0.0, "note": "closed-loop energy needs a controller for every power zone"}
        return out
    per_zone = {z: control.runs(frames[z], rows, H, rc.EVAL_STRIDE, tbundle["zones"][z]["kind"]) for z in zones}
    common = set(per_zone[zones[0]].seg.starts.tolist())
    for z in zones[1:]:
        common &= set(per_zone[z].seg.starts.tolist())
    Pf = np.nan_to_num(P, nan=np.inf)
    starts = np.array(sorted(s for s in common if s >= H and np.isfinite(Pf[s - H:s + H]).all()), dtype=int)
    if not len(starts):
        out["energy"] = {"runs": 0.0}
        return out
    runs = {z: control.subset(r, np.isin(r.seg.starts, starts)) for z, r in per_zone.items()}
    win = np.lib.stride_tricks.sliding_window_view
    E_meter = control.thermal_energy_kwh(win(P, H)[starts])
    E_yesterday = control.thermal_energy_kwh(win(P, H)[starts - H])
    E_weather = control.thermal_energy_kwh(control.predict_weather_power(
        power["weather_linear"], X[(starts[:, None] + np.arange(H)).ravel()]).reshape(len(starts), H))

    def building_power(valves: dict[str, np.ndarray]) -> np.ndarray:
        qs = []
        for z in zones:
            tp = tbundle["zones"][z]["params"]
            qs.append(valves[z] * (tp["c"] + tp["d"] * runs[z].seg.Trm))
        qz = np.stack(qs, axis=-1)                                        # [S, H, Z]
        return control.predict_power(power["fits"][sel], qz.reshape(-1, len(zones)), sel).reshape(len(starts), H)

    def closed(case: str | None = None) -> dict[str, np.ndarray]:
        res = {}
        for z in zones:
            tp = tbundle["zones"][z]
            kw: dict[str, Any] = {}
            if case == "setpoint_1k":       # each zone 1 K towards less HVAC in its own mode at the run start
                kw = {"sp_delta": -control.run_mode(tp["kind"], tp["params"], runs[z], ctrls[z])[:, 0]}
            elif case == "reduce_half":
                kw = {"u_scale": 0.5}
            elif case == "off":
                kw = {"valve_off": True}
            res[z] = control.closed_loop(tp["structure"], tp["params"], tp["kind"], ctrls[z], runs[z], **kw)[1]
        return res

    E_measured_valves = control.thermal_energy_kwh(building_power({z: runs[z].seg.u for z in zones}))
    E_closed = control.thermal_energy_kwh(building_power(closed()))
    err = lambda e: control.power_errors(e, E_meter)
    out["energy"] = {"runs": float(len(starts)), "meter_mean_kwh": float(E_meter.mean()),
                     "model_measured_valves": err(E_measured_valves), "model_closed_loop": err(E_closed),
                     "persistence_yesterday": err(E_yesterday), "weather_linear": err(E_weather)}
    change = daily_energy.weather_change(X[:, 0], X[:, 2], starts)
    if arrays is not None:
        arrays.update(twin=E_closed, yesterday=E_yesterday, change=change, metered=E_meter)
    if power.get("daily_energy"):
        E_daily = daily_energy.estimate(power["daily_energy"]["weights"], E_closed, E_yesterday, change)
        known = np.isfinite(E_daily)
        out["energy"]["daily_estimate"] = control.power_errors(E_daily[known], E_meter[known])
    if whatif:
        out["whatif_energy"] = {}
        for case in WHATIF:
            dE = control.thermal_energy_kwh(building_power(closed(case))) - E_closed
            out["whatif_energy"][case] = {"runs": float(len(starts)), "mean_dE_kwh": float(dE.mean()),
                                          "direction_ok_share": float(np.mean(dE <= 1e-6))}
    return out


def carried_errors(bundle: dict[str, Any], tbundle: dict[str, Any], frames: dict[str, pd.DataFrame], rows: np.ndarray,
                   prefix: str) -> dict[str, float]:
    """Temperature errors with the carried error (twin.carry), per zone and pooled; empty for a model without it."""
    per_zone = {z: carry.score(frames[z], rows, tbundle["zones"][z], p["controller"], p["carry"])
                for z, p in bundle["zones"].items() if "carry" in p and z in frames}
    out = {f"{z}_{prefix}_closed_loop_carried_rmse_{h}": e for z, s in per_zone.items() for h, e in s.items()}
    for h in rc.HORIZONS if per_zone else ():
        out[f"{prefix}_closed_loop_carried_rmse_{h}"] = float(np.mean([s[h] for s in per_zone.values()]))
    return out


def with_net_meter(conn, info, loaded: Loaded) -> str | None:
    """Fills weather['hvac_power'] with heating_power - cooling_power where the building has no hvac_power of its own
    (amendment 9). Returns the meter's name, or None without a meter."""
    if "hvac_power" in loaded.weather:
        return "hvac_power"
    net, source = meter(conn, info, loaded.grid)
    if net is not None:
        loaded.weather["hvac_power"] = net
    return source


def fit_power(loaded: Loaded, train: np.ndarray, val: np.ndarray, tbundle: dict[str, Any],
              protocol: str = "m2") -> dict[str, Any] | None:
    """DFAB-style building meter only. Zones: every thermal zone with a valve."""
    if "hvac_power" not in loaded.weather or not loaded.weather["hvac_power"].notna().any():
        return None
    zones = sorted(z for z, tp in tbundle["zones"].items() if tp["kind"] is not None and z in loaded.zones)
    if not zones:
        return None
    P = loaded.weather["hvac_power"].to_numpy(float)
    q = zone_q(loaded, tbundle, zones)
    X = weather_x(loaded)
    ok = train & np.isfinite(P) & np.isfinite(q).all(axis=1) & np.isfinite(X).all(axis=1)
    if ok.sum() < 96 * MIN_FIT_RUNS:
        return None
    structures = control.POWER_STRUCTURES_M21 if protocol == "m2.1" else control.POWER_STRUCTURES
    fits = {s: control.fit_power(q[ok], P[ok], s) for s in structures}
    power = {"zones": zones, "fits": fits, "weather_linear": control.fit_weather_power(X[ok], P[ok]),
             "train_steps": float(ok.sum()), "structure": structures[0]}
    vok = val & np.isfinite(P) & np.isfinite(q).all(axis=1)
    crit = {s: control.power_errors(control.predict_power(f, q[vok], s), P[vok]).get("rmse") for s, f in fits.items()}
    zero = {s: control.zero_valve_kw(f) for s, f in fits.items()}
    plausible = {s: not f["at_zero"] and (protocol != "m2.1" or abs(zero[s]) <= control.ZERO_VALVE_KW)
                 for s, f in fits.items()}
    pool = [s for s in structures if plausible[s] and crit[s] is not None] or \
           [s for s in structures if crit[s] is not None]
    chosen = pool[0]
    for s in pool[1:]:
        if crit[s] < crit[chosen] * (1 - PARSIMONY):
            chosen = s
    power.update({"structure": chosen, "selection": {"criterion": POWER_CRITERION, "values": crit,
                                                     "plausible": plausible, "parsimony": PARSIMONY,
                                                     "zero_valve_kw": zero, "protocol": protocol}})
    return power


def select(crit: dict[str, float], plausible: dict[str, bool]) -> str:
    pool = [s for s in control.STRUCTURES if s in crit and plausible[s]] or [s for s in control.STRUCTURES if s in crit]
    chosen = pool[0]
    for s in pool[1:]:
        if crit[s] < crit[chosen] * (1 - PARSIMONY):
            chosen = s
    return chosen


def model_version() -> str:
    return f"pi-{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:8]}"


def with_meter_mode(frames: dict[str, pd.DataFrame], net: np.ndarray) -> dict[str, pd.DataFrame]:
    """Zone frames with the R2 meter mode column 'Mm' (from steps strictly before each row)."""
    mm = control.meter_mode(net)
    for f in frames.values():
        f["Mm"] = mm
    return frames


def base_model(conn, building_id: str, model_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    row = registry.get(conn, SERVICE, model_id)
    m = row["metrics"] or {}
    if m.get("kind") != KIND or row["building_id"] != building_id or m.get("protocol") != "m2.1":
        raise ApiError("VALIDATION_FAILED", f"model {model_id} is not an m2.1 control model of '{building_id}'")
    if row["status"] not in ("READY", "ACTIVE"):
        raise ApiError("CONFLICT", f"base control model {model_id} is {row['status']}")
    return row, registry.load(row)


def fit_power_fixed(loaded: Loaded, train: np.ndarray, tbundle: dict[str, Any], base: dict[str, Any]) -> dict[str, Any] | None:
    """m2.2: the base model's power structure and zones, refitted on train (no selection)."""
    if not base or "hvac_power" not in loaded.weather:
        return None
    zones, structure = base["zones"], base["structure"]
    P = loaded.weather["hvac_power"].to_numpy(float)
    q = zone_q(loaded, tbundle, zones)
    X = weather_x(loaded)
    ok = train & np.isfinite(P) & np.isfinite(q).all(axis=1) & np.isfinite(X).all(axis=1)
    if ok.sum() < 96 * MIN_FIT_RUNS:
        return None
    fit = control.fit_power(q[ok], P[ok], structure)
    return {"zones": zones, "fits": {structure: fit}, "weather_linear": control.fit_weather_power(X[ok], P[ok]),
            "train_steps": float(ok.sum()), "structure": structure,
            "selection": {"rule": "structure held at the base m2.1 model (no selection)", "zero_valve_kw": {structure: control.zero_valve_kw(fit)}}}


def confirmation(zones: dict[str, Any]) -> dict[str, Any]:
    """m2.2 R2 validation confirmation (research doc 13.10 rule 5; point values): building-mean valve
    replay RMSE at least R2_V1_GAIN below the frozen base's and in at least 2/3 of zones, closed-loop
    criterion at most R2_T_TOLERANCE above."""
    v1, crit, zrel = {}, {}, {}
    for z, p in zones.items():
        sc, st = p["validation"], p["structure"]
        c, b = sc["valve"].get(st, {}).get("rmse"), sc["valve"].get("m21", {}).get("rmse")
        tc = [sc[h].get(f"cl_{st}", {}).get("rmse") for h in rc.HORIZONS]
        tb = [sc[h].get("cl_m21", {}).get("rmse") for h in rc.HORIZONS]
        if None in (c, b) or None in tc or None in tb:
            continue
        v1[z], crit[z] = (c, b), (float(np.mean(tc)), float(np.mean(tb)))
        zrel[z] = c / b - 1.0
    if not v1:
        return {"passed": False, "reason": "no zone with complete validation scores"}
    cand, base = float(np.mean([x[0] for x in v1.values()])), float(np.mean([x[1] for x in v1.values()]))
    tc, tb = float(np.mean([x[0] for x in crit.values()])), float(np.mean([x[1] for x in crit.values()]))
    share = float(np.mean([r <= -R2_V1_GAIN for r in zrel.values()]))
    checks = {"v1_mean": cand <= base * (1 - R2_V1_GAIN), "v1_zone_share": share >= 2 / 3 - 1e-9,
              "closed_loop_criterion": tc <= tb * (1 + R2_T_TOLERANCE),
              "plausible": all(p["plausibility"]["plausible"] for p in zones.values())}
    return {"passed": all(checks.values()), "checks": checks, "v1_rmse": {"candidate": cand, "base": base},
            "v1_rel": cand / base - 1.0, "v1_zone_rel": zrel, "v1_zone_share_improved": share,
            "closed_loop_criterion": {"candidate": tc, "base": tb}, "closed_loop_rel": tc / tb - 1.0,
            "rule": "research doc 13.10 rule 5 (fixed before fitting)"}


def train_m22(s: dict[str, Any], job_id: str | None, report) -> dict[str, Any]:
    """Remediation R2 candidate: the base m2.1 structures refitted on train with the meter mode."""
    require_research_approval("m2.2")      # independent of spec(): direct calls and stale or hand-made jobs
    from twin import training
    started = time.time()
    with db.connect() as conn:
        info = building_info(conn, s["building_id"])
        brow, base = base_model(conn, s["building_id"], s["base_control_model_id"])
        if s["thermal_model_id"] not in (None, base["thermal_model_id"]):
            raise ApiError("VALIDATION_FAILED", "m2.2 keeps the base model's thermal model")
        trow = registry.get(conn, SERVICE, base["thermal_model_id"])
        tbundle = registry.load(trow)
        tr_start, tr_end = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        loaded = load(conn, info, tr_start - LOOKBACK, va_end)
        net, source = meter(conn, info, loaded.grid)
    if net is None:
        raise ApiError("VALIDATION_FAILED", f"'{s['building_id']}' has no building HVAC meter for the meter mode")
    report(0.1, "loaded")
    train_rows, val_rows = training.mask(loaded.grid, tr_start, tr_end), training.mask(loaded.grid, va_start, va_end)
    frames = with_meter_mode({z: rc.zone_frame(loaded.weather, loaded.zones[z]) for z in base["zones"] if z in loaded.zones}, net)
    mm = frames[next(iter(frames))]["Mm"].to_numpy() if frames else np.zeros(0)
    zones: dict[str, Any] = {}
    skipped: dict[str, str] = dict(base.get("skipped", {}))
    for i, (z, bp) in enumerate(sorted(base["zones"].items()), 1):
        if z not in frames:
            skipped[z] = "no data"
            continue
        tp = tbundle["zones"][z]
        kind, p, st = tp["kind"], tp["params"], bp["structure"]
        fit_runs = control.runs(frames[z], train_rows, rc.FIT_H, FIT_STRIDE, kind)
        if len(fit_runs) < MIN_FIT_RUNS:
            skipped[z] = f"only {len(fit_runs)} complete 24-h training runs with setpoints (need {MIN_FIT_RUNS})"
            continue
        f = control.fit(st, "setpoint", kind, p, fit_runs, meter_mode=True)
        check = control.plausibility(st, kind, tp["structure"], p, f["params"], f["at_bounds"])
        ref = control.fit(st, "constant_ref", kind, p, fit_runs, meter_mode=True)
        sp_median = float(np.nanmedian(frames[z].loc[train_rows, "sp"]))
        val_scores = score_zone(frames[z], val_rows, tp, {st: f["params"], "m21": bp["controller"],
                                                          "constant_ref": ref["params"]}, sp_median)
        v = val_scores["valve"]
        zones[z] = {"kind": kind, "thermal_structure": tp["structure"], "structure": st, "controller": f["params"],
                    "constant_ref": ref["params"], "fits": {st: f}, "plausibility": check, "checks": {st: check},
                    "selection": {"rule": "structure held at the base m2.1 model; parameters refitted on train with the meter mode"},
                    "mode_source": "meter", "base_controller": bp["controller"], "base_structure": bp["structure"],
                    "setpoint_median_degc": sp_median,
                    "setpoint_evidence": control.evidence(v.get(f"{st}_departure", {}), v.get("constant_ref_departure", {})),
                    "validation": val_scores, "whatif": whatif_zone(frames[z], val_rows, tp, f["params"]),
                    "train_runs": len(fit_runs), "switch_over_trm_degc": control.switch_over(kind, p)}
        report(0.1 + 0.7 * i / len(base["zones"]), f"zone {z}")
    if not zones:
        raise ApiError("VALIDATION_FAILED", f"No zone of '{s['building_id']}' could get a controller: {skipped}")
    ctrls = {z: p["controller"] for z, p in zones.items()}
    power = fit_power_fixed(loaded, train_rows, tbundle, base.get("power"))
    power_val = None
    if power:
        power_val = score_power(loaded, val_rows, tbundle, power, ctrls, frames, whatif=True)
        comp = score_power(loaded, val_rows, tbundle, power, {z: p["base_controller"] for z, p in zones.items()}, frames)
        power_val["energy"]["model_closed_loop_m21"] = comp.get("energy", {}).get("model_closed_loop", {})
        power["validation"] = power_val
    conf = confirmation(zones)
    metrics = summarise(zones, power_val, "val")
    metrics.update({"kind": KIND, "protocol": "m2.2", "mode_source": "meter", "base_control_model_id": brow["model_id"],
                    "thermal_model_id": trow["model_id"], "zones": float(len(zones)), "zones_skipped": float(len(skipped)),
                    "zones_plausible": float(sum(p["plausibility"]["plausible"] for p in zones.values())),
                    "energy_basis": "HVAC_THERMAL" if power else "UNAVAILABLE", "meter_source": source,
                    "train_meter_mode_clear_share": float(np.mean(mm[train_rows] != 0)),
                    "val_meter_mode_clear_share": float(np.mean(mm[val_rows] != 0)),
                    "val_r2_confirmation_passed": float(conf["passed"]), "val_r2_v1_rel": conf.get("v1_rel"),
                    "val_r2_closed_loop_rel": conf.get("closed_loop_rel"),
                    "train_seconds": round(time.time() - started, 1)})
    for z, p in zones.items():
        metrics[f"{z}_structure_{p['structure']}"] = 1.0
        metrics[f"{z}_setpoint_evidence_{p['setpoint_evidence']}"] = 1.0
    version = model_version()
    bundle = {"kind": KIND, "version": version, "building_id": s["building_id"], "thermal_model_id": trow["model_id"],
              "thermal_version": trow["version"], "split": info.split, "spec": s, "zones": zones, "skipped": skipped,
              "power": power, "base_control_model": {"id": brow["model_id"], "version": brow["version"],
                                                     "sha256": brow["artefact_sha256"]},
              "meter": {"source": source, "window_steps": control.METER_MODE_WINDOW, "min_steps": control.METER_MODE_MIN_STEPS,
                        "min_kw": control.METER_MODE_MIN_KW, "dominance": control.METER_MODE_DOMINANCE},
              "confirmation": conf,
              "result_types": {"measured": "sensor and meter data", "fitted": "model output scored against measured data",
                               "extrapolated": "what-if interventions without ground truth (direction checked only)"}}
    with db.connect() as conn:
        row = registry.save(conn, SERVICE, bundle, building_id=s["building_id"], dataset_id=info.dataset_id,
                            algorithm=ALGORITHM, name=f"{s['building_id']}-twin-control", version=version,
                            feature_set=FEATURE_SET, metrics=registry.clean(metrics),
                            config={"thermal_model_id": trow["model_id"], "protocol": "m2.2", "mode_source": "meter",
                                    "base_control_model_id": brow["model_id"]},
                            split="validation", job_id=job_id)
        if not conf["passed"]:
            conn.execute("UPDATE ml.model SET status = 'RETIRED' WHERE id = %s", (row["model_id"],))
            row = registry.get(conn, SERVICE, row["model_id"])
    log.info("m2.2 R2 control %s for %s: confirmation %s", version, s["building_id"], conf["passed"])
    return registry.summary(row)


def train(payload: dict[str, Any], job_id: str | None = None, progress=None) -> dict[str, Any]:
    from twin import training
    s = spec(payload)
    report = progress or (lambda f, m: None)
    if s["protocol"] == "m2.2":
        return train_m22(s, job_id, report)
    started = time.time()
    with db.connect() as conn:
        info = building_info(conn, s["building_id"])
        trow = thermal_row(conn, s["building_id"], s["thermal_model_id"])
        tbundle = registry.load(trow)
        tr_start, tr_end = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        loaded = load(conn, info, tr_start - LOOKBACK, va_end)
    report(0.1, "loaded")
    train_rows, val_rows = training.mask(loaded.grid, tr_start, tr_end), training.mask(loaded.grid, va_start, va_end)
    zones: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    frames: dict[str, pd.DataFrame] = {}
    for i, (z, tp) in enumerate(sorted(tbundle["zones"].items()), 1):
        if z not in loaded.zones:
            skipped[z] = "no data"
            continue
        frames[z] = rc.zone_frame(loaded.weather, loaded.zones[z])
        if tp["kind"] is None:
            skipped[z] = "no valve"
        elif not tp["plausibility"]["plausible"]:
            skipped[z] = "frozen thermal model is physically implausible"
        elif not frames[z].loc[train_rows, "sp"].notna().any():
            skipped[z] = "no setpoint"
        else:
            try:
                zones[z] = fit_zone(frames[z], train_rows, val_rows, tp, s["structures"], s["protocol"])
            except ValueError as exc:
                skipped[z] = str(exc)
        report(0.1 + 0.7 * i / len(tbundle["zones"]), f"zone {z}")
    if not zones:
        raise ApiError("VALIDATION_FAILED", f"No zone of '{s['building_id']}' could get a controller: {skipped}")
    ctrls = {z: p["controller"] for z, p in zones.items()}
    power = fit_power(loaded, train_rows, val_rows, tbundle, s["protocol"])
    power_val = score_power(loaded, val_rows, tbundle, power, ctrls, frames, whatif=True) if power else None
    if power:
        power["validation"] = power_val
    report(0.95, "power model")
    metrics = summarise(zones, power_val, "val")
    metrics.update({"kind": KIND, "protocol": s["protocol"], "thermal_model_id": trow["model_id"], "zones": float(len(zones)),
                    "zones_skipped": float(len(skipped)),
                    "zones_plausible": float(sum(p["plausibility"]["plausible"] for p in zones.values())),
                    "energy_basis": "HVAC_THERMAL" if power else "UNAVAILABLE",
                    "train_seconds": round(time.time() - started, 1)})
    for z, p in zones.items():
        metrics[f"{z}_structure_{p['structure']}"] = 1.0
        metrics[f"{z}_setpoint_evidence_{p['setpoint_evidence']}"] = 1.0
    version = model_version()
    bundle = {"kind": KIND, "version": version, "building_id": s["building_id"], "thermal_model_id": trow["model_id"],
              "thermal_version": trow["version"], "split": info.split, "spec": s, "zones": zones,
              "skipped": skipped, "power": power,
              "result_types": {"measured": "sensor and meter data", "fitted": "model output scored against measured data",
                               "extrapolated": "what-if interventions without ground truth (direction checked only)"}}
    with db.connect() as conn:
        row = registry.save(conn, SERVICE, bundle, building_id=s["building_id"], dataset_id=info.dataset_id,
                            algorithm=ALGORITHM, name=f"{s['building_id']}-twin-control", version=version,
                            feature_set=FEATURE_SET, metrics=metrics,
                            config={"structures": s["structures"], "thermal_model_id": trow["model_id"],
                                    "protocol": s["protocol"]},
                            split="validation", job_id=job_id)
    log.info("control %s for %s: %d zones, %d skipped, power %s", version, s["building_id"], len(zones),
             len(skipped), power["structure"] if power else None)
    return registry.summary(row)


def fit_zone(frame: pd.DataFrame, train: np.ndarray, val: np.ndarray, tp: dict[str, Any],
             structures: list[str], protocol: str = "m2") -> dict[str, Any]:
    kind, p = tp["kind"], tp["params"]
    fit_runs = control.runs(frame, train, rc.FIT_H, FIT_STRIDE, kind)
    if len(fit_runs) < MIN_FIT_RUNS:
        raise ValueError(f"only {len(fit_runs)} complete 24-h training runs with setpoints (need {MIN_FIT_RUNS})")
    fits = {st: control.fit(st, "setpoint", kind, p, fit_runs) for st in structures}
    checks = {st: control.plausibility(st, kind, tp["structure"], p, f["params"], f["at_bounds"]) for st, f in fits.items()}
    sp_median = float(np.nanmedian(frame.loc[train, "sp"]))
    val_scores = score_zone(frame, val, tp, {st: f["params"] for st, f in fits.items()}, sp_median)
    crit = {}
    for st in structures:
        vals = [val_scores[h].get(f"cl_{st}", {}).get("rmse") for h in rc.HORIZONS]
        crit[st] = float(np.mean(vals)) if all(v is not None and np.isfinite(v) for v in vals) else None
    usable = {st: v for st, v in crit.items() if v is not None}
    if not usable:
        raise ValueError("no complete validation runs with setpoints at every horizon")
    selected = select(usable, {st: checks[st]["plausible"] for st in usable})
    lag: dict[str, Any] | None = None
    if protocol == "m2.1":
        selected, lag = choose_lag(frame, fit_runs, val, tp, selected, fits, checks, crit, val_scores, sp_median)
    ctrl = fits[selected]["params"]
    # setpoint-free comparison: same structure, constant fitted reference instead of the setpoint
    ref = control.fit(selected, "constant_ref", kind, p, fit_runs)
    ev_scores = score_zone(frame, val, tp, {"constant_ref": ref["params"]}, sp_median)
    v = {**val_scores["valve"], **{k: x for k, x in ev_scores["valve"].items() if k.startswith("constant_ref")}}
    for h in rc.HORIZONS:
        val_scores[h]["cl_constant_ref"] = ev_scores[h].get("cl_constant_ref", {"n": 0.0})
    val_scores["valve"] = v
    verdict = control.evidence(v.get(f"{selected}_departure", {}), v.get("constant_ref_departure", {}))
    out_lag = {"lag": lag, "instant_structure": control.base(selected)} if lag is not None else {}
    return {**out_lag, "kind": kind, "thermal_structure": tp["structure"], "structure": selected, "controller": ctrl,
            "constant_ref": ref["params"], "fits": fits, "plausibility": checks[selected], "checks": checks,
            "selection": {"criterion": SELECTION_CRITERION, "values": crit, "parsimony": PARSIMONY,
                          "plausible": {st: checks[st]["plausible"] for st in usable}},
            "setpoint_median_degc": sp_median, "setpoint_evidence": verdict, "validation": val_scores,
            "whatif": whatif_zone(frame, val, tp, ctrl), "train_runs": len(fit_runs),
            "switch_over_trm_degc": control.switch_over(kind, p)}


def choose_lag(frame: pd.DataFrame, fit_runs: control.Runs, val: np.ndarray, tp: dict[str, Any], instant: str,
               fits: dict[str, Any], checks: dict[str, Any], crit: dict[str, float | None],
               val_scores: dict[str, Any], sp_median: float) -> tuple[str, dict[str, Any]]:
    """Milestone 2.1: fit the instant structure's valve-lag variant on train and apply the lag rule on
    validation (fixed before fitting). Adds the variant's fit, checks, criterion and validation scores
    to the given dicts; returns the selected structure and the decision record."""
    kind, p = tp["kind"], tp["params"]
    st = f"{instant}_lag"
    fits[st] = control.fit(st, "setpoint", kind, p, fit_runs)
    checks[st] = control.plausibility(st, kind, tp["structure"], p, fits[st]["params"], fits[st]["at_bounds"])
    sc = score_zone(frame, val, tp, {st: fits[st]["params"]}, sp_median)
    for h in rc.HORIZONS:
        val_scores[h][f"cl_{st}"] = sc[h].get(f"cl_{st}", {"n": 0.0})
    for k, v in sc["valve"].items():
        if k.startswith(st):
            val_scores["valve"][k] = v
    vals = [sc[h].get(f"cl_{st}", {}).get("rmse") for h in rc.HORIZONS]
    crit[st] = float(np.mean(vals)) if all(v is not None and np.isfinite(v) for v in vals) else None
    valve_lag = val_scores["valve"].get(st, {}).get("rmse")
    valve_instant = val_scores["valve"].get(instant, {}).get("rmse")
    ok = (checks[st]["plausible"] and crit[st] is not None and crit[instant] is not None
          and valve_lag is not None and valve_instant is not None
          and valve_lag <= valve_instant * (1 - LAG_VALVE_GAIN)
          and crit[st] <= crit[instant] * (1 + LAG_T_TOLERANCE))
    record = {"rule": LAG_CRITERION, "selected": bool(ok), "plausible": checks[st]["plausible"],
              "closed_loop_criterion": {instant: crit[instant], st: crit[st]},
              "valve_replay_rmse": {instant: valve_instant, st: valve_lag},
              "alpha": fits[st]["params"]["alpha"],
              "valve_time_constant_h": control.valve_time_constant_h(fits[st]["params"])}
    return (st if ok else instant), record


def summarise(zones: dict[str, Any], power: dict[str, Any] | None, prefix: str) -> dict[str, Any]:
    """Flat metrics: per zone and pooled (zones weighted equally) closed-loop, open-loop and
    persistence errors per horizon; valve replay; what-if directions (validation only); power."""
    out: dict[str, Any] = {}
    pooled: dict[str, list[float]] = {}
    for z, p in zones.items():
        sc = p["validation"] if prefix == "val" else p[prefix]
        sel = p["structure"]
        inst = p.get("instant_structure")                 # m2.1: the instant controller, for comparison
        inst = inst if inst and inst != sel else None
        for h in rc.HORIZONS:
            res = sc[h]
            out[f"{z}_{prefix}_runs_{h}"] = float(res["runs"])
            pairs = [("closed_loop", f"cl_{sel}"), ("closed_loop_constant_ref", "cl_constant_ref"),
                     ("open_loop", "open_loop"), ("persistence", "persistence")]
            if inst:
                pairs.append(("closed_loop_instant", f"cl_{inst}"))
            if "cl_m21" in res:                           # m2.2: frozen base controller on the same runs
                pairs.append(("closed_loop_m21", "cl_m21"))
            for name, key in pairs:
                e = res.get(key, {})
                for k in ("mae", "rmse"):
                    if k in e:
                        out[f"{z}_{prefix}_{name}_{k}_{h}"] = e[k]
                        pooled.setdefault(f"{prefix}_{name}_{k}_{h}", []).append(e[k])
        v = sc["valve"]
        vpairs = [("controller", sel), ("constant_ref", "constant_ref"), ("persistence", "persistence"),
                  ("controller_departure", f"{sel}_departure"), ("constant_ref_departure", "constant_ref_departure")]
        if inst:
            vpairs.append(("controller_instant", inst))
        if "m21" in v:
            vpairs.append(("m21", "m21"))
        for name, key in vpairs:
            e = v.get(key, {})
            if "rmse" in e:
                out[f"{z}_{prefix}_valve_{name}_rmse"] = e["rmse"]
                out[f"{z}_{prefix}_valve_{name}_mae"] = e["mae"]
                if not name.endswith("departure"):
                    pooled.setdefault(f"{prefix}_valve_{name}_rmse", []).append(e["rmse"])
        out[f"{z}_{prefix}_valve_departure_steps"] = v.get("departure_steps", 0.0)
        for k, s in (("measured", v.get("measured_saturation", {})), ("controller", v.get(f"{sel}_saturation", {}))):
            for side, x in s.items():
                out[f"{z}_{prefix}_valve_{k}_saturated_{side}"] = x
        if prefix == "val":
            for name, w in p["whatif"].items():
                out[f"{z}_val_whatif_{name}_direction_ok_share"] = w["direction_ok_share"]
                for k in ("mean_dT_heating_k", "mean_dT_cooling_k", "heat_change_share"):
                    if w.get(k) is not None:
                        out[f"{z}_val_whatif_{name}_{k}"] = w[k]
            pl = p["plausibility"]
            out[f"{z}_controller_kp"] = p["controller"]["kp"]
            out[f"{z}_controller_ki"] = p["controller"]["ki"]
            out[f"{z}_controller_u0"] = p["controller"]["u0"]
            if p.get("lag") is not None:
                out[f"{z}_controller_alpha"] = p["controller"].get("alpha", 1.0)
                out[f"{z}_valve_lag_selected"] = float(p["lag"]["selected"])
                out[f"{z}_valve_lag_fitted_time_constant_h"] = p["lag"]["valve_time_constant_h"]
            out[f"{z}_controller_plausible"] = float(pl["plausible"])
            for mode, rad in pl["closed_loop_spectral_radius"].items():
                out[f"{z}_closed_loop_radius_{mode}"] = rad
    for k, vals in pooled.items():
        out[k] = float(np.mean(vals))
    if power:
        for name in ("selected", "split", "pooled", "per_zone", "weather_linear"):
            e = power.get(name, {})
            for k in ("mae", "rmse", "bias"):
                if k in e:
                    out[f"{prefix}_power_{name}_{k}_kw"] = e[k]
        en = power.get("energy", {})
        out[f"{prefix}_energy_runs_24h"] = en.get("runs", 0.0)
        if "meter_mean_kwh" in en:
            out[f"{prefix}_energy_meter_mean_kwh_24h"] = en["meter_mean_kwh"]
        for name in ("model_measured_valves", "model_closed_loop", "model_closed_loop_m21", "persistence_yesterday",
                     "weather_linear", "daily_estimate"):
            e = en.get(name, {})
            for k in ("mae", "rmse", "bias"):
                if k in e:
                    out[f"{prefix}_energy_{name}_{k}_kwh_24h"] = e[k]
        for name, w in power.get("whatif_energy", {}).items():
            out[f"{prefix}_whatif_energy_{name}_mean_dE_kwh"] = w["mean_dE_kwh"]
            out[f"{prefix}_whatif_energy_{name}_direction_ok_share"] = w["direction_ok_share"]
    return out


def evaluate_locked(conn, row: dict[str, Any], name: str) -> dict[str, Any]:
    """Scores a control model on a split (the caller holds the row lock and enforces test-once)."""
    from twin import training
    require_research_approval((row["metrics"] or {}).get("protocol"), "evaluation")
    bundle = registry.load(row)
    trow = registry.get(conn, SERVICE, bundle["thermal_model_id"])
    tbundle = registry.load(trow)
    info = building_info(conn, row["building_id"])
    start, end = window(info.split, name)
    loaded = load(conn, info, start - LOOKBACK, end)
    if bundle["power"]:
        with_net_meter(conn, info, loaded)
    rows = training.mask(loaded.grid, start, end)
    frames = {z: rc.zone_frame(loaded.weather, loaded.zones[z]) for z in tbundle["zones"] if z in loaded.zones}
    m22 = bundle["spec"].get("protocol") == "m2.2"
    if m22:                                              # R2: meter mode from steps strictly before each row
        net, _ = meter(conn, info, loaded.grid)
        frames = with_meter_mode(frames, net if net is not None else np.full(len(loaded.grid), np.nan))
    zones = {}
    for z, p in bundle["zones"].items():
        if z not in frames:
            continue
        ctrls_z = {p["structure"]: p["controller"], "constant_ref": p["constant_ref"]}
        if m22:                                          # frozen base controller on the same runs (comparator)
            ctrls_z["m21"] = p["base_controller"]
        inst = p.get("instant_structure")
        if inst and inst != p["structure"]:                # m2.1: instant controller scored for comparison only
            ctrls_z[inst] = p["fits"][inst]["params"]
        sc = score_zone(frames[z], rows, tbundle["zones"][z], ctrls_z, p["setpoint_median_degc"])
        zones[z] = {**p, name: sc}
    ctrls = {z: p["controller"] for z, p in bundle["zones"].items()}
    power = score_power(loaded, rows, tbundle, bundle["power"], ctrls, frames) if bundle["power"] else None
    if power and m22:
        comp = score_power(loaded, rows, tbundle, bundle["power"], {z: p["base_controller"] for z, p in bundle["zones"].items()}, frames)
        power["energy"]["model_closed_loop_m21"] = comp.get("energy", {}).get("model_closed_loop", {})
    out = summarise(zones, power, name)
    out.update(carried_errors(bundle, tbundle, frames, rows, name))
    if m22:
        out[f"{name}_meter_mode_clear_share"] = float(np.mean(frames[next(iter(frames))]["Mm"].to_numpy()[rows] != 0))
    for z, p in zones.items():
        v = p[name]["valve"]
        out[f"{z}_{name}_setpoint_evidence_{control.evidence(v.get(p['structure'] + '_departure', {}), v.get('constant_ref_departure', {}))}"] = 1.0
    return out

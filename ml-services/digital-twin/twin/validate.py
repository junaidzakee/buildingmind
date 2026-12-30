"""Twin validation (contract validateTwin, job twin.validate): the experiments the project asks for.

MEASURED_TEST_SPLIT, for a building with an active twin:
- temperature, HVAC-load and energy prediction errors on the measured test split, next to simple references. They
  are read from the model rows: the test split was scored once when each model was accepted and is never rescored;
- the response to setpoint changes that people really made, on the validation split (setpoint_changes).
SIMULATED_REFERENCE: scenario accuracy on a simulated building with known physics (twin.reference).

Nothing here fits or changes a model of a real building.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from bm_common import db, registry
from bm_common.problems import ApiError
from twin import SERVICE, control, rc, reference, training
from twin.data import LOOKBACK, building_info, load, window

REFERENCES = ("MEASURED_TEST_SPLIT", "BOPTEST", "SIMULATED_REFERENCE")
SEEDS = tuple(reference.SEED + i for i in range(5))
MIN_CHANGE_K = 1.0                   # control.SETPOINT_DEPARTURE_K: a setpoint change worth looking at
STEADY_BEFORE = 4                    # the old setpoint held for an hour before the change
RESPONSE = 24                        # and the new one for 6 h after it
BOOTSTRAP = 1000
CAUTION = ("observed, not controlled: people change setpoints together with other things (occupancy, windows, weather), "
           "so this shows whether the twin follows such episodes, not that it knows the effect of the change")


def spec(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ApiError("VALIDATION_FAILED", "Request body must be a JSON object")
    errors = []
    if not isinstance(body.get("building_id"), str) or not body["building_id"]:
        errors.append({"field": "building_id", "message": "required string"})
    if body.get("reference") not in REFERENCES:
        errors.append({"field": "reference", "message": f"one of {', '.join(REFERENCES)}"})
    if body.get("twin_model_id") is not None and not isinstance(body["twin_model_id"], str):
        errors.append({"field": "twin_model_id", "message": "string or null"})
    if errors:
        raise ApiError("VALIDATION_FAILED", "Invalid validation request", errors)
    if body["reference"] == "BOPTEST":
        raise ApiError("CAPABILITY_MISSING", "BOPTEST is not available; use SIMULATED_REFERENCE")
    return {"building_id": body["building_id"], "reference": body["reference"], "twin_model_id": body.get("twin_model_id")}


def check(s: dict[str, Any]) -> dict[str, Any] | None:
    """The models to report on (404 or 409 otherwise); None for the simulated reference, which needs none."""
    with db.connect() as conn:
        if conn.execute("SELECT 1 FROM core.building WHERE id = %s", (s["building_id"],)).fetchone() is None:
            raise ApiError("NOT_FOUND", f"Building '{s['building_id']}' not found")
        if s["reference"] == "SIMULATED_REFERENCE":
            return None
        row = conn.execute("""SELECT id::text AS id, thermal_model_id::text AS thermal, control_model_id::text AS control, scope
                                FROM twin.model_pairing WHERE building_id = %s AND status = 'ACTIVE'""",
                           (s["building_id"],)).fetchone()
    if row is None or s["twin_model_id"] not in (None, row["thermal"]):
        raise ApiError("MODEL_NOT_READY", f"Building '{s['building_id']}' has no active digital twin with that model")
    return row


def _errors(m: dict[str, Any], split: str, name: str, unit: str, suffix: str = "") -> dict[str, float | None]:
    return {f"{k}_{unit}": m.get(f"{split}_{name}_{k}{suffix}") for k in ("mae", "rmse", "bias")
            if f"{split}_{name}_{k}{suffix}" in m}


def stored_errors(thermal: dict[str, Any], ctrl: dict[str, Any], split: str) -> dict[str, Any]:
    """The errors saved with the two models for one split; a part a building cannot be scored on is null."""
    temperature = {h: {"twin": _errors(thermal, split, "selected", "k", f"_{h}"),
                       "stays_as_it_is": _errors(thermal, split, "persistence", "k", f"_{h}")} for h in rc.HORIZONS}
    load_, energy = None, None
    if ctrl.get(f"{split}_power_selected_rmse_kw") is not None:
        load_ = {"twin": {k: ctrl.get(f"{split}_power_selected_{k}_kw") for k in ("mae", "rmse", "bias")},
                 "weather_only": {k: ctrl.get(f"{split}_power_weather_linear_{k}_kw") for k in ("mae", "rmse", "bias")}}
    if ctrl.get(f"{split}_energy_model_closed_loop_rmse_kwh_24h") is not None:
        get = lambda name: {k: ctrl.get(f"{split}_energy_{name}_{k}_kwh_24h") for k in ("mae", "rmse", "bias")}
        energy = {"measured_mean": ctrl.get(f"{split}_energy_meter_mean_kwh_24h"), "twin": get("model_closed_loop"),
                  "same_as_yesterday": get("persistence_yesterday"), "weather_only": get("weather_linear")}
    return {"temperature_k": temperature, "hvac_load_kw_15min": load_, "hvac_energy_kwh_24h": energy}


def change_starts(sp: np.ndarray) -> np.ndarray:
    """Steps k with a setpoint change between k and k+1 of at least MIN_CHANGE_K, the old value held for STEADY_BEFORE
    steps and the new one for the rest of a run of RESPONSE steps that starts at k."""
    out = []
    for k in np.flatnonzero(np.abs(np.diff(sp)) >= MIN_CHANGE_K):
        before, after = sp[max(k - STEADY_BEFORE + 1, 0):k + 1], sp[k + 1:k + RESPONSE]
        if len(before) == STEADY_BEFORE and len(after) == RESPONSE - 1 and np.ptp(before) < 0.05 and np.ptp(after) < 0.05:
            out.append(int(k))
    return np.array(out, dtype=int)


def setpoint_changes(building_id: str, pairing: dict[str, Any], thermal: dict[str, Any], ctrl: dict[str, Any]) -> dict[str, Any] | None:
    """Real setpoint changes in the validation split: the twin's temperature with the change, and with the old setpoint
    kept, against the measured temperature. If the twin carries information about setpoints, the first is closer."""
    zones = [z for z, s in pairing["scope"]["zones"].items() if "SET_SETPOINT" in s["actions"]]
    if not zones:
        return None
    with db.connect() as conn:
        info = building_info(conn, building_id)
        start, end = window(info.split, "validation")
        loaded = load(conn, info, start - LOOKBACK, end)
    rows = training.mask(loaded.grid, start, end)
    with_, without, weeks, shift = [], [], [], []
    for z in zones:
        frame, tp, cp = rc.zone_frame(loaded.weather, loaded.zones[z]), thermal["zones"][z], ctrl["zones"][z]
        r = control.runs(frame, rows, RESPONSE, 1, tp["kind"])
        r = control.subset(r, np.isin(r.seg.starts, change_starts(frame["sp"].to_numpy(float))))
        if not len(r):
            continue
        go = lambda **kw: control.closed_loop(tp["structure"], tp["params"], tp["kind"], cp["controller"], r, **kw)[0]
        kept = _hold_old_setpoint(r)
        end_ = r.seg.Y[:, -1]
        ok = np.isfinite(end_)
        a, b = go()[:, -1], control.closed_loop(tp["structure"], tp["params"], tp["kind"], cp["controller"], kept)[0][:, -1]
        with_.append((a - end_)[ok])
        without.append((b - end_)[ok])
        shift.append(np.abs(a - b)[ok])
        weeks.append(((loaded.grid[r.seg.starts] - start).days.to_numpy() // 7)[ok])
    if not with_:
        return {"split": "validation", "changes": 0, "caution": CAUTION}
    a, b, week, moved = (np.concatenate(x) for x in (with_, without, weeks, shift))
    rng, names = np.random.default_rng(reference.SEED), np.unique(week)
    groups = [np.flatnonzero(week == w) for w in names]
    ratio = []
    for _ in range(BOOTSTRAP):                               # whole weeks, all zones together
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        ratio.append(np.sqrt(np.mean(a[i] ** 2) / np.mean(b[i] ** 2)) - 1)
    lo, hi = np.percentile(ratio, [2.5, 97.5])
    rmse = lambda x: float(np.sqrt(np.mean(x ** 2)))
    return {"split": "validation", "zones": zones, "changes": int(len(a)), "weeks": int(len(names)), "hours_after": RESPONSE / 4,
            "twin_rmse_k": rmse(a), "twin_rmse_with_old_setpoint_k": rmse(b),
            "difference_pct": 100 * (rmse(a) / rmse(b) - 1), "difference_ci95_pct": [100 * float(lo), 100 * float(hi)],
            "mean_predicted_effect_k": float(moved.mean()),
            "verdict": "follows" if hi < 0 else "contradicts" if lo > 0 else "inconclusive", "caution": CAUTION}


def _hold_old_setpoint(r: control.Runs) -> control.Runs:
    return control.Runs(r.seg, np.repeat(r.sp[:, :1], r.sp.shape[1], axis=1), r.spw, r.Tr, r.mm, r.vc, r.mq)


def simulated(progress=None) -> dict[str, Any]:
    """The reference building with five different years of weather, people and sensor noise."""
    runs = []
    for i, seed in enumerate(SEEDS):
        runs.append(reference.run(seed))
        if progress:
            progress((i + 1) / (len(SEEDS) + 1), f"reference building {i + 1} of {len(SEEDS)}")
    each = lambda f: [round(float(f(r)), 4) for r in runs]
    spread = lambda f: {"mean": round(float(np.mean(each(f))), 4), "per_building": each(f)}
    return {"buildings": len(runs), "scenarios": sum(r["scenarios"] for r in runs), "horizon_h": runs[0]["horizon_h"],
            "energy_change_rmse_kwh": spread(lambda r: r["energy_change_rmse_kwh"]),
            "energy_change_rmse_if_no_effect_kwh": spread(lambda r: r["energy_change_rmse_if_no_effect_kwh"]),
            "ranking_right_share": spread(lambda r: r["ranking"]["right_share"]),
            "share_of_best_saving_reached": spread(lambda r: r["ranking"]["saving_of_twins_choice_kwh"] / r["ranking"]["saving_of_best_action_kwh"]),
            "baseline_temperature_rmse_k": spread(lambda r: r["baseline_temperature_rmse_k"]),
            "baseline_energy_rmse_kwh": spread(lambda r: r["baseline_energy_rmse_kwh"]),
            "baseline_energy_mean_kwh": spread(lambda r: r["baseline_energy_mean_kwh"]),
            "actions": {a: {k: spread(lambda r: r["actions"][a][k]) for k in
                            ("true_energy_change_kwh", "twin_energy_change_kwh", "energy_change_rmse_kwh",
                             "true_final_temperature_change_k", "twin_final_temperature_change_k",
                             "final_temperature_change_rmse_k", "final_temperature_change_rmse_if_no_effect_k")}
                        for a in reference.CANDIDATES},
            "note": runs[0]["note"]}


def run(body: Any, progress=None) -> dict[str, Any]:
    s = spec(body)
    pairing = check(s)
    if pairing is None:
        return {"building_id": s["building_id"], "reference": s["reference"], "scenario_accuracy": simulated(progress)}
    with db.connect() as conn:
        rows = {k: registry.get(conn, SERVICE, pairing[k]) for k in ("thermal", "control")}
    thermal, ctrl = rows["thermal"]["metrics"], rows["control"]["metrics"]
    if not thermal.get("test_scored_at"):
        raise ApiError("MODEL_NOT_READY", "The active twin has not been scored on the test split")
    return {"building_id": s["building_id"], "reference": s["reference"], "twin_model_id": pairing["thermal"],
            "model_versions": {k: r["version"] for k, r in rows.items()}, "test_scored_at": thermal["test_scored_at"],
            "test": stored_errors(thermal, ctrl, "test"), "validation": stored_errors(thermal, ctrl, "val"),
            "setpoint_changes": setpoint_changes(s["building_id"], pairing, registry.load(rows["thermal"]), registry.load(rows["control"]))}


def main() -> None:
    import argparse
    import json
    parser = argparse.ArgumentParser(description="Print one twin validation as JSON; stores nothing.")
    parser.add_argument("--building", required=True)
    parser.add_argument("--reference", default="MEASURED_TEST_SPLIT", choices=REFERENCES)
    args = parser.parse_args()
    print(json.dumps(run({"building_id": args.building, "reference": args.reference}), indent=2))


if __name__ == "__main__":
    main()

"""Forecasts and expected consumption from a registered model."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from bm_common import db
from bm_common.problems import ApiError
from forecasting import CONTRACT_VERSION, HVAC_CONTEXTS, SERVICE, STEP_MIN, features, intervals, registry
from forecasting.training import clip
from forecasting.data import LOOKAHEAD, LOOKBACK, building_info, load_frame

INTERVAL_LEVEL = intervals.LEVEL


def _model(conn, building_id: str, target: str, context_set: str | None, model_id: str | None):
    row = registry.get(conn, model_id) if model_id else registry.find(conn, building_id, target, context_set)
    bundle = registry.load(row)
    spec = bundle["spec"]
    if spec["building_id"] != building_id or spec["target"] != target:
        raise ApiError("VALIDATION_FAILED", f"model {row['model_id']} is for {spec['building_id']}/{spec['target']}")
    return row, bundle


def _provenance(row: dict[str, Any]) -> dict[str, Any]:
    return {"module": SERVICE, "model_id": row["model_id"], "model_version": row["version"],
            "dataset_id": row["dataset_id"], "generated_at": datetime.now(timezone.utc).isoformat(),
            "contract_version": CONTRACT_VERSION}


def _clipping_note(row: dict[str, Any]) -> list[dict[str, Any]]:
    if (row.get("metrics") or {}).get("target_nonnegative") is not True:
        return []
    return [{"field": "clipping", "value": 0, "unit": "kW",
             "reason": "the target cannot be negative, so predicted values (and interval bounds) are clipped at 0"}]


def _interval(bundle: dict[str, Any], h: int, fs: features.FeatureSet, issue: pd.Timestamp) -> tuple[float, float, str]:
    """Rolling interval from residuals already observed at the issue time, else the static one."""
    static = bundle["residual_q"][h]
    if "fit_end" not in bundle:  # models trained before rolling intervals existed
        return static[0], static[1], "static"
    have = fs.y.notna().to_numpy() & (fs.X.index + pd.Timedelta(minutes=h) <= issue)
    if not have.any():
        return static[0], static[1], "static"
    pred = pd.Series(bundle["models"][h].predict(fs.X.loc[have, bundle["columns"][h]]), index=fs.X.index[have])
    resid = (fs.y[have] - pred).reindex(fs.X.index[fs.X.index <= issue])
    lo, hi = intervals.rolling(resid, h, bundle["fit_end"])
    if pd.isna(lo.iloc[-1]) or pd.isna(hi.iloc[-1]):
        return static[0], static[1], "static"
    return float(lo.iloc[-1]), float(hi.iloc[-1]), "rolling"


def forecast(req: dict[str, Any]) -> dict[str, Any]:
    """req is checked by main._check_forecast_request; issue_time is a UTC pd.Timestamp there."""
    if req.get("zone_id"):
        raise ApiError("VALIDATION_FAILED", "zone-level forecasts are not supported yet; use zone_id null")
    building_id, target = req["building_id"], req["target"]
    issue = req["issue_time"].floor(f"{STEP_MIN}min")
    want_intervals = req.get("include_intervals") is not False
    with db.connect() as conn:
        info = building_info(conn, building_id, target)  # 404 / capability errors before model lookup
        row, bundle = _model(conn, building_id, target, req.get("context_set"), req.get("model_id"))
        spec = bundle["spec"]
        missing = [h for h in req["horizons_min"] if h not in bundle["models"]]
        if missing:
            raise ApiError("MODEL_NOT_READY", f"model {row['model_id']} was not trained for horizons {missing}")
        history = intervals.history_days(max(req["horizons_min"])) if want_intervals else pd.Timedelta(0)
        frame = load_frame(conn, building_id, (issue - history - LOOKBACK).to_pydatetime(),
                           (issue + LOOKAHEAD).to_pydatetime(), hvac=spec["context_set"] in HVAC_CONTEXTS)
    if issue not in frame.index or target not in frame or pd.isna(frame.at[issue, target]):
        raise ApiError("VALIDATION_FAILED", f"no '{target}' observation at issue_time {issue.isoformat()}")

    points, source, assumptions, methods = [], None, [], set()
    for h in req["horizons_min"]:
        fs = features.build(frame, target, h, spec["context_set"], info.timezone, info.holidays,
                            bundle.get("sequence_steps", 0))
        source, assumptions = fs.occupancy_source, fs.assumptions
        x = fs.X.loc[[issue], bundle["columns"][h]]
        raw = float(bundle["models"][h].predict(x)[0])
        value = float(clip(row, raw))
        p = {"horizon_min": h, "target_time": (issue + pd.Timedelta(minutes=h)).isoformat().replace("+00:00", "Z"),
             "value": round(value, 4), "lower": None, "upper": None}
        if want_intervals:
            lo, hi, method = _interval(bundle, h, fs, issue)
            methods.add(method)
            p["lower"], p["upper"] = round(float(clip(row, raw + lo)), 4), round(float(clip(row, raw + hi)), 4)
        points.append(p)
    notes = list(assumptions) + _clipping_note(row)
    if "rolling" in methods:
        notes.append({"field": "interval", "value": "rolling", "unit": None,
                      "reason": f"5-95% quantiles of this model's residuals over the {intervals.ROLLING_DAYS} days "
                                "before the issue time, using only targets already observed"})
    if "static" in methods:
        notes.append({"field": "interval", "value": "static", "unit": None,
                      "reason": "5-95% quantiles of validation-year residuals (too little recent history for a rolling "
                                "interval); static intervals covered less than 90% on the test year"})
    return {
        "building_id": building_id, "zone_id": None, "target": target, "unit": "kW",
        "issue_time": issue.isoformat().replace("+00:00", "Z"), "forecasts": points,
        "interval_level": INTERVAL_LEVEL if want_intervals else None,
        "context_set": spec["context_set"], "occupancy_source": source, "assumptions": notes,
        "provenance": _provenance(row),
    }


def expected_consumption(req: dict[str, Any]) -> dict[str, Any]:
    """Expected value at each 15-min step of a past window, each predicted 15 min ahead from
    its own context: what the model expected, for anomaly detection to compare against."""
    if req.get("zone_id"):
        raise ApiError("VALIDATION_FAILED", "zone-level expected consumption is not supported yet")
    building_id, target = req["building_id"], req["target"]
    start = req["window"]["start"].ceil(f"{STEP_MIN}min")
    end = req["window"]["end"]
    if end <= start or end - start > pd.Timedelta(days=31):
        raise ApiError("VALIDATION_FAILED", "window must be non-empty and at most 31 days",
                       errors=[{"field": "window", "message": "end after start, at most 31 days"}])
    with db.connect() as conn:
        info = building_info(conn, building_id, target)
        context_set = req.get("context_set")
        row, bundle = _model(conn, building_id, target, context_set, None)
        if context_set is None and bundle["spec"]["context_set"] in HVAC_CONTEXTS:
            # A model that knows the HVAC state would call wasteful heating or cooling expected.
            row, bundle = _model(conn, building_id, target, "ENERGY_WEATHER_KNOWN", None)
        if STEP_MIN not in bundle["models"]:
            raise ApiError("MODEL_NOT_READY", "expected consumption needs a model trained for the 15-min horizon")
        frame = load_frame(conn, building_id, (start - LOOKBACK).to_pydatetime(), (end + LOOKAHEAD).to_pydatetime(),
                           hvac=bundle["spec"]["context_set"] in HVAC_CONTEXTS)
    fs = features.build(frame, target, STEP_MIN, bundle["spec"]["context_set"], info.timezone, info.holidays,
                        bundle.get("sequence_steps", 0))
    issues = fs.X.index[(fs.X.index >= start - pd.Timedelta(minutes=STEP_MIN)) & (fs.X.index < end - pd.Timedelta(minutes=STEP_MIN))]
    pred = clip(row, bundle["models"][STEP_MIN].predict(fs.X.loc[issues, bundle["columns"][STEP_MIN]]))
    targets = issues + pd.Timedelta(minutes=STEP_MIN)
    return {
        "expected": {"point_type": target, "unit": "kW", "step_min": STEP_MIN,
                     "timestamps": [t.isoformat().replace("+00:00", "Z") for t in targets],
                     "values": [round(float(v), 4) for v in pred]},
        "residual_std": round(bundle["residual_std"][STEP_MIN], 6),
        "assumptions": list(fs.assumptions) + _clipping_note(row),
        "provenance": _provenance(row),
    }

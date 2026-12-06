"""Forecasts and expected consumption from a registered model."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from bm_common import db
from bm_common.problems import ApiError
from forecasting import CONTRACT_VERSION, SERVICE, STEP_MIN, features, registry
from forecasting.data import LOOKAHEAD, LOOKBACK, building_info, load_frame

INTERVAL_LEVEL = 0.9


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


def forecast(req: dict[str, Any]) -> dict[str, Any]:
    if req.get("zone_id"):
        raise ApiError("VALIDATION_FAILED", "zone-level forecasts are not supported yet; use zone_id null")
    building_id, target = req["building_id"], req["target"]
    issue = pd.Timestamp(req["issue_time"]).tz_convert("UTC").floor(f"{STEP_MIN}min")
    with db.connect() as conn:
        row, bundle = _model(conn, building_id, target, req.get("context_set"), req.get("model_id"))
        spec = bundle["spec"]
        missing = [h for h in req["horizons_min"] if h not in bundle["models"]]
        if missing:
            raise ApiError("MODEL_NOT_READY", f"model {row['model_id']} was not trained for horizons {missing}")
        info = building_info(conn, building_id, target)
        frame = load_frame(conn, building_id, (issue - LOOKBACK).to_pydatetime(), (issue + LOOKAHEAD).to_pydatetime())
    if issue not in frame.index or pd.isna(frame.at[issue, target] if target in frame else float("nan")):
        raise ApiError("VALIDATION_FAILED", f"no '{target}' observation at issue_time {issue.isoformat()}")

    points, source, assumptions = [], None, []
    for h in req["horizons_min"]:
        fs = features.build(frame, target, h, spec["context_set"], info.timezone, info.holidays)
        source, assumptions = fs.occupancy_source, fs.assumptions
        x = fs.X.loc[[issue], bundle["columns"][h]]
        value = float(bundle["models"][h].predict(x)[0])
        lo, hi = bundle["residual_q"][h]
        p = {"horizon_min": h, "target_time": (issue + pd.Timedelta(minutes=h)).isoformat().replace("+00:00", "Z"),
             "value": round(value, 4)}
        if req.get("include_intervals", True):
            p["lower"], p["upper"] = round(value + lo, 4), round(value + hi, 4)
        else:
            p["lower"] = p["upper"] = None
        points.append(p)
    return {
        "building_id": building_id, "zone_id": None, "target": target, "unit": "kW",
        "issue_time": issue.isoformat().replace("+00:00", "Z"), "forecasts": points,
        "interval_level": INTERVAL_LEVEL if req.get("include_intervals", True) else None,
        "context_set": spec["context_set"], "occupancy_source": source, "assumptions": assumptions,
        "provenance": _provenance(row),
    }


def expected_consumption(req: dict[str, Any]) -> dict[str, Any]:
    """Expected value at each 15-min step of a past window, each predicted 15 min ahead from
    its own context: what the model expected, for anomaly detection to compare against."""
    if req.get("zone_id"):
        raise ApiError("VALIDATION_FAILED", "zone-level expected consumption is not supported yet")
    building_id, target = req["building_id"], req["target"]
    start = pd.Timestamp(req["window"]["start"]).tz_convert("UTC").ceil(f"{STEP_MIN}min")
    end = pd.Timestamp(req["window"]["end"]).tz_convert("UTC")
    if end <= start or end - start > pd.Timedelta(days=31):
        raise ApiError("VALIDATION_FAILED", "window must be non-empty and at most 31 days")
    with db.connect() as conn:
        row, bundle = _model(conn, building_id, target, req.get("context_set"), None)
        if STEP_MIN not in bundle["models"]:
            raise ApiError("MODEL_NOT_READY", "expected consumption needs a model trained for the 15-min horizon")
        info = building_info(conn, building_id, target)
        frame = load_frame(conn, building_id, (start - LOOKBACK).to_pydatetime(), (end + LOOKAHEAD).to_pydatetime())
    fs = features.build(frame, target, STEP_MIN, bundle["spec"]["context_set"], info.timezone, info.holidays)
    issues = fs.X.index[(fs.X.index >= start - pd.Timedelta(minutes=STEP_MIN)) & (fs.X.index < end - pd.Timedelta(minutes=STEP_MIN))]
    pred = bundle["models"][STEP_MIN].predict(fs.X.loc[issues, bundle["columns"][STEP_MIN]])
    targets = issues + pd.Timedelta(minutes=STEP_MIN)
    return {
        "expected": {"point_type": target, "unit": "kW", "step_min": STEP_MIN,
                     "timestamps": [t.isoformat().replace("+00:00", "Z") for t in targets],
                     "values": [round(float(v), 4) for v in pred]},
        "residual_std": round(bundle["residual_std"][STEP_MIN], 6),
        "assumptions": fs.assumptions,
        "provenance": _provenance(row),
    }

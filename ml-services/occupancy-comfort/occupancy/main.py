"""FastAPI app: contracts/openapi/occupancy-comfort.v1.yaml.

    uvicorn occupancy.main:app --port 8102
"""

from __future__ import annotations

from typing import Any

from fastapi import Body, Depends, Query
from fastapi.responses import JSONResponse

from bm_common import db, registry, validation
from bm_common.auth import require_scopes
from bm_common.jobs import enqueue
from bm_common.problems import ApiError
from bm_common.service import create_app
from occupancy import CONTRACT_VERSION, EVALUATE_JOB, HORIZONS, SERVICE, TRAIN_JOB, VERSION
from occupancy import comfort, predict, scoring_guard, training

app = create_app(SERVICE, VERSION, CONTRACT_VERSION, required_capabilities=["zone_air_temperature"],
                 optional_capabilities=["occupancy_measured", "occupancy_presence", "indoor_humidity", "co2",
                                        "wifi_connected_devices", "outdoor_temperature"])
OCCUPANCY = Depends(require_scopes("occupancy:read"))
COMFORT = Depends(require_scopes("comfort:evaluate"))
TRAIN = Depends(require_scopes("ml:train"))
MAX_ITEMS = 20000
ITEM_NUMBERS = {  # field: (low, high, nullable)
    "air_temperature_degc": (-50, 60, False), "mean_radiant_temperature_degc": (-50, 80, True),
    "relative_humidity_pct": (0, 100, True), "air_velocity_mps": (0, 5, True), "metabolic_rate_met": (0.1, 10, True),
    "clothing_clo": (0, 4, True), "occupancy_count": (0, None, True), "outdoor_temperature_degc": (-60, 60, True),
}


def _object(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ApiError("VALIDATION_FAILED", "Request body must be a JSON object")
    return body


@app.post("/v1/occupancy/predict", tags=["occupancy"], dependencies=[OCCUPANCY])
def predict_occupancy(body: Any = Body(...)):
    body, issue, errors = _forecast_request(body)
    validation.raise_if(errors)
    return predict.predict_occupancy({**body, "issue_time": issue})


def _forecast_request(body: Any) -> tuple[dict[str, Any], Any, validation.Errors]:
    """The fields that occupancy and comfort forecasts share, and the errors found in them."""
    body = _object(body)
    errors: validation.Errors = []
    if not isinstance(body.get("building_id"), str) or not body["building_id"]:
        errors.append({"field": "building_id", "message": "required string"})
    validation.str_list(body.get("zone_ids"), "zone_ids", errors, max_items=200)
    issue = validation.utc_time(body.get("issue_time"), "issue_time", errors)
    validation.int_list(body.get("horizons_min"), "horizons_min", HORIZONS, errors)
    return body, issue, errors


@app.post("/v1/comfort/forecast", tags=["comfort"], dependencies=[COMFORT])
def forecast_comfort(body: Any = Body(...)):
    body, issue, errors = _forecast_request(body)
    standard = body.get("standard")
    if standard is not None and (not isinstance(standard, str) or standard not in comfort.STANDARDS):
        errors.append({"field": "standard", "message": f"one of {list(comfort.STANDARDS)}"})
    for key in ("air_velocity_mps", "metabolic_rate_met", "clothing_clo"):
        low, high, _ = ITEM_NUMBERS[key]
        validation.number(body.get(key), key, errors, low=low, high=high, nullable=True)
    validation.raise_if(errors)
    return predict.forecast_comfort({**body, "issue_time": issue})


@app.post("/v1/comfort/evaluate", tags=["comfort"], dependencies=[COMFORT])
def evaluate_comfort(body: Any = Body(...)):
    body = _object(body)
    errors: validation.Errors = []
    items = body.get("items")
    standard = body.get("standard", "ISO7730_PMV")
    if standard is None:
        standard = "ISO7730_PMV"
    if not isinstance(standard, str) or standard not in comfort.STANDARDS:
        errors.append({"field": "standard", "message": f"one of {list(comfort.STANDARDS)}"})
    if body.get("dataset_id") is not None and (not isinstance(body["dataset_id"], str) or not body["dataset_id"]):
        errors.append({"field": "dataset_id", "message": "string or null"})
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS:
        errors.append({"field": "items", "message": f"list of 1 to {MAX_ITEMS} items"})
        items = []
    for i, item in enumerate(items):
        if len(errors) >= 50:
            break
        if not isinstance(item, dict):
            errors.append({"field": f"items[{i}]", "message": "must be an object"})
            continue
        if not isinstance(item.get("ref"), str):
            errors.append({"field": f"items[{i}].ref", "message": "required string"})
        for key, (low, high, nullable) in ITEM_NUMBERS.items():
            validation.number(item.get(key), f"items[{i}].{key}", errors, low=low, high=high, nullable=nullable)
        if standard == "ADAPTIVE_EN16798" and item.get("outdoor_temperature_degc") is None:
            errors.append({"field": f"items[{i}].outdoor_temperature_degc", "message": "required for ADAPTIVE_EN16798"})
    validation.raise_if(errors)
    return predict.evaluate_comfort({**body, "standard": standard})


@app.get("/v1/comfort/constraints", tags=["comfort"], dependencies=[COMFORT])
def comfort_constraints(zone_id: str = Query(..., min_length=1), occupancy_count: float | None = Query(None, ge=0),
                        time: str | None = Query(None)):
    errors: validation.Errors = []
    at = validation.utc_time(time, "time", errors, required=False)
    validation.number(occupancy_count, "occupancy_count", errors, low=0, nullable=True)
    validation.raise_if(errors)
    return predict.comfort_constraints(zone_id, occupancy_count, at)


@app.get("/v1/comfort/zones/{zone_id}/score", tags=["comfort"], dependencies=[COMFORT])
def zone_score(zone_id: str, start: str | None = Query(None), end: str | None = Query(None)):
    errors: validation.Errors = []
    s, e = validation.utc_time(start, "start", errors), validation.utc_time(end, "end", errors)
    if s is not None and e is not None and not (s < e and (e - s).days <= predict.MAX_SCORE_DAYS):
        errors.append({"field": "end", "message": f"after start, window at most {predict.MAX_SCORE_DAYS} days"})
    validation.raise_if(errors)
    return predict.zone_score(zone_id, s, e)


@app.get("/v1/models", tags=["models"], dependencies=[Depends(require_scopes())])
def list_models(building_id: str | None = Query(None), status: str | None = Query(None)):
    with db.connect() as conn:
        return {"models": registry.list_models(conn, SERVICE, building_id, status)}


@app.post("/v1/models/train", tags=["models"], status_code=202, dependencies=[TRAIN])
def train_model(body: Any = Body(...)):
    body = _object(body)
    if not isinstance(body.get("dataset_id"), str) or not body["dataset_id"]:
        raise ApiError("VALIDATION_FAILED", "dataset_id is required", errors=[{"field": "dataset_id", "message": "required"}])
    training.spec(body)  # validate before queueing
    with db.connect() as conn:
        job_id = enqueue(conn, TRAIN_JOB, body, SERVICE)
    return JSONResponse({"job_id": job_id, "status": "QUEUED"}, status_code=202, headers={"Location": f"/v1/jobs/{job_id}"})


@app.post("/v1/models/{model_id}/activate", tags=["models"], dependencies=[TRAIN])
def activate(model_id: str):
    with db.connect() as conn:
        row = registry.get(conn, SERVICE, model_id)
        return registry.activate(conn, SERVICE, model_id, same_kind=(row["metrics"] or {}).get("kind"), per_kind=True)


@app.post("/v1/evaluate", tags=["models"], status_code=202, dependencies=[TRAIN])
def evaluate(body: Any = Body(...)):
    body = _object(body)
    ids, split = body.get("model_ids"), body.get("split", scoring_guard.DEFAULT_SPLIT)
    name = training.check_evaluate(ids, split)
    with db.connect() as conn:
        for model_id in ids:
            registry.get(conn, SERVICE, model_id)
        scoring_guard.check(conn, ids, name)
        job_id = enqueue(conn, EVALUATE_JOB, {"model_ids": ids, "split": split}, SERVICE)
    return JSONResponse({"job_id": job_id, "status": "QUEUED"}, status_code=202, headers={"Location": f"/v1/jobs/{job_id}"})


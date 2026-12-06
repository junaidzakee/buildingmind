"""FastAPI app: contracts/openapi/forecasting.v1.yaml.

    uvicorn forecasting.main:app --port 8101
"""

from __future__ import annotations

from typing import Any

from fastapi import Body, Depends, Query
from fastapi.responses import JSONResponse

from bm_common import db
from bm_common.auth import require_scopes
from bm_common.jobs import enqueue
from bm_common.problems import ApiError
from bm_common.service import create_app
from forecasting import CONTEXT_SETS, CONTRACT_VERSION, EVALUATE_JOB, HORIZONS, SERVICE, TARGETS, TRAIN_JOB, VERSION
from forecasting import predict, registry, training, validation

app = create_app(SERVICE, VERSION, CONTRACT_VERSION, required_capabilities=["electric_power_total"],
                 optional_capabilities=["electric_power_gross", "outdoor_temperature", "solar_irradiance",
                                        "outdoor_humidity", "occupancy_presence", "occupancy_measured",
                                        "occupancy_synthetic", "holidays"])
READ = Depends(require_scopes("forecast:read"))
TRAIN = Depends(require_scopes("ml:train"))


def _check_forecast_request(body: Any, window: bool) -> dict[str, Any]:
    """Validates a forecast / expected-consumption body; returns it with times as UTC Timestamps."""
    if not isinstance(body, dict):
        raise ApiError("VALIDATION_FAILED", "Request body must be a JSON object")
    errors: validation.Errors = []
    req = dict(body)
    if not isinstance(body.get("building_id"), str) or not body["building_id"]:
        errors.append({"field": "building_id", "message": "required string"})
    if not isinstance(body.get("target"), str) or body["target"] not in TARGETS:
        errors.append({"field": "target", "message": f"one of {list(TARGETS)}"})
    if body.get("context_set") is not None and (not isinstance(body["context_set"], str) or body["context_set"] not in CONTEXT_SETS):
        errors.append({"field": "context_set", "message": f"null or one of {list(CONTEXT_SETS)}"})
    validation.optional(body, "zone_id", str, errors)
    if window:
        w = body.get("window")
        if not isinstance(w, dict):
            errors.append({"field": "window", "message": "object with start and end"})
        else:
            req["window"] = {"start": validation.utc_time(w.get("start"), "window.start", errors),
                             "end": validation.utc_time(w.get("end"), "window.end", errors)}
    else:
        req["issue_time"] = validation.utc_time(body.get("issue_time"), "issue_time", errors)
        validation.int_list(body.get("horizons_min"), "horizons_min", HORIZONS, errors)
        validation.optional(body, "include_intervals", bool, errors)
        validation.optional(body, "model_id", str, errors)
    validation.raise_if(errors)
    return req


@app.post("/v1/forecasts", tags=["forecasting"], dependencies=[READ])
def create_forecast(body: Any = Body(...)):
    return predict.forecast(_check_forecast_request(body, window=False))


@app.post("/v1/expected-consumption", tags=["forecasting"], dependencies=[READ])
def expected_consumption(body: Any = Body(...)):
    return predict.expected_consumption(_check_forecast_request(body, window=True))


@app.get("/v1/models", tags=["models"], dependencies=[Depends(require_scopes())])
def list_models(building_id: str | None = Query(None), status: str | None = Query(None)):
    with db.connect() as conn:
        return {"models": registry.list_models(conn, building_id, status)}


@app.post("/v1/models/train", tags=["models"], status_code=202, dependencies=[TRAIN])
def train_model(body: Any = Body(...)):
    if not isinstance(body, dict) or not isinstance(body.get("dataset_id"), str) or not body["dataset_id"]:
        raise ApiError("VALIDATION_FAILED", "dataset_id is required", errors=[{"field": "dataset_id", "message": "required"}])
    training._spec(body)  # validate before queueing
    with db.connect() as conn:
        job_id = enqueue(conn, TRAIN_JOB, body, SERVICE)
    return JSONResponse({"job_id": job_id, "status": "QUEUED"}, status_code=202, headers={"Location": f"/v1/jobs/{job_id}"})


@app.post("/v1/models/{model_id}/activate", tags=["models"], dependencies=[TRAIN])
def activate(model_id: str):
    with db.connect() as conn:
        return registry.activate(conn, model_id)


@app.post("/v1/evaluate", tags=["models"], status_code=202, dependencies=[TRAIN])
def evaluate(body: Any = Body(...)):
    if not isinstance(body, dict):
        raise ApiError("VALIDATION_FAILED", "Request body must be a JSON object")
    ids, split = body.get("model_ids"), body.get("split", "test")
    training.check_evaluate(ids, split)
    with db.connect() as conn:
        for model_id in ids:
            registry.get(conn, model_id)
        job_id = enqueue(conn, EVALUATE_JOB, {"model_ids": ids, "split": split}, SERVICE)
    return JSONResponse({"job_id": job_id, "status": "QUEUED"}, status_code=202, headers={"Location": f"/v1/jobs/{job_id}"})

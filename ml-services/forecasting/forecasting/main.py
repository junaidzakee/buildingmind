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
from forecasting import predict, registry, training

app = create_app(SERVICE, VERSION, CONTRACT_VERSION, required_capabilities=["electric_power_total"],
                 optional_capabilities=["electric_power_gross", "outdoor_temperature", "solar_irradiance",
                                        "outdoor_humidity", "occupancy_presence", "occupancy_measured",
                                        "occupancy_synthetic", "holidays"])
READ = Depends(require_scopes("forecast:read"))
TRAIN = Depends(require_scopes("ml:train"))


def _check_forecast_request(body: dict[str, Any], window: bool) -> None:
    errors = []
    if not isinstance(body.get("building_id"), str):
        errors.append({"field": "building_id", "message": "required"})
    if body.get("target") not in TARGETS:
        errors.append({"field": "target", "message": f"one of {list(TARGETS)}"})
    if body.get("context_set") not in (None, *CONTEXT_SETS):
        errors.append({"field": "context_set", "message": f"null or one of {list(CONTEXT_SETS)}"})
    if window:
        w = body.get("window") or {}
        if not w.get("start") or not w.get("end"):
            errors.append({"field": "window", "message": "start and end required"})
    else:
        if not body.get("issue_time"):
            errors.append({"field": "issue_time", "message": "required"})
        hs = body.get("horizons_min")
        if not isinstance(hs, list) or not hs or any(h not in HORIZONS for h in hs):
            errors.append({"field": "horizons_min", "message": f"non-empty subset of {list(HORIZONS)}"})
    if errors:
        raise ApiError("VALIDATION_FAILED", "Invalid request", errors=errors)


@app.post("/v1/forecasts", tags=["forecasting"], dependencies=[READ])
def create_forecast(body: dict[str, Any] = Body(...)):
    _check_forecast_request(body, window=False)
    return predict.forecast(body)


@app.post("/v1/expected-consumption", tags=["forecasting"], dependencies=[READ])
def expected_consumption(body: dict[str, Any] = Body(...)):
    _check_forecast_request(body, window=True)
    return predict.expected_consumption(body)


@app.get("/v1/models", tags=["models"], dependencies=[Depends(require_scopes())])
def list_models(building_id: str | None = Query(None), status: str | None = Query(None)):
    with db.connect() as conn:
        return {"models": registry.list_models(conn, building_id, status)}


@app.post("/v1/models/train", tags=["models"], status_code=202, dependencies=[TRAIN])
def train_model(body: dict[str, Any] = Body(...)):
    if not body.get("dataset_id"):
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
def evaluate(body: dict[str, Any] = Body(...)):
    ids = body.get("model_ids")
    if not isinstance(ids, list) or not ids:
        raise ApiError("VALIDATION_FAILED", "model_ids must be a non-empty list")
    with db.connect() as conn:
        for model_id in ids:
            registry.get(conn, model_id)
        job_id = enqueue(conn, EVALUATE_JOB, {"model_ids": ids, "split": body.get("split", "test")}, SERVICE)
    return JSONResponse({"job_id": job_id, "status": "QUEUED"}, status_code=202, headers={"Location": f"/v1/jobs/{job_id}"})

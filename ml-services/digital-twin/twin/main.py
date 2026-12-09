"""FastAPI app: contracts/openapi/digital-twin.v1.yaml.

    uvicorn twin.main:app --port 8104

Milestone 1 serves the service envelope and the model lifecycle (train, list, activate,
evaluate). The twin endpoints (state, scenarios, batch, validate) arrive with the scenario
engine (milestones 3-5) and are not routed yet.
"""

from __future__ import annotations

from typing import Any

from fastapi import Body, Depends, Query
from fastapi.responses import JSONResponse

from bm_common import db, registry
from bm_common.auth import require_scopes
from bm_common.jobs import enqueue
from bm_common.problems import ApiError
from bm_common.service import create_app
from twin import CONTRACT_VERSION, EVALUATE_JOB, SERVICE, TRAIN_JOB, VERSION, training
from twin.data import building_info

app = create_app(SERVICE, VERSION, CONTRACT_VERSION, required_capabilities=["zone_air_temperature", "outdoor_temperature"],
                 optional_capabilities=["solar_irradiance", "valve_position", "heating_valve_position",
                                        "cooling_valve_position", "zone_setpoint", "hvac_power"])
TRAIN = Depends(require_scopes("ml:train"))


def _object(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ApiError("VALIDATION_FAILED", "Request body must be a JSON object")
    return body


def _accepted(job_id: str) -> JSONResponse:
    return JSONResponse({"job_id": job_id, "status": "QUEUED"}, status_code=202, headers={"Location": f"/v1/jobs/{job_id}"})


@app.get("/v1/models", tags=["models"], dependencies=[Depends(require_scopes())])
def list_models(building_id: str | None = Query(None), status: str | None = Query(None)):
    with db.connect() as conn:
        return {"models": registry.list_models(conn, SERVICE, building_id, status)}


@app.post("/v1/models/train", tags=["models"], status_code=202, dependencies=[TRAIN])
def train_model(body: Any = Body(...)):
    body = _object(body)
    if not isinstance(body.get("dataset_id"), str) or not body["dataset_id"]:
        raise ApiError("VALIDATION_FAILED", "dataset_id is required", errors=[{"field": "dataset_id", "message": "required"}])
    s = training.spec(body)
    with db.connect() as conn:
        building_info(conn, s["building_id"])   # unknown building or missing capability fails now, not in the worker
        job_id = enqueue(conn, TRAIN_JOB, body, SERVICE)
    return _accepted(job_id)


@app.post("/v1/models/{model_id}/activate", tags=["models"], dependencies=[TRAIN])
def activate(model_id: str):
    with db.connect() as conn:
        row = registry.get(conn, SERVICE, model_id)
        if (row["metrics"] or {}).get("kind") != training.KIND:
            raise ApiError("CONFLICT", f"Model {model_id} is not a thermal twin model")
        return registry.activate(conn, SERVICE, model_id)


@app.post("/v1/evaluate", tags=["models"], status_code=202, dependencies=[TRAIN])
def evaluate(body: Any = Body(...)):
    body = _object(body)
    ids, split = body.get("model_ids"), body.get("split", "test")
    name = training.check_evaluate(ids, split)
    with db.connect() as conn:
        for model_id in ids:
            row = registry.get(conn, SERVICE, model_id)
            if name == "test" and (row["metrics"] or {}).get("test_scored_at"):
                raise ApiError("CONFLICT", f"Model {model_id} was already scored on test; the test split is scored once")
        job_id = enqueue(conn, EVALUATE_JOB, {"model_ids": ids, "split": split}, SERVICE)
    return _accepted(job_id)

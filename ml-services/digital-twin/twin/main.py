"""FastAPI app: contracts/openapi/digital-twin.v1.yaml.

    uvicorn twin.main:app --port 8104

The model lifecycle (train, list, activate, evaluate) for thermal models (algorithm 'rc') and controller/power
models (algorithm 'pi'); the building state (twin.state); what-if scenarios, single and batch
(twin.scenario_service); and validation (twin.validate). Batches over 200 candidates and validation are jobs
of twin.worker.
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
from twin import (BATCH_JOB, CONTRACT_VERSION, EVALUATE_JOB, SERVICE, TRAIN_JOB, VALIDATE_JOB, VERSION, scenario_service,
                  state, training, validate)
from twin.data import building_info

app = create_app(SERVICE, VERSION, CONTRACT_VERSION, required_capabilities=["zone_air_temperature", "outdoor_temperature"],
                 optional_capabilities=["solar_irradiance", "valve_position", "heating_valve_position",
                                        "cooling_valve_position", "zone_setpoint", "hvac_power", "indoor_humidity", "co2", "lighting_power",
                                        "occupancy_measured", "occupancy_presence", "window_state", "blind_position"])
TRAIN = Depends(require_scopes("ml:train"))
READ = Depends(require_scopes("twin:read"))
SIMULATE = Depends(require_scopes("twin:simulate"))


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
        return training.activate(conn, model_id)


@app.post("/v1/evaluate", tags=["models"], status_code=202, dependencies=[TRAIN])
def evaluate(body: Any = Body(...)):
    body = _object(body)
    ids, split = body.get("model_ids"), body.get("split", "test")
    name = training.check_evaluate(ids, split)
    with db.connect() as conn:
        for model_id in ids:
            row = registry.get(conn, SERVICE, model_id)
            training.check_evaluable(row)        # unapproved research protocol: 403 before anything is queued
            if name == "test" and (row["metrics"] or {}).get("test_scored_at"):
                raise ApiError("CONFLICT", f"Model {model_id} was already scored on test; the test split is scored once")
        job_id = enqueue(conn, EVALUATE_JOB, {"model_ids": ids, "split": split}, SERVICE)
    return _accepted(job_id)


@app.get("/v1/twin/state", tags=["state"], dependencies=[READ])
def building_state(building_id: str = Query(..., min_length=1), at: str | None = Query(None)):
    errors: validation.Errors = []
    when = validation.utc_time(at, "at", errors, required=False)
    validation.raise_if(errors)
    with db.connect() as conn:
        return state.building_state(conn, building_id, when)


@app.post("/v1/twin/scenarios", tags=["scenarios"])
def run_scenario(body: Any = Body(...), claims: dict = SIMULATE):
    return scenario_service.run_scenario(body, _caller(claims))


@app.post("/v1/twin/scenarios:batch", tags=["scenarios"])
def run_scenario_batch(body: Any = Body(...), claims: dict = SIMULATE):
    raws, _ = scenario_service.parse_batch(body)
    if len(raws) <= scenario_service.MAX_SYNC_CANDIDATES:
        return scenario_service.run_batch(body, _caller(claims))
    with db.connect() as conn:
        scenario_service.active_pairing(conn, raws[0]["building_id"])    # no twin: refused now, not in the worker
        job_id = enqueue(conn, BATCH_JOB, {"request": body, "requested_by": _caller(claims)}, SERVICE)
    return _accepted(job_id)


@app.get("/v1/twin/scenarios/{scenario_id}", tags=["scenarios"], dependencies=[READ])
def get_scenario(scenario_id: str):
    return scenario_service.get_scenario(scenario_id)


@app.post("/v1/twin/validate", tags=["models"], status_code=202, dependencies=[TRAIN])
def validate_twin(body: Any = Body(...)):
    validate.check(validate.spec(body))
    with db.connect() as conn:
        job_id = enqueue(conn, VALIDATE_JOB, body, SERVICE)
    return _accepted(job_id)


def _caller(claims: dict[str, Any]) -> str | None:
    """The calling service's client id, stored with the scenario."""
    return claims.get("azp") or claims.get("client_id")

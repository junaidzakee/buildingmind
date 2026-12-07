"""FastAPI app: contracts/openapi/anomaly-detection.v1.yaml.

    uvicorn anomaly.main:app --port 8103
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import Body, Depends, Header, Query
from fastapi.responses import JSONResponse

from anomaly import CONTRACT_VERSION, DETECT_JOB, EVALUATE_JOB, SERVICE, TRAIN_JOB, VERSION
from anomaly import detect, training
from anomaly.data import building_info
from bm_common import db, registry, validation
from bm_common.auth import require_scopes
from bm_common.jobs import enqueue
from bm_common.problems import ApiError
from bm_common.service import create_app

app = create_app(SERVICE, VERSION, CONTRACT_VERSION, required_capabilities=["electric_power_total"],
                 optional_capabilities=["occupancy_count", "occupancy_presence", "outdoor_temperature", "hvac_power",
                                        "heating_power", "cooling_power", "zone_air_temperature", "valve_position"])
READ = Depends(require_scopes("anomaly:read"))
WRITE = Depends(require_scopes("anomaly:write"))
TRAIN = Depends(require_scopes("ml:train"))
STATUSES = ("OPEN", "ACKNOWLEDGED", "RESOLVED", "FALSE_POSITIVE")
PATCH_STATUSES = ("ACKNOWLEDGED", "RESOLVED", "FALSE_POSITIVE")


def _object(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ApiError("VALIDATION_FAILED", "Request body must be a JSON object")
    return body


def _accepted(job_id: str) -> JSONResponse:
    return JSONResponse({"job_id": job_id, "status": "QUEUED"}, status_code=202, headers={"Location": f"/v1/jobs/{job_id}"})


@app.post("/v1/anomalies/detect", tags=["anomalies"], dependencies=[WRITE])
def detect_anomalies(body: Any = Body(...), traceparent: str | None = Header(None)):
    req = detect.check_request(body)
    if req["window"]["end"] - req["window"]["start"] <= pd.Timedelta(days=detect.SYNC_DAYS):
        return detect.detect(req, traceparent)
    with db.connect() as conn:  # fail fast on an unknown building, no meters or a missing model
        building_info(conn, req["building_id"], need_split=False)
        detect.pick_model(conn, req["building_id"], req["detector"], req["context_aware"])
        payload = {**req, "window": {"start": detect._iso(req["window"]["start"]), "end": detect._iso(req["window"]["end"])},
                   "traceparent": traceparent}
        job_id = enqueue(conn, DETECT_JOB, payload, SERVICE)
    return _accepted(job_id)


@app.get("/v1/anomalies", tags=["anomalies"], dependencies=[READ])
def list_anomalies(building_id: str = Query(..., min_length=1), since: str | None = Query(None),
                   status: str | None = Query(None), zone_id: str | None = Query(None, min_length=1),
                   limit: int = Query(100, ge=1, le=500)):
    errors: validation.Errors = []
    at = validation.utc_time(since, "since", errors, required=False)
    if status is not None and status not in STATUSES:
        errors.append({"field": "status", "message": f"one of {list(STATUSES)}"})
    validation.raise_if(errors)
    return detect.list_events(building_id, at, status, zone_id, limit)


@app.get("/v1/anomalies/{anomaly_id}", tags=["anomalies"], dependencies=[READ])
def get_anomaly(anomaly_id: str):
    return detect.get_event(anomaly_id)


@app.patch("/v1/anomalies/{anomaly_id}", tags=["anomalies"], dependencies=[WRITE])
def update_anomaly(anomaly_id: str, body: Any = Body(...)):
    body = _object(body)
    errors: validation.Errors = []
    status, note = body.get("status"), body.get("note")
    if status not in PATCH_STATUSES:
        errors.append({"field": "status", "message": f"one of {list(PATCH_STATUSES)}"})
    if note is not None and (not isinstance(note, str) or len(note) > 2000):
        errors.append({"field": "note", "message": "string of at most 2000 characters"})
    validation.raise_if(errors)
    return detect.update_status(anomaly_id, status, note)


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
    return _accepted(job_id)


@app.post("/v1/models/{model_id}/activate", tags=["models"], dependencies=[TRAIN])
def activate(model_id: str):
    with db.connect() as conn:
        row = registry.get(conn, SERVICE, model_id)
        kind = (row["metrics"] or {}).get("kind")
        if kind != training.KIND:
            raise ApiError("CONFLICT", f"Model {model_id} is a {kind} model and cannot serve detection")
        return registry.activate(conn, SERVICE, model_id, same_kind=kind)


@app.post("/v1/evaluate", tags=["models"], status_code=202, dependencies=[TRAIN])
def evaluate(body: Any = Body(...)):
    body = _object(body)
    ids, split = body.get("model_ids"), body.get("split", "test")
    training.check_evaluate(ids, split)
    with db.connect() as conn:
        for model_id in ids:
            registry.get(conn, SERVICE, model_id)
        job_id = enqueue(conn, EVALUATE_JOB, {"model_ids": ids, "split": split}, SERVICE)
    return _accepted(job_id)

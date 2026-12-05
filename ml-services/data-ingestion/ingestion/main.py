"""FastAPI app: contracts/openapi/data-ingestion.v1.yaml.

    uvicorn ingestion.main:app --port 8100
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import Body, Depends, Request
from fastapi.responses import JSONResponse

from bm_common import db
from bm_common.auth import require_scopes
from bm_common.problems import ApiError
from bm_common.service import create_app
from ingestion import CONTRACT_VERSION, INGESTION_JOB, SERVICE, VERSION
from ingestion import mapping as mapping_mod
from ingestion.adapters import ADAPTERS

app = create_app(SERVICE, VERSION, CONTRACT_VERSION)
INGEST = Depends(require_scopes("ingest:run"))


def _mapping_from(body: dict[str, Any]) -> dict[str, Any]:
    if ("mapping_ref" in body) == ("mapping" in body):
        raise ApiError("VALIDATION_FAILED", "Give exactly one of mapping_ref or mapping")
    if "mapping" in body:
        if not isinstance(body["mapping"], dict):
            raise ApiError("VALIDATION_FAILED", "mapping must be an object")
        return body["mapping"]
    try:
        return mapping_mod.load_mapping_file(str(body["mapping_ref"]))
    except (OSError, ValueError) as exc:
        raise ApiError("VALIDATION_FAILED", f"Cannot read mapping_ref: {exc}") from exc


@app.get("/v1/adapters", tags=["ingestion"], dependencies=[INGEST])
def list_adapters():
    return {"adapters": [a.describe() for a in ADAPTERS.values()]}


@app.post("/v1/mappings:validate", tags=["ingestion"], dependencies=[INGEST])
def validate_mapping(body: dict[str, Any] = Body(...)):
    return mapping_mod.validate(_mapping_from(body)).as_dict()


@app.post("/v1/ingestions", tags=["ingestion"], status_code=202, dependencies=[INGEST])
def start_ingestion(request: Request, body: dict[str, Any] = Body(...)):
    """Direct use (scripts, other tools): stores nothing but the job; the backend path is
    POST /api/v1/datasets/{id}/ingest, which also checks roles and audit-logs the request."""
    dataset_id = body.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ApiError("VALIDATION_FAILED", "dataset_id is required", errors=[{"field": "dataset_id", "message": "required"}])
    mapping = _mapping_from(body)
    if mapping.get("dataset", {}).get("id") != dataset_id:
        raise ApiError("VALIDATION_FAILED", "mapping dataset.id must equal dataset_id")
    check = mapping_mod.validate(mapping)
    if not check.valid:
        raise ApiError("VALIDATION_FAILED", "Mapping is invalid",
                       errors=[{"field": e["path"], "message": e["message"]} for e in check.errors])
    job_id = str(uuid.uuid4())
    with db.connect() as conn:
        exists = conn.execute("SELECT status FROM core.dataset WHERE id = %s FOR UPDATE", (dataset_id,)).fetchone()
        if exists is None:
            raise ApiError("NOT_FOUND", f"Dataset '{dataset_id}' is not registered; register it through the backend")
        open_job = conn.execute("""SELECT 1 FROM ops.job WHERE job_type = %s AND status IN ('QUEUED','RUNNING')
                                    AND payload ->> 'dataset_id' = %s""", (INGESTION_JOB, dataset_id)).fetchone()
        if open_job:
            raise ApiError("CONFLICT", f"An ingestion job for '{dataset_id}' is already queued or running")
        current = conn.execute("SELECT mapping FROM core.dataset_mapping WHERE dataset_id = %s",
                               (dataset_id,)).fetchone()
        if current is None or current["mapping"] != mapping:
            raise ApiError("CONFLICT", "Store this mapping through the backend first "
                                       "(PUT /api/v1/datasets/{id}/mapping); ingestion runs the stored mapping")
        conn.execute("""INSERT INTO ops.job (id, job_type, payload, created_by)
                        VALUES (%s, %s, jsonb_build_object('dataset_id', %s::text), 'data-ingestion')""",
                     (job_id, INGESTION_JOB, dataset_id))
    return JSONResponse({"job_id": job_id, "status": "QUEUED"}, status_code=202,
                        headers={"Location": f"/v1/jobs/{job_id}"})


@app.get("/v1/datasets/{dataset_id}/capabilities", tags=["ingestion"], dependencies=[INGEST])
def capabilities(dataset_id: str):
    with db.connect() as conn:
        if conn.execute("SELECT 1 FROM core.dataset WHERE id = %s", (dataset_id,)).fetchone() is None:
            raise ApiError("NOT_FOUND", f"Dataset '{dataset_id}' not found")
        rows = conn.execute("""SELECT capability, status, note FROM core.dataset_capability
                               WHERE dataset_id = %s ORDER BY capability""", (dataset_id,)).fetchall()
    return {"dataset_id": dataset_id, "capabilities": rows}

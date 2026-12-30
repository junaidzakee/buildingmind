"""FastAPI app: contracts/openapi/optimization.v1.yaml.

    uvicorn optimization.main:app --port 8105
"""

from __future__ import annotations

from typing import Any

from fastapi import Body, Depends
from fastapi.responses import JSONResponse

from bm_common import db
from bm_common.auth import require_scopes
from bm_common.jobs import enqueue
from bm_common.service import create_app
from optimization import CONTRACT_VERSION, SERVICE, SWEEP_JOB, VERSION, service

app = create_app(SERVICE, VERSION, CONTRACT_VERSION, required_capabilities=["hvac_power", "zone_air_temperature"])
RUN = Depends(require_scopes("optimize:run"))


@app.post("/v1/optimize", tags=["optimize"], dependencies=[RUN])
def optimise(body: Any = Body(...)):
    return service.optimise(body)


@app.post("/v1/optimize/sweep", tags=["optimize"], status_code=202, dependencies=[RUN])
def sweep(body: Any = Body(...)):
    service.parse_sweep(body)
    with db.connect() as conn:
        job_id = enqueue(conn, SWEEP_JOB, body, SERVICE)
    return JSONResponse({"job_id": job_id, "status": "QUEUED"}, status_code=202, headers={"Location": f"/v1/jobs/{job_id}"})

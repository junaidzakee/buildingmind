"""FastAPI app: contracts/openapi/agentic-ai.v1.yaml.

    uvicorn agentic.main:app --port 8200
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, Depends, Header
from fastapi.responses import JSONResponse

from agentic import CONTRACT_VERSION, EXPERIMENT_JOB, SERVICE, VERSION, requests
from agentic.tools.llm import Claude
from agentic.workflows.runner import Runner
from bm_common import db
from bm_common.auth import require_scopes
from bm_common.jobs import enqueue
from bm_common.service import create_app

RUN = Depends(require_scopes("agent:run"))


@asynccontextmanager
async def lifespan(app):
    app.state.runner = Runner(claude=CLAUDE)
    threading.Thread(target=app.state.runner.poll_forever, name="cycle-poller", daemon=True).start()
    yield
    app.state.runner.close()


app = create_app(SERVICE, VERSION, CONTRACT_VERSION, required_capabilities=["hvac_power", "zone_air_temperature"],
                 optional_capabilities=["occupancy_measured"])
app.router.lifespan_context = lifespan
CLAUDE = Claude()


@app.post("/v1/cycles", tags=["cycles"], status_code=202, dependencies=[RUN])
def start_cycle(body: Any = Body(...), idempotency_key: str | None = Header(default=None)):
    return app.state.runner.start(requests.cycle(body), idempotency_key)


@app.get("/v1/cycles/{cycle_id}", tags=["cycles"], dependencies=[RUN])
def get_cycle(cycle_id: str):
    return app.state.runner.get(cycle_id)


@app.post("/v1/cycles/{cycle_id}/resume", tags=["cycles"], status_code=202, dependencies=[RUN])
def resume_cycle(cycle_id: str, body: Any = Body(...)):
    return app.state.runner.resume(cycle_id, requests.answer(body))


@app.post("/v1/experiments/run", tags=["experiments"], status_code=202, dependencies=[RUN])
def run_experiment(body: Any = Body(...)):
    request = requests.experiment(body, CLAUDE)
    with db.connect() as conn:
        job_id = enqueue(conn, EXPERIMENT_JOB, request, SERVICE)
    return JSONResponse({"job_id": job_id, "status": "QUEUED"}, status_code=202, headers={"Location": f"/v1/jobs/{job_id}"})

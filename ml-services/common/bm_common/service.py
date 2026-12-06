"""Service envelope shared by every FastAPI service (API_CONTRACTS section 2):
GET /health, GET /ready, GET /metrics, GET /v1/info, GET /v1/jobs/{job_id};
traceparent handling; problem+json errors.
"""

from __future__ import annotations

import logging
import re
import secrets
from collections.abc import Callable

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest

from bm_common import db, problems
from bm_common.auth import require_scopes
from bm_common.jobs import get_job

_TRACEPARENT = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
REQUESTS = Counter("bm_http_requests_total", "HTTP requests", ["service", "method", "status"])


def create_app(service: str, version: str, contract_version: str,
               required_capabilities: list[str] | None = None,
               optional_capabilities: list[str] | None = None,
               ready_check: Callable[[], dict[str, str]] | None = None) -> FastAPI:
    if not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(trace_id)s] %(message)s",
                                               defaults={"trace_id": "-"}))
        logging.basicConfig(level=logging.INFO, handlers=[handler])
    app = FastAPI(title=f"BuildingMind {service}", version=version, docs_url=None, redoc_url=None)
    problems.install(app)

    @app.middleware("http")
    async def trace(request: Request, call_next):
        incoming = _TRACEPARENT.match(request.headers.get("traceparent", ""))
        trace_id = incoming.group(1) if incoming and incoming.group(1) != "0" * 32 else secrets.token_hex(16)
        request.state.trace_id = trace_id
        response = await call_next(request)
        response.headers["traceparent"] = f"00-{trace_id}-{secrets.token_hex(8)}-01"
        response.headers["X-Contract-Version"] = contract_version
        REQUESTS.labels(service, request.method, str(response.status_code)).inc()
        return response

    @app.get("/health", tags=["service"])
    def health():
        return {"status": "UP"}

    @app.get("/ready", tags=["service"])
    def ready():
        checks = {"database": "UP" if db.ping() else "DOWN"}
        if ready_check:
            checks.update(ready_check())
        status = "UP" if all(v == "UP" for v in checks.values()) else "DOWN"
        return JSONResponse({"status": status, "checks": checks}, status_code=200 if status == "UP" else 503)

    @app.get("/metrics", tags=["service"])
    def metrics():
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/info", tags=["service"], dependencies=[Depends(require_scopes())])
    def info():
        return {
            "service": service,
            "version": version,
            "contract_version": contract_version,
            "required_capabilities": required_capabilities or [],
            "optional_capabilities": optional_capabilities or [],
            "active_models": [],
        }

    @app.get("/v1/jobs/{job_id}", tags=["jobs"], dependencies=[Depends(require_scopes("jobs:read"))])
    def job(job_id: str):
        found = get_job(job_id)
        if found is None:
            raise problems.ApiError("NOT_FOUND", f"Job '{job_id}' not found")
        return found

    return app

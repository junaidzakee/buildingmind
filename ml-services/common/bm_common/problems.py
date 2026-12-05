"""RFC 9457 problem+json errors with a stable code (contracts/openapi/common.v1.yaml Problem)."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

_STATUS = {
    "VALIDATION_FAILED": 400,
    "CAPABILITY_MISSING": 422,
    "MODEL_NOT_READY": 409,
    "OUT_OF_DISTRIBUTION": 422,
    "DEPENDENCY_UNAVAILABLE": 503,
    "CONFLICT": 409,
    "NOT_FOUND": 404,
    "UNAUTHORIZED": 401,
    "FORBIDDEN": 403,
    "INTERNAL": 500,
}
_TITLES = {400: "Bad Request", 401: "Unauthorized", 403: "Forbidden", 404: "Not Found", 409: "Conflict",
           422: "Unprocessable Content", 500: "Internal Server Error", 503: "Service Unavailable"}


class ApiError(Exception):
    def __init__(self, code: str, detail: str, errors: list[dict[str, str]] | None = None, **extra: Any):
        super().__init__(detail)
        self.code = code
        self.status = _STATUS[code]
        self.detail = detail
        self.errors = errors or []
        self.extra = extra


def problem(code: str, detail: str, request: Request | None = None, status: int | None = None,
            errors: list[dict[str, str]] | None = None, **extra: Any) -> JSONResponse:
    status = status or _STATUS[code]
    body: dict[str, Any] = {
        "type": f"https://buildingmind.ai/problems/{code.lower().replace('_', '-')}",
        "title": _TITLES.get(status, "Error"),
        "status": status,
        "code": code,
        "detail": detail,
    }
    if request is not None:
        body["instance"] = request.url.path
        trace = getattr(request.state, "trace_id", None)
        if trace:
            body["trace_id"] = trace
    if errors:
        body["errors"] = errors
    body.update(extra)
    return JSONResponse(body, status_code=status, media_type="application/problem+json")


def install(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api(request: Request, exc: ApiError):
        return problem(exc.code, exc.detail, request, errors=exc.errors, **exc.extra)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        errors = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body", "message": e["msg"]}
                  for e in exc.errors()]
        return problem("VALIDATION_FAILED", "Request failed validation", request, errors=errors)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        code = {401: "UNAUTHORIZED", 403: "FORBIDDEN", 404: "NOT_FOUND", 409: "CONFLICT"}.get(
            exc.status_code, "VALIDATION_FAILED" if exc.status_code < 500 else "INTERNAL")
        return problem(code, str(exc.detail), request, status=exc.status_code)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        import logging
        logging.getLogger("bm").exception("unhandled error on %s %s", request.method, request.url.path)
        return problem("INTERNAL", "Unexpected error; see logs with this trace_id", request)

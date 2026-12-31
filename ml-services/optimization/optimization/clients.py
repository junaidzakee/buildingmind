"""Calls to the digital twin (scenario batches) and to S2 (comfort limits), with this service's own token.

Without the twin there is no optimisation: every failure to reach it is 503 DEPENDENCY_UNAVAILABLE
(API_CONTRACTS section 10). A request the twin refuses (400, 404, 409, 422) keeps the twin's code and detail.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from bm_common.problems import ApiError
from bm_common.service_token import TokenError, default_client, service_token

TIMEOUT_S = 120.0
MAX_BATCH = 200                     # contract runScenarioBatch: more is an asynchronous job
_PASS = {400, 404, 409, 422}
_http = httpx.Client(timeout=TIMEOUT_S)


def _call(name: str, env: str, scope: str, method: str, path: str, **kwargs: Any) -> Any:
    def unavailable(reason: str) -> ApiError:
        return ApiError("DEPENDENCY_UNAVAILABLE", f"{name} cannot be used: {reason}")

    url = os.environ.get(env)
    if not url:
        raise unavailable(f"{env} is not set")
    try:
        token = service_token(scope)
    except TokenError:
        raise unavailable("no service token") from None
    try:
        r = _http.request(method, f"{url.rstrip('/')}{path}", headers={"Authorization": f"Bearer {token}"} if token else {},
                          **kwargs)
        body = r.json()
    except httpx.HTTPError as exc:
        raise unavailable(f"it did not answer ({type(exc).__name__})") from None
    except ValueError:
        raise unavailable("it returned an unusable answer") from None
    if r.status_code == 200:
        return body
    if r.status_code in (401, 403) and (client := default_client()) is not None:
        client.invalidate()
    if r.status_code in _PASS and isinstance(body, dict) and body.get("code"):
        extra = {"missing": body["missing"]} if body.get("missing") else {}
        raise ApiError(body["code"], str(body.get("detail", "refused")), errors=body.get("errors"), **extra)
    raise unavailable(f"it answered HTTP {r.status_code}")


def simulate(building_id: str, start: str, horizon_min: int, candidates: list[dict[str, Any]], store: bool = False) -> dict[str, Any]:
    """S4 POST /v1/twin/scenarios:batch. Only the chosen candidate is worth storing."""
    return _call("The digital twin", "BM_TWIN_URL", "twin:simulate", "POST", "/v1/twin/scenarios:batch",
                 json={"building_id": building_id, "start": start, "horizon_min": horizon_min, "candidates": candidates,
                       "store": store})


def comfort_limits(zone_id: str, time: str, people: int | None = None) -> dict[str, Any]:
    """S2 GET /v1/comfort/constraints; for the occupancy at that time, or for this many people."""
    return _call("The comfort service", "BM_OCCUPANCY_URL", "comfort:evaluate", "GET", "/v1/comfort/constraints",
                 params={"zone_id": zone_id, "time": time, **({} if people is None else {"occupancy_count": people})})


def building_state(building_id: str, at: str) -> dict[str, Any]:
    """S4 GET /v1/twin/state; only the DQN/PPO investigation needs it."""
    return _call("The digital twin", "BM_TWIN_URL", "twin:read", "GET", "/v1/twin/state", params={"building_id": building_id, "at": at})

"""Comfort of simulated air temperatures, asked from S2 (POST /v1/comfort/evaluate, scope comfort:evaluate).

The comfort rules live in S2 only; nothing is computed or assumed here. The call carries this service's own
token (bm_common.service_token, client bm-digital-twin). A scenario without its comfort answer would hide half
of the result, and the contract requires it, so any failure is 503 DEPENDENCY_UNAVAILABLE, never a guess.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from bm_common.problems import ApiError
from bm_common.service_token import TokenError, default_client, service_token

MAX_ITEMS = 20_000                 # contract ComfortEvaluateRequest.items.maxItems
TIMEOUT_S = 60.0
Item = tuple[float, float | None, float | None]            # air temperature, outdoor temperature, people


def _unavailable(reason: str) -> ApiError:
    return ApiError("DEPENDENCY_UNAVAILABLE", f"Comfort cannot be checked: {reason}")


def evaluate(items: list[Item], dataset_id: str | None) -> list[dict[str, Any]]:
    """S2's result per item, in order. Equal items are asked once (a zone without actions repeats its baseline)."""
    unique = {item: i for i, item in enumerate(dict.fromkeys(items))}
    ordered = list(unique)
    results: list[dict[str, Any]] = []
    for i in range(0, len(ordered), MAX_ITEMS):
        results += _ask(ordered[i:i + MAX_ITEMS], dataset_id)
    return [results[unique[item]] for item in items]


def _ask(items: list[Item], dataset_id: str | None) -> list[dict[str, Any]]:
    url = os.environ.get("BM_OCCUPANCY_URL")
    if not url:
        raise _unavailable("BM_OCCUPANCY_URL is not set")
    try:
        token = service_token("comfort:evaluate")
    except TokenError:
        raise _unavailable("no service token") from None
    body = {"dataset_id": dataset_id, "items": [
        {"ref": str(i), "air_temperature_degc": t, "outdoor_temperature_degc": out, "occupancy_count": people}
        for i, (t, out, people) in enumerate(items)]}
    try:
        r = httpx.post(f"{url.rstrip('/')}/v1/comfort/evaluate", json=body, timeout=TIMEOUT_S,
                       headers={"Authorization": f"Bearer {token}"} if token else {})
        if r.status_code != 200:
            if r.status_code in (401, 403) and (client := default_client()) is not None:
                client.invalidate()                # keys rotated or scope added in Keycloak: next call, new token
            raise _unavailable(f"the comfort service answered HTTP {r.status_code}")
        results = r.json()["results"]
        if [x["ref"] for x in results] != [str(i) for i in range(len(items))]:
            raise ValueError
        for x in results:
            float(x["pmv"]), bool(x["occupied_violation"]), x["occupancy_basis"], x["assumptions"]
        return results
    except httpx.HTTPError as exc:
        raise _unavailable(f"the comfort service did not answer ({type(exc).__name__})") from None
    except (ValueError, KeyError, TypeError):
        raise _unavailable("the comfort service returned an unusable answer") from None

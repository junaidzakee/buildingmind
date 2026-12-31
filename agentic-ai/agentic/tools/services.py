"""The agent's tools: the other BuildingMind services, each called with this service's own token and only the scope
the call needs. Nothing here changes a building: request_action asks the backend, which decides."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx

from agentic.settings import get_settings
from bm_common import db
from bm_common.problems import ApiError
from bm_common.service_token import TokenError, default_client, service_token

_PASS = {400, 404, 409, 422}


class Tools:
    """One method per tool. Raises ApiError: DEPENDENCY_UNAVAILABLE when a service cannot be used, else the
    service's own code and detail."""

    def __init__(self, http: httpx.Client | None = None):
        self._http = http or httpx.Client(timeout=120.0)

    # ------------------------------------------------------------ S4 digital twin
    def building_state(self, building_id: str, at: str | None) -> dict[str, Any]:
        params = {"building_id": building_id} | ({"at": at} if at else {})
        return self._call("digital twin", get_settings().twin_url, "twin:read", "GET", "/v1/twin/state", params=params)

    def simulate(self, building_id: str, start: str, horizon_min: int, candidates: list[dict], store: bool = True) -> dict[str, Any]:
        return self._call("digital twin", get_settings().twin_url, "twin:simulate", "POST", "/v1/twin/scenarios:batch",
                          json={"building_id": building_id, "start": start, "horizon_min": horizon_min, "candidates": candidates, "store": store})

    # ------------------------------------------------------------ S1, S2, S3
    def forecast(self, building_id: str, target: str, issue_time: str, horizons: list[int]) -> dict[str, Any]:
        return self._call("forecasting", get_settings().forecasting_url, "forecast:read", "POST", "/v1/forecasts",
                          json={"building_id": building_id, "target": target, "issue_time": issue_time,
                                "horizons_min": horizons, "include_intervals": True})

    def occupancy(self, building_id: str, zones: list[str], issue_time: str, horizons: list[int]) -> dict[str, Any]:
        return self._call("occupancy", get_settings().occupancy_url, "occupancy:read", "POST", "/v1/occupancy/predict",
                          json={"building_id": building_id, "zone_ids": zones, "issue_time": issue_time, "horizons_min": horizons})

    def comfort_limits(self, zone_id: str, time: str) -> dict[str, Any]:
        return self._call("comfort", get_settings().occupancy_url, "comfort:evaluate", "GET", "/v1/comfort/constraints",
                          params={"zone_id": zone_id, "time": time})

    def anomalies(self, building_id: str, since: str) -> list[dict[str, Any]]:
        return self._call("anomaly detection", get_settings().anomaly_url, "anomaly:read", "GET", "/v1/anomalies",
                          params={"building_id": building_id, "since": since, "status": "OPEN"})["events"]

    def anomaly(self, anomaly_id: str) -> dict[str, Any]:
        return self._call("anomaly detection", get_settings().anomaly_url, "anomaly:read", "GET",
                          f"/v1/anomalies/{quote(anomaly_id, safe='')}")

    # ------------------------------------------------------------ optimiser
    def optimise(self, request: dict[str, Any]) -> dict[str, Any]:
        return self._call("optimiser", get_settings().optimization_url, "optimize:run", "POST", "/v1/optimize", json=request)

    # ------------------------------------------------------------ backend (/internal/agent)
    def policy(self, building_id: str) -> dict[str, Any]:
        return self._backend("GET", "/internal/agent/policy", params={"building_id": building_id})

    def outcome_statistics(self, building_id: str) -> list[dict[str, Any]]:
        return self._backend("GET", "/internal/agent/outcomes", params={"building_id": building_id})["statistics"]

    def store_cycle(self, cycle: dict[str, Any]) -> None:
        self._backend("PUT", f"/internal/agent/cycles/{cycle['cycle_id']}", json=cycle)

    def store_recommendation(self, recommendation: dict[str, Any]) -> dict[str, Any]:
        return self._backend("POST", "/internal/agent/recommendations", json=recommendation, key=recommendation["id"])

    def request_action(self, recommendation_id: str, cycle_id: str) -> dict[str, Any]:
        return self._backend("POST", "/internal/agent/actions", key=f"action-{recommendation_id}",
                             json={"recommendation_id": recommendation_id, "cycle_id": cycle_id})

    def store_outcome(self, outcome: dict[str, Any]) -> None:
        self._backend("POST", "/internal/agent/outcomes", json=outcome, key=f"outcome-{outcome['action_id']}")

    def _backend(self, method: str, path: str, key: str | None = None, **kwargs: Any) -> Any:
        return self._call("backend", get_settings().backend_url, "agent:recommend", method, path,
                          headers={"Idempotency-Key": key} if key else {}, **kwargs)

    # ------------------------------------------------------------ reference data (schema ctx, which every module reads)
    def price(self, building_id: str, at: str) -> dict[str, Any] | None:
        """The electricity price of the building at that time, or None when none is stored."""
        with db.connect() as conn:
            row = conn.execute("""SELECT price_per_kwh, currency, category, source, extract(year FROM valid_from)::int AS year FROM ctx.tariff
                                   WHERE building_id = %s AND category = %s AND CAST(%s AS timestamptz)::date BETWEEN valid_from AND valid_to
                                   ORDER BY valid_from DESC, id LIMIT 1""", (building_id, get_settings().tariff_category, at)).fetchone()
        return None if row is None else dict(row)

    # ------------------------------------------------------------ transport
    def _call(self, name: str, base: str, scope: str, method: str, path: str, headers: dict[str, str] | None = None,
              **kwargs: Any) -> Any:
        def unavailable(reason: str) -> ApiError:
            return ApiError("DEPENDENCY_UNAVAILABLE", f"The {name} service cannot be used: {reason}")

        try:
            token = service_token(scope)
        except TokenError:
            raise unavailable("no service token") from None
        try:
            r = self._http.request(method, f"{base.rstrip('/')}{path}", **kwargs,
                                   headers={**(headers or {}), **({"Authorization": f"Bearer {token}"} if token else {})})
            body = r.json() if r.content else None
        except httpx.HTTPError as exc:
            raise unavailable(f"it did not answer ({type(exc).__name__})") from None
        except ValueError:
            raise unavailable("it returned an unusable answer") from None
        if r.is_success:
            return body
        if r.status_code in (401, 403) and (client := default_client()) is not None:
            client.invalidate()
        if r.status_code in _PASS and isinstance(body, dict) and body.get("code"):
            raise ApiError(body["code"], str(body.get("detail", "refused")), errors=body.get("errors"))
        raise unavailable(f"it answered HTTP {r.status_code}")

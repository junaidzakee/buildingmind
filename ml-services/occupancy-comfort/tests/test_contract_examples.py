"""The comfort examples in the contract are what the service answers. The Prism mock serves those examples
to the other modules, so a wrong number there misleads them."""

from __future__ import annotations

import json
import re

import pytest
import yaml

from occupancy import comfort, comfort_range, constraints
from tests.conftest import REPO


def _yaml(path: str) -> dict:
    return yaml.safe_load((REPO / path).read_text())


def _comfort_example() -> tuple[dict, dict]:
    """(request, response) of the example in the contract file."""
    op = _yaml("contracts/openapi/occupancy-comfort.v1.yaml")["paths"]["/v1/comfort/evaluate"]["post"]
    return (op["requestBody"]["content"]["application/json"]["examples"]["one"]["value"],
            op["responses"]["200"]["content"]["application/json"]["examples"]["one"]["value"])


def test_comfort_example_in_the_contract_is_what_the_service_returns():
    request, response = _comfort_example()
    mapping = _yaml("contracts/dataset-mappings/nest-solace.yaml")
    assert request["dataset_id"] == mapping["dataset"]["id"]
    available = {p["point_type"] for p in mapping["points"]}
    assert comfort.evaluate(request["items"], request["standard"], available, request["dataset_id"]) == response["results"]


def test_comfort_example_in_api_contracts_md_is_the_contract_example():
    text = (REPO / "docs/architecture/API_CONTRACTS.md").read_text()
    section = text.split("### `POST /v1/comfort/evaluate`")[1].split("\n### ")[0]
    blocks = [json.loads(b) for b in re.findall(r"```json\n(.*?)```", section, flags=re.S)]
    assert blocks == list(_comfort_example())


def _keys(value):
    """The names used at every level, without values; of a list, those of its first entry."""
    if isinstance(value, dict):
        return {k: _keys(v) for k, v in value.items() if k not in ("assumptions", "generated_at")}
    return _keys(value[0]) if isinstance(value, list) and value else None


def test_comfort_forecast_example_is_what_the_service_would_answer(env, trained):
    """The numbers that follow from the example's temperature, humidity and occupancy are recomputed; the
    request itself is sent to the service for a building of the test data, and the answer has the same form."""
    from fastapi.testclient import TestClient
    from occupancy.main import app
    from tests.test_phase1_regression import active
    op = _yaml("contracts/openapi/occupancy-comfort.v1.yaml")["paths"]["/v1/comfort/forecast"]["post"]
    request, example = (part["content"]["application/json"]["examples"]["robod"]["value"] for part in (op["requestBody"], op["responses"]["200"]))
    available = {p["point_type"] for p in _yaml("contracts/dataset-mappings/robod.yaml")["points"]}
    for zone in example["forecasts"]:
        for p in zone["forecast"]:
            items = [{"ref": "", "air_temperature_degc": p["air_temperature_degc"], "relative_humidity_pct": p["relative_humidity_pct"],
                      "outdoor_temperature_degc": zone["current"]["outdoor_temperature_degc"]}]
            r = comfort.evaluate(items, available=available, dataset_id="robod")[0]
            assert (p["pmv"], p["ppd"]) == (pytest.approx(r["pmv"], abs=0.005), pytest.approx(r["ppd"], abs=0.05))   # inputs are shown rounded
            assert (p["comfort_class"], p["within_limits"]) == (r["comfort_class"], r["within_limits"])
            assert p["assumptions"][:-1] == r["assumptions"]
            limits = constraints.for_prediction(zone["zone_id"], p["count"], p["presence_prob"], f"predicted for {p['target_time']}")
            assert p["limits"] == limits
            low, high = comfort_range.comfortable_temperatures(comfort.fill_defaults(items))
            again = comfort_range.temperature_range(limits, p["air_temperature_degc"], (low[0], high[0]))
            for k, v in p["allowed_range"].items():
                assert v == (pytest.approx(again[k], abs=0.03) if isinstance(v, float) else again[k]), k
            assert p["expected_dissatisfied"] == pytest.approx(comfort_range.expected_dissatisfied(p["count"], p["presence_prob"], p["ppd"])[0], abs=0.011)
    with active(env, trained[("linear", "CALENDAR_LAGS")]["model_id"]):
        answer = TestClient(app).post("/v1/comfort/forecast", json={**request, "building_id": "b-room", "zone_ids": ["z-a"], "issue_time": "2022-02-14T03:00:00Z"})
    mine, theirs = _keys(answer.json()), _keys(example)
    assert answer.status_code == 200 and theirs["comfort_provenance"].keys() - mine["comfort_provenance"].keys() == {"model_id", "model_version", "dataset_id"}
    assert mine["forecasts"] == theirs["forecasts"]


def test_occupancy_example_is_about_a_real_zone_and_time_in_the_validation_period(env, trained):
    """Its numbers cannot be recomputed here (the model and data are not in the repository); what can be
    checked is that it asks for something that exists, and that the answer has the service's form."""
    import pandas as pd
    from fastapi.testclient import TestClient
    from occupancy.main import app
    from tests.test_phase1_regression import active
    op = _yaml("contracts/openapi/occupancy-comfort.v1.yaml")["paths"]["/v1/occupancy/predict"]["post"]
    request, example = (part["content"]["application/json"]["examples"]["robod"]["value"] for part in (op["requestBody"], op["responses"]["200"]))
    mapping = _yaml("contracts/dataset-mappings/robod.yaml")
    zones = {z["id"] for z in mapping["zones"]}
    issue, valid = pd.Timestamp(request["issue_time"]), mapping["split"]["validation"]
    assert set(request["zone_ids"]) <= zones and pd.Timestamp(valid["start"]) <= issue < pd.Timestamp(valid["end"])
    assert pd.Timestamp(example["data_through"]) == issue + pd.Timedelta(minutes=15)
    assert [z["zone_id"] for z in example["predictions"]] == request["zone_ids"]
    for z in example["predictions"]:
        assert [p["horizon_min"] for p in z["forecast"]] == request["horizons_min"]
        for p in z["forecast"]:
            assert pd.Timestamp(p["target_time"]) == issue + pd.Timedelta(minutes=p["horizon_min"]) and p["lead_time_min"] == p["horizon_min"] - 15
    with active(env, trained[("linear", "CALENDAR_LAGS")]["model_id"]):
        answer = TestClient(app).post("/v1/occupancy/predict", json={**request, "building_id": "b-room", "zone_ids": ["z-a"], "issue_time": "2022-02-14T03:00:00Z"})
    assert answer.status_code == 200 and _keys(answer.json()) == _keys(example)

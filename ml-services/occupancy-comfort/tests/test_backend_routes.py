"""The real S2 application answers what the backend sends (backend/.../occupancy/OccupancyComfortClient.java).

The requests are built from the backend's contract, the routes S2 is called on are read from the backend's
code, and every answer, errors included, is checked against the schema the backend promises its users."""

from __future__ import annotations

import re

import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from tests.conftest import REPO
from tests.test_phase1_regression import active

OPENAPI = REPO / "contracts" / "openapi"
BACKEND = yaml.safe_load((OPENAPI / "backend.v1.yaml").read_text())
CLIENT = (REPO / "backend/src/main/java/ai/buildingmind/occupancy/OccupancyComfortClient.java").read_text()
S2 = {"/occupancy/predict": "/v1/occupancy/predict", "/comfort/forecast": "/v1/comfort/forecast",
      "/comfort/zones/{zone_id}/score": "/v1/comfort/zones/{zone_id}/score"}
WINDOW = {"start": "2022-02-14T00:00:00Z", "end": "2022-02-15T00:00:00Z"}


def _load(uri: str) -> Resource:
    return Resource(contents=yaml.safe_load((OPENAPI / uri.rsplit("/", 1)[-1]).read_text()), specification=DRAFT202012)


def follows_the_contract(route: str, response) -> None:
    op = next(iter(BACKEND["paths"][route].values()))
    declared = op["responses"].get(str(response.status_code))
    assert declared, f"{route} does not document {response.status_code}"
    if "$ref" in declared:                      # a shared error answer
        name = declared["$ref"].rsplit("/", 1)[-1]
        content = _load("common.v1.yaml").contents["components"]["responses"][name]["content"]["application/problem+json"]
        schema = {"$ref": "http://c/common.v1.yaml" + content["schema"]["$ref"]}
    else:
        schema = {"$ref": "http://c/" + declared["content"]["application/json"]["schema"]["$ref"]}
    Draft202012Validator(schema, registry=Registry(retrieve=_load), format_checker=FormatChecker()).validate(response.json())


def contract_request(route: str) -> dict:
    """The example of the request the backend's contract refers to, for a building of the test data."""
    ref = BACKEND["paths"][route]["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"]
    module = yaml.safe_load((OPENAPI / ref.split("#")[0]).read_text())
    body = module["paths"][S2[route]]["post"]["requestBody"]["content"]["application/json"]
    assert body["schema"]["$ref"].rsplit("/", 1)[-1] == ref.rsplit("/", 1)[-1]
    return {**body["examples"]["robod"]["value"], "building_id": "b-room", "zone_ids": ["z-a"], "issue_time": "2022-02-14T03:00:00Z"}


@pytest.fixture()
def client(env):
    from occupancy.main import app
    return TestClient(app)


def test_the_backend_calls_the_paths_s2_has():
    called = {p.split("?")[0] for p in re.findall(r'"(/v1/[^"]+)"', CLIENT)}
    assert called == set(S2.values()) and called <= set(yaml.safe_load((OPENAPI / "occupancy-comfort.v1.yaml").read_text())["paths"])


@pytest.mark.parametrize("route", ["/occupancy/predict", "/comfort/forecast"])
def test_s2_answers_the_contracts_request(client, env, trained, route):
    request = contract_request(route)
    with active(env, trained[("linear", "CALENDAR_LAGS")]["model_id"]):
        good = client.post(S2[route], json=request)
        wrong = client.post(S2[route], json={**request, "horizons_min": [7]})
        lost = client.post(S2[route], json={**request, "zone_ids": ["z-nowhere"]})
        blind = client.post(S2[route], json={**request, "zone_ids": ["z-c"]})        # no occupancy there
    env.execute("UPDATE ml.model SET status = 'READY' WHERE status = 'ACTIVE' AND building_id = 'b-room'")
    empty = client.post(S2[route], json=request)
    assert [r.status_code for r in (good, wrong, lost, blind, empty)] == [200, 400, 404, 422, 409]
    for r in (good, wrong, lost, blind, empty):
        follows_the_contract(route, r)
    assert empty.json()["code"] == "MODEL_NOT_READY" and blind.json()["missing"] and wrong.json()["errors"][0]["field"].startswith("horizons_min")


def test_s2_answers_the_zone_score(client):
    route = "/comfort/zones/{zone_id}/score"
    good = client.get(S2[route].format(zone_id="z-a"), params=WINDOW)
    wrong = client.get(S2[route].format(zone_id="z-a"), params={**WINDOW, "end": "yesterday"})
    lost = client.get(S2[route].format(zone_id="z-nowhere"), params=WINDOW)
    cold = client.get(S2[route].format(zone_id="z-s"), params=WINDOW)               # no temperature there
    assert [r.status_code for r in (good, wrong, lost, cold)] == [200, 400, 404, 422]
    for r in (good, wrong, lost, cold):
        follows_the_contract(route, r)
    assert good.json()["assessed_h"] > 0


def test_an_encoded_zone_id_stays_a_zone_id(client):
    """What the backend sends for a crafted zone: no other route of S2 answers it."""
    for crafted in ("z-a%3Fstart%3D1", "z-a%23", "..%2F..%2Fmodels", "a%2F..%2F..%2F..%2Fv1%2Fmodels", "z-a%2Fscore"):
        r = client.get(f"/v1/comfort/zones/{crafted}/score", params=WINDOW)
        assert r.status_code == 404, crafted

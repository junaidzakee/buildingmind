"""The comfort example in the contract is what the service answers. The Prism mock serves that example
to the other modules, so a wrong number there misleads them."""

from __future__ import annotations

import json
import re

import yaml

from occupancy import comfort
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

"""HTTP API (checked against contracts/openapi/data-ingestion.v1.yaml) and reference-data loaders."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from ingestion import context
from tests.conftest import REPO, register
from tests.test_ingest import wide_mapping, write_nest_csv

OPENAPI = REPO / "contracts" / "openapi"


def contract_validator(schema_ref: str) -> Draft202012Validator:
    """Validator for e.g. 'data-ingestion.v1.yaml#/components/schemas/MappingValidation' (cross-file refs resolved)."""
    docs = {p.resolve().as_uri(): yaml.safe_load(p.read_text()) for p in OPENAPI.glob("*.v1.yaml")}
    registry = Registry().with_resources(
        [(uri, Resource.from_contents(d, default_specification=DRAFT202012)) for uri, d in docs.items()])
    file, _, frag = schema_ref.partition("#")
    return Draft202012Validator({"$ref": f"{(OPENAPI / file).resolve().as_uri()}#{frag}"}, registry=registry)


def assert_contract(body, schema_ref):
    errors = list(contract_validator(schema_ref).iter_errors(body))
    assert not errors, [e.message for e in errors[:5]]


@pytest.fixture()
def client(repo):
    from ingestion.main import app
    return TestClient(app)


def test_envelope_and_adapters(client):
    assert client.get("/health").json() == {"status": "UP"}
    ready = client.get("/ready")
    assert ready.status_code == 200 and ready.json()["checks"]["database"] == "UP"
    assert "traceparent" in ready.headers and ready.headers["X-Contract-Version"] == "1.0.0"
    info = client.get("/v1/info").json()
    assert_contract(info, "common.v1.yaml#/components/schemas/ServiceInfo")
    adapters = client.get("/v1/adapters").json()["adapters"]
    assert {a["type"] for a in adapters} == {"wide_csv", "per_entity_csv", "survey_rows", "scenario_runs"}


def test_validate_mapping_matches_contract(client, repo):
    write_nest_csv(repo)
    body = client.post("/v1/mappings:validate", json={"mapping": wide_mapping()}).json()
    assert body["valid"] is True and body["detected_columns"] == 6
    assert_contract(body, "data-ingestion.v1.yaml#/components/schemas/MappingValidation")
    both = client.post("/v1/mappings:validate", json={"mapping": {}, "mapping_ref": "x"})
    assert both.status_code == 400 and both.json()["code"] == "VALIDATION_FAILED"
    escape = client.post("/v1/mappings:validate", json={"mapping_ref": "../../etc/passwd"})
    assert escape.status_code == 400


def test_ingestions_endpoint_requires_stored_mapping(client, repo, admin):
    write_nest_csv(repo)
    m = wide_mapping()
    missing = client.post("/v1/ingestions", json={"dataset_id": "nest-test", "mapping": m})
    assert missing.status_code == 404 and missing.json()["code"] == "NOT_FOUND"
    register(admin, m)
    accepted = client.post("/v1/ingestions", json={"dataset_id": "nest-test", "mapping": m})
    assert accepted.status_code == 202 and accepted.headers["Location"].startswith("/v1/jobs/")
    assert_contract(accepted.json(), "common.v1.yaml#/components/schemas/JobRef")
    job = client.get(accepted.headers["Location"]).json()
    assert job["status"] == "QUEUED" and job["job_type"] == "ingestion.run"
    again = client.post("/v1/ingestions", json={"dataset_id": "nest-test", "mapping": m})
    assert again.status_code == 409
    other = dict(m, resample={"step_min": 30})
    admin.execute("UPDATE ops.job SET status = 'SUCCEEDED'")
    assert client.post("/v1/ingestions", json={"dataset_id": "nest-test", "mapping": other}).status_code == 409


def test_capabilities_endpoint(client, repo, admin):
    from ingestion import service
    write_nest_csv(repo)
    register(admin, wide_mapping())
    service.ingest("nest-test")
    body = client.get("/v1/datasets/nest-test/capabilities").json()
    assert_contract(body, "data-ingestion.v1.yaml#/components/schemas/CapabilityManifest")
    assert client.get("/v1/datasets/none/capabilities").status_code == 404


def test_auth_is_enforced_when_enabled(repo, monkeypatch):
    monkeypatch.setenv("BM_AUTH_ENABLED", "true")
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    from ingestion.main import app
    c = TestClient(app)
    r = c.get("/v1/adapters")
    assert r.status_code == 401 and r.json()["code"] == "UNAUTHORIZED"
    assert r.headers["content-type"].startswith("application/problem+json")
    assert c.get("/health").status_code == 200


def test_context_loaders(repo, admin):
    (repo / "data" / "calendar").mkdir()
    (repo / "data" / "calendar" / "h.csv").write_text("date,name\n2020-01-01,Neujahrstag\n2020-08-01,Nationalfeiertag\n")
    assert context.load_holidays("data/calendar/h.csv", "CH-ZH") == 2
    assert context.load_holidays("data/calendar/h.csv", "CH-ZH") == 2  # replaces, no duplicates
    assert admin.execute("SELECT count(*) FROM ctx.holiday").fetchone()[0] == 2

    header = "CO2 data,,,,,\r\n,,,,,\r\nHour,Load,Renewable,Nuclear,CO2,Primary\r\n"
    rows = "".join(f"{h},7000,0.3,0.4,{0.1 if h != 1 else 0.165},2.8\r\n" for h in range(1, 8761))
    (repo / "data" / "co2.csv").write_text(header + rows)
    assert context.load_carbon_unige("data/co2.csv", "CH") == 8760
    first = admin.execute("SELECT ts, kg_per_kwh, is_typical_year FROM ctx.carbon_intensity ORDER BY ts LIMIT 1").fetchone()
    assert str(first[0]) == "2000-12-31 23:00:00+00:00" and first[1] == 0.165 and first[2] is True

    write_nest_csv(repo)
    register(admin, wide_mapping())
    from ingestion import service
    service.ingest("nest-test")
    (repo / "data" / "t.csv").write_text("period,category,product,operator,total_rp_kwh,energy,gridusage,charge,aidfee,fixcosts_chf_yr\n"
                                         "2022,C3,standard,607,16.476,7.1,6.6,0.4,2.3,144\n")
    assert context.load_tariffs_elcom("data/t.csv", ["b-test"]) == 1
    price = admin.execute("SELECT price_per_kwh, currency, category FROM ctx.tariff").fetchone()
    assert price[0] == pytest.approx(0.16476) and price[1] == "CHF" and price[2] == "C3-standard"
    with pytest.raises(ValueError):
        context.load_tariffs_elcom("data/t.csv", ["b-unknown"])


def test_service_starts_in_a_fresh_process():
    """Regression (moved from S1's tests): logging setup crashed at import outside pytest."""
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-c", "import ingestion.main"], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "BM_AUTH_ENABLED": "false"})
    assert r.returncode == 0, r.stderr[-500:]

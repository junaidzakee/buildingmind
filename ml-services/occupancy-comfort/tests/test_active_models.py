"""One ACTIVE S2 model per building and kind (migration V13); other modules keep one per building."""

from __future__ import annotations

import uuid

import psycopg
import pytest
from psycopg.types.json import Jsonb

from bm_common import db, registry
from occupancy import SERVICE

OCCUPANCY, COMFORT = {"kind": "occupancy"}, {"kind": "comfort_forecast"}


@pytest.fixture()
def model(env):
    made: list[str] = []

    def make(module: str, status: str, metrics: dict) -> str:
        i = str(uuid.uuid4())
        env.execute("""INSERT INTO ml.model (id, module, building_id, name, version, algorithm, status, metrics)
                       VALUES (%s, %s, 'b-schedule', %s, '1', 'x', %s, %s)""", (i, module, i, status, Jsonb(metrics)))
        made.append(i)
        return i

    yield make
    env.execute("DELETE FROM ml.model WHERE id = ANY(%s)", (made,))


def status(env, *ids: str) -> list[str]:
    return [env.execute("SELECT status FROM ml.model WHERE id = %s", (i,)).fetchone()[0] for i in ids]


def activate(module: str, model_id: str, **kw) -> None:
    with db.connect() as conn:
        registry.activate(conn, module, model_id, **kw)


def test_two_kinds_are_active_together_and_a_second_of_a_kind_replaces_the_first(env, model):
    from fastapi.testclient import TestClient
    from occupancy.main import app
    client = TestClient(app)
    first, forecast, second = model(SERVICE, "READY", OCCUPANCY), model(SERVICE, "READY", COMFORT), model(SERVICE, "READY", OCCUPANCY)
    for m in (first, forecast):
        assert client.post(f"/v1/models/{m}/activate").json()["status"] == "ACTIVE"
    assert status(env, first, forecast) == ["ACTIVE", "ACTIVE"]
    client.post(f"/v1/models/{second}/activate")
    assert status(env, first, forecast, second) == ["READY", "ACTIVE", "ACTIVE"]


def test_the_database_refuses_two_of_a_kind_and_an_active_model_without_a_kind(model):
    model(SERVICE, "ACTIVE", COMFORT)
    with pytest.raises(psycopg.errors.UniqueViolation):
        model(SERVICE, "ACTIVE", COMFORT)
    with pytest.raises(psycopg.errors.CheckViolation):
        model(SERVICE, "ACTIVE", {})


@pytest.mark.parametrize("module", ["anomaly-detection", "digital-twin"])
def test_other_modules_keep_one_active_model_per_building(env, model, module):
    first, second = model(module, "ACTIVE", {"kind": "a"}), model(module, "READY", {"kind": "b"})
    with pytest.raises(psycopg.errors.UniqueViolation):
        model(module, "ACTIVE", {"kind": "b"})
    activate(module, second, same_kind="b")      # S3 passes its kind; that must not change the demotion
    assert status(env, first, second) == ["READY", "ACTIVE"]
    activate(module, first)                      # S4 passes none
    assert status(env, first, second) == ["ACTIVE", "READY"]

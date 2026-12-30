"""Twin validation (twin.validate) and the simulated reference building (twin.reference)."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bm_common import jobs
from bm_common.problems import ApiError
from tests.test_pairing import scored  # noqa: F401  (fixture)
from tests.test_scenario_engine import active, allow_setpoints  # noqa: F401  (fixture)
from twin import reference, validate, worker


@pytest.fixture()
def client(env):
    from twin.main import app
    return TestClient(app)


def test_measured_errors_are_the_stored_ones_and_nothing_is_rescored(client, active):  # noqa: F811
    admin = active["admin"]
    models = "SELECT id::text, metrics::text, status FROM ml.model ORDER BY id"
    before = admin.execute(models).fetchall()
    r = client.post("/v1/twin/validate", json={"building_id": "b-twin", "reference": "MEASURED_TEST_SPLIT"})
    assert r.status_code == 202
    assert jobs.run_worker(worker.HANDLERS, once=True) == 1
    job = client.get(r.headers["Location"]).json()
    assert job["status"] == "SUCCEEDED", job
    out = job["result"]
    metrics = lambda i: admin.execute("SELECT metrics FROM ml.model WHERE id = %s", (i,)).fetchone()[0]
    t, c = metrics(active["thermal"]), metrics(active["control"])
    for split, name in (("test", "test"), ("val", "validation")):
        assert out[name]["temperature_k"]["6h"]["twin"]["rmse_k"] == t[f"{split}_selected_rmse_6h"]
        assert out[name]["hvac_load_kw_15min"]["twin"]["rmse"] == c[f"{split}_power_selected_rmse_kw"]
        assert out[name]["hvac_energy_kwh_24h"]["twin"]["rmse"] == c[f"{split}_energy_model_closed_loop_rmse_kwh_24h"]
        assert out[name]["hvac_energy_kwh_24h"]["same_as_yesterday"]["rmse"] == c[f"{split}_energy_persistence_yesterday_rmse_kwh_24h"]
    assert admin.execute(models).fetchall() == before


def test_setpoint_changes_are_scored_on_the_validation_split_only(active, monkeypatch):  # noqa: F811
    assert validate.run({"building_id": "b-twin", "reference": "MEASURED_TEST_SPLIT"})["setpoint_changes"] is None
    allow_setpoints(active)
    seen = []
    real = validate.load
    monkeypatch.setattr(validate, "load", lambda conn, info, start, end: seen.append(end) or real(conn, info, start, end))
    out = validate.run({"building_id": "b-twin", "reference": "MEASURED_TEST_SPLIT"})["setpoint_changes"]
    assert [str(e)[:10] for e in seen] == ["2022-03-23"]
    assert out["changes"] > 10 and out["twin_rmse_k"] < out["twin_rmse_with_old_setpoint_k"] and out["verdict"] == "follows"


def test_change_starts():
    sp = np.full(80, 21.0)
    sp[30:] = 23.0
    assert validate.change_starts(sp).tolist() == [29]
    small, moving, short = sp.copy(), sp.copy(), sp.copy()
    small[30:] = 21.5
    moving[40:] = 23.5                                    # not held for the six hours
    short[28] = 20.0                                      # not steady before
    missing = sp.copy()
    missing[35] = np.nan
    assert [validate.change_starts(x).size for x in (small, moving, short, missing)] == [0, 0, 0, 0]


@pytest.mark.parametrize("body, status", [
    ({"building_id": "b-none", "reference": "MEASURED_TEST_SPLIT"}, 404), ({"building_id": "b-short", "reference": "MEASURED_TEST_SPLIT"}, 409),
    ({"building_id": "b-short", "reference": "BOPTEST"}, 422), ({"building_id": "b-short", "reference": "x"}, 400), ([], 400), ({}, 400)])
def test_refusals(client, body, status):
    assert client.post("/v1/twin/validate", json=body).status_code == status


def test_the_reference_job_reports_every_building(client, monkeypatch):
    real = reference.run
    monkeypatch.setattr(validate, "SEEDS", (1, 2))
    monkeypatch.setattr(validate.reference, "run", lambda seed: real(seed, {k: v // 2 for k, v in reference.DAYS.items()}))
    r = client.post("/v1/twin/validate", json={"building_id": "b-short", "reference": "SIMULATED_REFERENCE"})
    jobs.run_worker(worker.HANDLERS, once=True)
    out = client.get(r.headers["Location"]).json()["result"]["scenario_accuracy"]
    assert out["buildings"] == 2 and len(out["energy_change_rmse_kwh"]["per_building"]) == 2
    assert set(out["actions"]) == set(reference.CANDIDATES) and "simulated" in out["note"]


def test_boptest_is_not_pretended():
    with pytest.raises(ApiError) as exc:
        validate.spec({"building_id": "b", "reference": "BOPTEST"})
    assert exc.value.code == "CAPABILITY_MISSING"

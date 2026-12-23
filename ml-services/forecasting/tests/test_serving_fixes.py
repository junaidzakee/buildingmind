"""S1 phase C serving fixes: one ACTIVE model per building and target (V12), and clipping at 0
for non-negative targets only."""

from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from forecasting import training
from forecasting.training import clip, nonnegative

REQ = {"building_id": "b-syn", "target": "electric_power_total", "issue_time": "2022-02-15T08:00:00Z",
       "horizons_min": [15, 1440], "context_set": None, "include_intervals": True, "model_id": None}


@pytest.fixture()
def client(env):
    from forecasting.main import app
    return TestClient(app)


@pytest.fixture(scope="module")
def two_models(pg, tmp_path_factory):
    import os
    os.environ.update({"BM_DB_HOST": pg["host"], "BM_DB_PORT": str(pg["port"]), "BM_DB_USER": "bm_forecasting",
                       "BM_DB_PASSWORD": "forecasting-test", "BM_AUTH_ENABLED": "false",
                       "BM_ARTEFACT_ROOT": str(tmp_path_factory.getbasetemp() / "artefacts")})
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    return [training.train({"building_id": "b-syn", "algorithm": "linear",
                            "config": {"context_set": ctx, "horizons": [15, 1440]}})
            for ctx in ("ENERGY_ONLY", "ENERGY_WEATHER")]


def _fake_model(admin, module: str, status: str, metrics: dict) -> str:
    mid = str(uuid.uuid4())
    admin.execute("""INSERT INTO ml.model (id, module, building_id, name, version, algorithm, status, metrics)
                     VALUES (%s, %s, 'b-syn', %s, 'v1', 'x', %s, %s)""", (mid, module, mid, status, Jsonb(metrics)))
    return mid


def test_nonnegative_flag_comes_from_the_training_split_only():
    idx = pd.date_range("2022-01-01T00:00Z", periods=10, freq="15min")
    frame = pd.DataFrame({"p": [1.0, 0.0, 2.0, np.nan, 1.0, -3.0, 1.0, 1.0, 1.0, 1.0]}, index=idx)
    assert nonnegative(frame, "p", idx[0], idx[5]) is True          # the -3 lies after the split end
    assert nonnegative(frame, "p", idx[0], idx[-1]) is False
    assert nonnegative(frame, "missing", idx[0], idx[-1]) is False
    assert nonnegative(frame.iloc[:0], "p", idx[0], idx[-1]) is False
    gross = frame.rename(columns={"p": "electric_power_gross"})
    assert nonnegative(gross, "electric_power_gross", idx[0], idx[-1]) is True   # by definition
    signed = frame.rename(columns={"p": "hvac_power"})
    assert nonnegative(signed, "hvac_power", idx[0], idx[-1]) is False


def test_clip_only_for_flagged_targets():
    v = np.array([-0.5, 0.2])
    assert clip({"metrics": {"target_nonnegative": True}}, v).tolist() == [0.0, 0.2]
    assert clip({"metrics": {"target_nonnegative": False}}, v).tolist() == [-0.5, 0.2]
    assert clip({"metrics": {}}, v).tolist() == [-0.5, 0.2]           # models before 0.4.0: unchanged


class Shifted:
    """Wraps a fitted model and predicts far below zero, so clipping is visible."""

    def __init__(self, m):
        self.m = m

    def predict(self, X):
        return self.m.predict(X) - 50.0


def _shift_models(monkeypatch):
    from forecasting import registry
    real_load = registry.load

    def load(row):
        b = dict(real_load(row))
        b["models"] = {h: Shifted(m) for h, m in b["models"].items()}
        return b
    monkeypatch.setattr(registry, "load", load)


def _flag(env, mid: str, value: bool) -> None:
    env.execute("UPDATE ml.model SET metrics = metrics || jsonb_build_object('target_nonnegative', %s::boolean) "
                "WHERE id = %s", (value, mid))


def test_forecasts_and_expected_consumption_are_clipped_only_when_flagged(client, two_models, env, monkeypatch):
    mid = two_models[0]["model_id"]
    stored = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (mid,)).fetchone()[0]
    assert stored["target_nonnegative"] is True                      # synthetic load is always positive
    assert client.post(f"/v1/models/{mid}/activate").status_code == 200
    _shift_models(monkeypatch)
    ec_req = {"building_id": "b-syn", "target": "electric_power_total",
              "window": {"start": "2022-02-21T00:00:00Z", "end": "2022-02-21T06:00:00Z"}}
    try:
        body = client.post("/v1/forecasts", json=dict(REQ, model_id=mid)).json()
        assert any(a["field"] == "clipping" for a in body["assumptions"])
        for f in body["forecasts"]:
            assert f["value"] == 0 and f["lower"] == 0 and f["lower"] <= f["value"] <= f["upper"]
        ec = client.post("/v1/expected-consumption", json=ec_req).json()
        assert set(ec["expected"]["values"]) == {0.0} and any(a["field"] == "clipping" for a in ec["assumptions"])

        _flag(env, mid, False)                                           # a target that can be negative
        body = client.post("/v1/forecasts", json=dict(REQ, model_id=mid)).json()
        assert not any(a["field"] == "clipping" for a in body["assumptions"])
        assert all(f["value"] < 0 and f["lower"] < 0 for f in body["forecasts"])
        ec = client.post("/v1/expected-consumption", json=ec_req).json()
        assert max(ec["expected"]["values"]) < 0 and not any(a["field"] == "clipping" for a in ec["assumptions"])
    finally:
        _flag(env, mid, True)


def test_boolean_flags_stay_out_of_model_summaries(client, two_models):
    listed = client.get("/v1/models", params={"building_id": "b-syn"}).json()
    rows = listed["models"] if isinstance(listed, dict) else listed
    assert rows and all("target_nonnegative" not in m["metrics"] for m in rows)
    activated = client.post(f"/v1/models/{two_models[1]['model_id']}/activate").json()
    assert "target_nonnegative" not in activated["metrics"]


def test_flag_nonnegative_backfill_reads_the_training_split(two_models, env):
    from forecasting import experiments
    mid = two_models[0]["model_id"]
    env.execute("UPDATE ml.model SET metrics = metrics - 'target_nonnegative' WHERE id = %s", (mid,))
    assert experiments.flag_nonnegative("b-syn", "electric_power_total") is True
    assert env.execute("SELECT metrics->'target_nonnegative' FROM ml.model WHERE id = %s", (mid,)).fetchone()[0] is True


def test_clipped_bounds_are_what_evaluation_scores(two_models, env, monkeypatch):
    """With a forced negative prediction, the evaluated MAE and interval use the clipped values."""
    mid = two_models[1]["model_id"]
    _shift_models(monkeypatch)
    clipped = training.evaluate([mid], "test")["results"][0]["metrics"]
    env.execute("UPDATE ml.model SET metrics = metrics || '{\"target_nonnegative\": false}' WHERE id = %s", (mid,))
    raw = training.evaluate([mid], "test")["results"][0]["metrics"]
    env.execute("UPDATE ml.model SET metrics = metrics || '{\"target_nonnegative\": true}' WHERE id = %s", (mid,))
    assert clipped["test_h15_mae"] < raw["test_h15_mae"]              # predicting 0 beats predicting -48
    assert clipped["test_h15_interval_width"] <= raw["test_h15_interval_width"]
    assert clipped["test_h15_coverage"] >= raw["test_h15_coverage"]


def test_one_active_model_per_building_and_target(client, two_models, env):
    a, b = (m["model_id"] for m in two_models)
    hvac = _fake_model(env, "forecasting", "ACTIVE", {"target": "hvac_power"})
    try:
        assert client.post(f"/v1/models/{a}/activate").json()["status"] == "ACTIVE"
        assert client.post(f"/v1/models/{b}/activate").json()["status"] == "ACTIVE"
        status = dict(env.execute("SELECT id::text, status FROM ml.model WHERE id IN (%s, %s, %s)", (a, b, hvac)).fetchall())
        assert status == {a: "READY", b: "ACTIVE", hvac: "ACTIVE"}    # other target untouched
        with pytest.raises(psycopg.errors.UniqueViolation):          # the database enforces it too
            _fake_model(env, "forecasting", "ACTIVE", {"target": "hvac_power"})
        with pytest.raises(psycopg.errors.CheckViolation):           # an ACTIVE model must name its target
            _fake_model(env, "forecasting", "ACTIVE", {})
    finally:
        env.execute("DELETE FROM ml.model WHERE id = %s", (hvac,))


def test_other_modules_keep_one_active_model_per_building(env):
    first = _fake_model(env, "anomaly-detection", "ACTIVE", {"target": "a"})
    try:
        with pytest.raises(psycopg.errors.UniqueViolation):
            _fake_model(env, "anomaly-detection", "ACTIVE", {"target": "b"})
    finally:
        env.execute("DELETE FROM ml.model WHERE id = %s", (first,))

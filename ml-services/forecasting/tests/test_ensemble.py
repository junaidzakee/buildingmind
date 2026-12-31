"""Validation-selected ensemble: chosen on validation only, then served and scored like any model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from forecasting import ensemble, training

FAST_GRU = {"max_epochs": 2, "patience": 1, "sequence_steps": 8, "hidden": 8}


def test_averaging_regressor_reads_each_members_columns():
    class Const:
        def __init__(self, v, cols):
            self.v, self.cols = v, cols

        def predict(self, X):
            assert list(X.columns) == self.cols
            return np.full(len(X), self.v)
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    model = ensemble.AveragingRegressor([(Const(1.0, ["a"]), ["a"]), (Const(3.0, ["a", "b"]), ["a", "b"])])
    assert model.predict(X).tolist() == [2.0, 2.0]


def test_ensemble_is_chosen_on_validation_then_served_and_scored(env, monkeypatch):
    ctx = "ENERGY_WEATHER_KNOWN"
    for alg, cfg in (("linear", {}), ("random_forest", {"n_estimators": 20}), ("gru", FAST_GRU)):
        training.train({"building_id": "b-syn", "algorithm": alg,
                        "config": {"context_set": ctx, "horizons": [15, 1440], **cfg}})
    ends = []
    real = ensemble.load_frame

    def spy(conn, building_id, start, end, **options):
        ends.append(pd.Timestamp(end))
        return real(conn, building_id, start, end, **options)
    monkeypatch.setattr(ensemble, "load_frame", spy)
    model = ensemble.build("b-syn", "electric_power_total", ctx, horizons=(15, 1440))
    assert ends and max(ends) <= pd.Timestamp("2022-02-20T00:00Z")      # never past validation
    m = model["metrics"]
    for h in (15, 1440):
        k = int(m[f"ens_h{h}_k"])
        assert 1 <= k <= 3 and len(model["members"][str(h)]) == k
        tried = {kk: m[f"ens_h{h}_val_mae_k{kk}"] for kk in (1, 2, 3)}
        assert tried[k] == min(tried.values())                          # the chosen k is the best on validation
        assert m[f"val_h{h}_mae"] == pytest.approx(tried[k], abs=1e-6)
    assert model["algorithm"] == "ensemble" and model["feature_set"] == ctx

    scored = training.evaluate([model["model_id"]], "test")["results"][0]["metrics"]
    assert scored["test_h15_mae"] > 0 and 0 <= scored["test_h1440_coverage"] <= 1
    from forecasting.main import app
    body = TestClient(app).post("/v1/forecasts", json={
        "building_id": "b-syn", "target": "electric_power_total", "issue_time": "2022-02-25T08:00:00Z",
        "horizons_min": [15, 1440], "context_set": None, "include_intervals": True,
        "model_id": model["model_id"]}).json()
    assert [f["horizon_min"] for f in body["forecasts"]] == [15, 1440]
    assert all(f["lower"] <= f["value"] <= f["upper"] for f in body["forecasts"])

    from bm_common import db                                             # not adopted: never served by lookup
    from forecasting import registry
    with db.connect() as conn:
        found = registry.find(conn, "b-syn", "electric_power_total", ctx)
    assert found["algorithm"] != "ensemble"


def test_ensemble_needs_two_candidates(env, monkeypatch):
    with pytest.raises(ValueError):
        ensemble.build("b-syn", "electric_power_total", "ENERGY_ONLY_NOT_A_CONTEXT")   # no candidate
    ctx = "ENERGY_WEATHER_OCCUPANCY"
    ids = {training.train({"building_id": "b-syn", "algorithm": alg,
                           "config": {"context_set": ctx, "horizons": hs}})["model_id"]
           for alg, hs in (("linear", [15, 1440]), ("random_forest", [15]))}
    real = ensemble.candidates
    monkeypatch.setattr(ensemble, "candidates",                                        # just these two
                        lambda *args: [r for r in real(*args) if r["model_id"] in ids])
    with pytest.raises(ValueError, match="h=1440"):                                    # only one has h=1440
        ensemble.build("b-syn", "electric_power_total", ctx, horizons=(1440,))

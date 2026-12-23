"""ENERGY_WEATHER_KNOWN: weather observed up to the issue time only (S1 phase C), and the
measured-only MAE."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecasting import ABLATION_CONTEXTS, CONTEXT_SETS, features, training


def _frame(n=1500):
    idx = pd.date_range("2022-01-01T00:00Z", periods=n, freq="15min")
    rng = np.random.default_rng(1)
    return pd.DataFrame({"electric_power_total": 1 + rng.random(n), "outdoor_temperature": rng.normal(5, 3, n),
                         "solar_irradiance": np.clip(rng.normal(200, 150, n), 0, None)}, index=idx)


@pytest.mark.parametrize("h", [15, 60, 1440])
def test_known_weather_uses_nothing_after_the_issue_time(h):
    frame = _frame()
    t = frame.index[1000]
    base = features.build(frame, "electric_power_total", h, "ENERGY_WEATHER_KNOWN", "UTC", set()).X.loc[t]
    future = frame.copy()
    future.loc[future.index > t, ["outdoor_temperature", "solar_irradiance"]] += 100.0   # change the future weather
    after = features.build(future, "electric_power_total", h, "ENERGY_WEATHER_KNOWN", "UTC", set()).X.loc[t]
    pd.testing.assert_series_equal(base, after)                                        # row t is unchanged
    perfect = features.build(future, "electric_power_total", h, "ENERGY_WEATHER", "UTC", set()).X.loc[t]
    assert perfect["outdoor_temperature_at_target"] != base["outdoor_temperature_now"]  # the upper bound does look ahead
    assert not any(c.endswith("_at_target") for c in base.index)
    assert ("outdoor_temperature_target_time_yesterday" in base.index) == (h < 1440)


def test_known_weather_states_its_assumption_and_the_ablation_default_is_unchanged():
    fs = features.build(_frame(), "electric_power_total", 60, "ENERGY_WEATHER_KNOWN", "UTC", set())
    assert any("observed up to the issue time" in a["reason"] for a in fs.assumptions)
    assert ABLATION_CONTEXTS == ("ENERGY_ONLY", "ENERGY_WEATHER", "ENERGY_WEATHER_OCCUPANCY")
    assert "ENERGY_WEATHER_KNOWN" in CONTEXT_SETS


def test_known_weather_model_trains_and_reports_measured_only_mae(env):
    model = training.train({"building_id": "b-syn", "algorithm": "linear",
                            "config": {"context_set": "ENERGY_WEATHER_KNOWN", "horizons": [15, 1440]}})
    m = training.evaluate([model["model_id"]], "test")["results"][0]["metrics"]
    assert m["test_h15_mae_measured"] == pytest.approx(m["test_h15_mae"], abs=1e-6)   # synthetic data: all measured
    assert model["feature_set"] == "ENERGY_WEATHER_KNOWN"


def test_measured_only_mae_leaves_out_gap_filled_targets(env, monkeypatch):
    # random forest: the previous test's linear model may share this second's version string
    model = training.train({"building_id": "b-syn", "algorithm": "random_forest",
                            "config": {"context_set": "ENERGY_WEATHER_KNOWN", "horizons": [15], "n_estimators": 10}})
    real = training.target_quality
    errors = {}

    def half_gap_filled(*args):
        q = real(*args)
        q[q.index.hour < 12] = 1.0   # mornings are gap-filled
        return q
    monkeypatch.setattr(training, "target_quality", half_gap_filled)
    real_report = training.regression_report

    def spy(y, pred, naive):        # keep the served errors to recompute the measured-only MAE
        errors["e"] = pd.Series(np.abs(y.to_numpy() - np.asarray(pred)), index=y.index)
        return real_report(y, pred, naive)
    monkeypatch.setattr(training, "regression_report", spy)
    m = training.evaluate([model["model_id"]], "test")["results"][0]["metrics"]
    e = errors["e"]
    afternoon = (e.index + pd.Timedelta(minutes=15)).hour >= 12
    assert 0 < afternoon.sum() < len(e)
    assert m["test_h15_mae_measured"] == pytest.approx(e[afternoon].mean(), abs=1e-9)
    assert m["test_h15_mae"] == pytest.approx(e.mean(), abs=1e-6)

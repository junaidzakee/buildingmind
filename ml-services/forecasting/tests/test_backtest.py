"""Rolling-origin backtest: fold boundaries, the significance test, and that the test year is
never read."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bm_common.settings import get_settings
from forecasting import backtest, data, training

FAST_GRU = {"max_epochs": 2, "patience": 1, "sequence_steps": 8, "hidden": 8}


def test_origins_split_the_validation_year_into_whole_day_blocks():
    s, e = pd.Timestamp("2021-07-01T00:00Z"), pd.Timestamp("2022-07-01T00:00Z")
    cuts = backtest.origins(s, e, 4)
    assert cuts[0] == s and cuts[-1] == e and len(cuts) == 5
    assert all(c == c.floor("D") for c in cuts) and all(b > a for a, b in zip(cuts, cuts[1:]))
    with pytest.raises(ValueError):
        backtest.origins(s, s + pd.Timedelta(days=2), 4)


def test_holm_adjustment():
    assert backtest.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    out = backtest.holm([0.2, float("nan")])
    assert out[0] == pytest.approx(0.2) and np.isnan(out[1])


def test_diebold_mariano_separates_real_differences_from_noise():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 300)
    _, p_same = backtest.diebold_mariano(noise)                      # mean zero: no difference
    _, p_diff = backtest.diebold_mariano(noise + 0.5)                # A clearly worse than B
    stat, _ = backtest.diebold_mariano(noise + 0.5)
    assert p_same > 0.05 and p_diff < 1e-6 and stat > 0
    # autocorrelated differences are not over-confident: an AR(1) series with mean zero
    ar = np.zeros(300)
    for t in range(1, 300):
        ar[t] = 0.8 * ar[t - 1] + rng.normal()
    assert backtest.diebold_mariano(ar)[1] > 0.01
    assert np.isnan(backtest.diebold_mariano(np.ones(5))[1])        # too few days


def test_backtest_never_reads_the_test_year_and_stores_cv_metrics(env, monkeypatch):
    model = training.train({"building_id": "b-syn", "algorithm": "linear",
                            "config": {"context_set": "ENERGY_WEATHER", "horizons": [15]}})
    seen = []
    real = data.load_frame

    def spy(conn, building_id, start, end, **options):
        seen.append(pd.Timestamp(end))
        return real(conn, building_id, start, end, **options)
    monkeypatch.setattr(backtest, "load_frame", spy)
    fitted = []
    real_fit = backtest.algorithms.fit

    def fit_spy(name, X, y, config, h, seed=42):
        fitted.append((name, seed, (X.index + pd.Timedelta(minutes=h)).max()))
        return real_fit(name, X, y, config, h, seed=seed)
    monkeypatch.setattr(backtest.algorithms, "fit", fit_spy)

    res = backtest.run("b-syn", "electric_power_total", "ENERGY_WEATHER", ["linear", "random_forest", "gru"],
                       horizons=(15,), folds=2, seeds=(1, 2), configs={"gru": FAST_GRU})
    va_start, va_end = pd.Timestamp("2022-02-10T00:00Z"), pd.Timestamp("2022-02-20T00:00Z")
    assert seen and max(seen) <= va_end                               # test split starts at va_end
    cuts = [pd.Timestamp(c) for c in res["origins"]]
    assert cuts[0] == va_start and cuts[-1] == va_end
    # linear once per fold, the others once per seed and fold; labels stay before the origin
    assert sorted({(n, s) for n, s, _ in fitted}) == [("gru", 1), ("gru", 2), ("linear", 1),
                                                       ("random_forest", 1), ("random_forest", 2)]
    assert sum(1 for n, _, _ in fitted if n == "linear") == 2
    per_fold = len(fitted) // 2                                        # fits run fold by fold
    for i, (_, _, last) in enumerate(fitted):
        assert last < cuts[i // per_fold]                              # no label at or after its fold's origin
    out = res["horizons"]["15"]
    assert set(out["models"]) == {"linear", "random_forest", "gru"} and out["best"] in out["models"]
    for name, m in out["models"].items():
        assert m["mae"] > 0 and len(m["fold_mae"]) == 2
        assert ("dm_p_holm_vs_best" in m) == (name != out["best"])
    assert out["models"]["linear"]["mae_seed_sd"] == 0.0 and out["models"]["random_forest"]["seeds"] == 2
    assert out["deep_vs_classical"]["deep"] == "gru"
    stored = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (model["model_id"],)).fetchone()[0]
    assert stored["cv_h15_mae"] == pytest.approx(out["models"]["linear"]["mae"])
    assert stored["cv_protocol"] == backtest.PROTOCOL and stored["cv_h15_best"] == out["best"]
    assert set(out["models"]["random_forest"]["seed_mae"]) == {"1", "2"}

    # a re-run replaces earlier cv_ keys; other contexts and retired models are untouched
    env.execute("UPDATE ml.model SET metrics = metrics || '{\"cv_h15_stale\": 1}' WHERE id = %s", (model["model_id"],))
    other = training.train({"building_id": "b-syn", "algorithm": "linear",
                            "config": {"context_set": "ENERGY_ONLY", "horizons": [15]}})
    retired = training.train({"building_id": "b-syn", "algorithm": "random_forest",
                              "config": {"context_set": "ENERGY_WEATHER", "horizons": [15], "n_estimators": 5}})
    env.execute("UPDATE ml.model SET status = 'RETIRED' WHERE id = %s", (retired["model_id"],))
    backtest.run("b-syn", "electric_power_total", "ENERGY_WEATHER", ["linear", "random_forest"],
                 horizons=(15,), folds=2, seeds=(1, 2))
    again = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (model["model_id"],)).fetchone()[0]
    assert "cv_h15_stale" not in again and "cv_h15_mae" in again
    for mid in (other["model_id"], retired["model_id"]):
        m = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (mid,)).fetchone()[0]
        assert not any(k.startswith("cv_") for k in m)
    saved = json.loads((get_settings().artefact_root / stored["cv_artefact"]).read_text())
    assert set(saved["horizons"]["15"]["daily_loss"]) == {"linear", "random_forest", "gru"}

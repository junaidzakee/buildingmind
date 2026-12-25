"""Rolling-origin backtest and whole-day comparison."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bm_common.settings import get_settings
from occupancy import algorithms, backtest, training
from tests.conftest import SPLIT
from tests.test_closed_test_period import requested  # noqa: F401 - function fixture

VA_START, VA_END = (pd.Timestamp(SPLIT["validation"][k]) for k in ("start", "end"))
LAGS = ("linear", "CALENDAR_LAGS")


def test_origins_are_whole_days_over_the_validation_year():
    cuts = backtest.origins(pd.Timestamp("2021-07-01T00:00Z"), pd.Timestamp("2022-07-01T00:00Z"), 4)
    assert [str(c.date()) for c in cuts] == ["2021-07-01", "2021-09-30", "2021-12-30", "2022-03-31", "2022-07-01"]
    assert all(c == c.floor("D") for c in cuts)
    with pytest.raises(ValueError):
        backtest.origins(pd.Timestamp("2021-07-01T00:00Z"), pd.Timestamp("2021-07-02T00:00Z"), 4)


def test_statistics_match_a_hand_calculation():
    """d = 1, 3, 1, 3, 1, 3, 1, 3, 1, 3: mean 2, deviations -1, +1, ... For n = 10 the lag is 2.
    Autocovariances: 10/10 = 1, -9/10, 8/10. Newey-West: 1 + 2(2/3)(-0.9) + 2(1/3)(0.8) = 1/3.
    DM = 2 / sqrt(1/30) = 10.9545; correction sqrt((10 + 1 - 4 + 2/10) / 10) = sqrt(0.72)."""
    statistic, p = backtest.diebold_mariano(np.array([1.0, 3.0] * 5))
    assert statistic == pytest.approx(2 * np.sqrt(30) * np.sqrt(0.72)) and statistic == pytest.approx(9.2952, abs=1e-4)
    assert p == pytest.approx(2 * stats.t.sf(9.2952, 9), rel=1e-3)
    assert backtest.diebold_mariano(np.array([-1.0, -3.0] * 5))[0] == pytest.approx(-statistic)
    # 0.01 x 3; then 0.03 x 2; then 0.04 x 1, raised to the previous 0.06
    assert backtest.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_zones_of_a_day_count_as_one_observation():
    index = pd.DatetimeIndex(["2022-01-01T00:00Z", "2022-01-01T00:00Z", "2022-01-02T10:00Z"])
    assert backtest.daily(pd.Series([0.0, 1.0, 3.0], index=index)).tolist() == [0.5, 3.0]


def test_the_plan_is_the_three_fixed_questions():
    p = backtest.plan(("gru", "CALENDAR_LAGS"), ("linear", "WITH_TEMPERATURE"), ("gru", "CALENDAR_LAGS"),
                      ("CALENDAR_HOLIDAYS", "WITH_TEMPERATURE"))
    assert [(c["question"], c["a"], c["b"]) for c in p] == [
        ("H3", ("gru", "CALENDAR_LAGS"), ("linear", "WITH_TEMPERATURE")),
        ("H4", ("linear", "CALENDAR_HOLIDAYS"), ("linear", "CALENDAR_LAGS")),
        ("H4", ("linear", "WITH_TEMPERATURE"), ("linear", "CALENDAR_LAGS")),
        ("chosen against persistence", ("gru", "CALENDAR_LAGS"), "persistence")]


def test_no_label_crosses_an_origin_and_the_test_period_is_never_loaded(env, monkeypatch, requested):  # noqa: F811
    training.train({"building_id": "b-room", "algorithm": "linear", "config": {"horizons": [60]}})
    fits: list[tuple[pd.Timestamp, int, int]] = []
    real = algorithms.fit_presence

    def spy(algorithm, X, y, issue, h, config, seed=42):
        fits.append(((issue + pd.Timedelta(minutes=h)).max(), h, seed))
        return real(algorithm, X, y, issue, h, config, seed=seed)

    monkeypatch.setattr(algorithms, "fit_presence", spy)
    monkeypatch.setattr(backtest, "diebold_mariano", lambda d: (0.0, 1.0))      # the seeded period has 10 days
    forest = ("random_forest", "CALENDAR_LAGS")
    comparisons = [{"question": "q", "a": LAGS, "b": backtest.PERSISTENCE}, {"question": "q", "a": forest, "b": LAGS}]
    out = backtest.run("b-room", comparisons, horizons=(60, 1440), folds=2, seeds=(1, 2), configs={"random_forest": {"n_estimators": 5}})

    assert requested and max(requested) <= VA_END
    cuts = [pd.Timestamp(c) for c in out["origins"]]
    assert cuts[0] == VA_START and cuts[-1] == VA_END
    for h in (60, 1440):
        last = [t for t, fh, _ in fits if fh == h]
        assert len(last) == 2 * (1 + 2)                                     # folds x (linear once, forest per seed)
        assert max(last[:3]) < cuts[0] and cuts[0] <= max(last[3:]) < cuts[1]   # expanding, never past the origin
    stored = json.loads((get_settings().artefact_root / out["artefact"]).read_text())
    assert stored["comparisons"] == out["comparisons"] and len(out["comparisons"]) == 4
    rows = np.load((get_settings().artefact_root / out["artefact"]).with_suffix(".npz"))
    issue, y, p = rows["h60|issue"], rows["h60|target"], rows["h60|random_forest:CALENDAR_LAGS"]
    assert issue.min() >= VA_START.tz_localize(None) and issue.max() + np.timedelta64(60, "m") < VA_END.tz_localize(None)
    table = out["horizons"]["60"]["models"]["random_forest:CALENDAR_LAGS"]
    assert table["brier"] == pytest.approx(np.mean((p - y[:, None]) ** 2)) and table["seed_sd"] > 0
    metrics = env.execute("""SELECT metrics FROM ml.model WHERE algorithm = 'linear' AND building_id = 'b-room' AND
                              feature_set = 'CALENDAR_LAGS' AND status = 'READY' ORDER BY created_at DESC LIMIT 1""").fetchone()[0]
    assert metrics["cv_h60_presence_brier"] == pytest.approx(out["horizons"]["60"]["models"]["linear:CALENDAR_LAGS"]["brier"])


def test_registered_models_are_compared_over_whole_days(trained, env, requested):  # noqa: F811
    a, b = trained[("linear", "CALENDAR_LAGS")], trained[("xgboost", "WITH_SENSORS")]
    out = backtest.compare_days("b-room", [a["model_id"], b["model_id"]])
    assert max(requested) <= VA_END
    against = {(r["b"], r["horizon"]): r for r in out}
    r = against["persistence", 60]
    assert r["difference"] == pytest.approx(a["metrics"]["val_h60_presence_brier"] - a["metrics"]["val_h60_persistence_presence_brier"])
    assert r["low"] < r["difference"] < r["high"] and r["days"] == 10
    r = against["xgboost:WITH_SENSORS", "mean"]
    assert r["difference"] == pytest.approx(np.mean([a["metrics"][f"val_h{h}_presence_brier"] - b["metrics"][f"val_h{h}_presence_brier"]
                                                     for h in (15, 30, 60, 1440)]))


def test_the_command_runs_the_fixed_plan(monkeypatch):
    from tests.test_closed_test_period import run
    seen = {}
    monkeypatch.setattr(backtest, "run", lambda building, comparisons: seen.update(b=building, c=comparisons)
                        or {"origins": [], "horizons": {}, "comparisons": [], "seconds": 0, "artefact": "x"})
    run(monkeypatch, "backtest", "--building", "b-room", "--chosen", "gru:CALENDAR_LAGS", "--classical", "linear:CALENDAR_LAGS",
        "--deep", "gru:CALENDAR_LAGS", "--new-feature-sets", "WITH_TEMPERATURE")
    assert seen["b"] == "b-room" and seen["c"] == backtest.plan(
        ("gru", "CALENDAR_LAGS"), LAGS, ("gru", "CALENDAR_LAGS"), ("WITH_TEMPERATURE",))
    with pytest.raises(SystemExit):
        run(monkeypatch, "backtest", "--building", "b-room", "--chosen", "gru", "--classical", "linear:CALENDAR_LAGS",
            "--deep", "gru:CALENDAR_LAGS")

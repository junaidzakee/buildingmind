"""LSTM and GRU: PyTorch in a helper process, gaps marked, nothing after the issue time."""

from __future__ import annotations

import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from bm_common import db, registry
from bm_common.jobs import JobContext, PermanentJobError
from bm_common.metrics import mae
from bm_common.problems import ApiError
from occupancy import algorithms, deep, features, training, worker
from tests.test_phase1_regression import active, ask, gap
from tests.test_prediction_reporting import assumptions

QUICK = {"max_epochs": 2, "patience": 1}


def patterned(n: int = 3000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Occupied for 6 steps, empty for 6, and so on; the target is 3 steps ahead. The current value
    alone says nothing about it (half of the targets differ), the recent sequence says everything."""
    s = pd.Series(((np.arange(n + 40) + seed * 5) // 6 % 2).astype(float))
    X = pd.DataFrame({f"presence_seq_{i:03d}": s.shift(i) for i in range(deep.SEQUENCE_STEPS)})
    X["presence_lag_0"] = s
    y = s.shift(-3)
    keep = X.notna().all(axis=1) & y.notna()
    return (X[keep].reset_index(drop=True), y[keep].to_numpy(),
            pd.Series(pd.date_range("2022-01-01", periods=int(keep.sum()), freq="15min", tz="UTC")))


@pytest.mark.parametrize("kind", deep.KINDS)
def test_learns_a_pattern_that_only_the_sequence_shows(kind):
    X, y, issue = patterned()
    Xt, yt, _ = patterned(seed=1)
    model, info = algorithms.fit_presence(kind, X, y, issue, 15, {"batch_size": 32, "learning_rate": 0.01})
    prob = algorithms.presence_prob(model, Xt)
    assert np.mean((prob - yt) ** 2) < 0.05 and prob.min() >= 0 and prob.max() <= 1     # guessing scores 0.25
    assert 1 <= info["presence_epochs"] <= 30 and info["presence_parameters"] > 0


def test_counts_are_fitted_as_a_change_from_now():
    X, _, issue = patterned()
    now = np.random.default_rng(0).poisson(5, len(X)).astype(float)
    X = X.assign(count_lag_0=now, **{f"count_seq_{i:03d}": now for i in range(deep.SEQUENCE_STEPS)})
    y = now + 3 * X["presence_seq_000"].to_numpy()
    model, _ = algorithms.fit_count("gru", X, y, issue, 15, {"batch_size": 32, "learning_rate": 0.01}, method="median_change")
    assert isinstance(model, algorithms.ChangeCount) and mae(y, algorithms.count_pred(model, X)) < 0.3


def test_same_seed_same_result_even_in_a_new_helper():
    X, y, issue = patterned(1200)
    first = algorithms.presence_prob(algorithms.fit_presence("lstm", X, y, issue, 15, QUICK)[0], X)
    deep._HELPER._proc.kill()
    deep._HELPER._proc.wait()
    again = algorithms.presence_prob(algorithms.fit_presence("lstm", X, y, issue, 15, QUICK)[0], X)
    other = algorithms.presence_prob(algorithms.fit_presence("lstm", X, y, issue, 15, QUICK, seed=43)[0], X)
    assert np.array_equal(first, again) and not np.array_equal(first, other)


def test_validation_rows_cannot_reach_the_epoch_choice(monkeypatch):
    """Early stopping sees the last 15% of the training rows, a day after the rows it fits on."""
    seen = {}
    real = deep.DeepNet.fit
    monkeypatch.setattr(deep.DeepNet, "fit", lambda self, X, y, fit, stop: seen.update(fit=fit, stop=stop, n=len(X))
                        or real(self, X, y, fit, stop))
    X, y, issue = patterned(1200)
    algorithms.fit_presence("gru", X, y, issue, 15, QUICK)
    assert seen["n"] == len(X) and seen["stop"].mean() == pytest.approx(0.15, abs=0.01)
    assert issue[seen["stop"]].min() - issue[seen["fit"]].max() > pd.Timedelta(days=1)


def test_a_gap_is_marked_never_passed_off_as_empty():
    X, y, issue = patterned(1200)
    model, _ = algorithms.fit_presence("gru", X, y, issue, 15, QUICK)
    row = X.iloc[[0]].assign(presence_seq_003=0.0)
    unknown = row.assign(presence_seq_003=np.nan)
    a, b = model.arrays(row)[0][0], model.arrays(unknown)[0][0]
    at = deep.SEQUENCE_STEPS - 1 - 3                   # oldest first; channels: value, missing
    assert a[at].tolist() == [0.0, 0.0] and b[at].tolist() == [0.0, 1.0]
    assert np.array_equal(np.delete(a, at, axis=0), np.delete(b, at, axis=0))


def test_load_and_predict_in_a_fresh_process(tmp_path):
    X, y, issue = patterned(1200)
    model, _ = algorithms.fit_presence("lstm", X, y, issue, 15, QUICK)
    joblib.dump((model, X), tmp_path / "m.joblib")
    np.save(tmp_path / "expected.npy", algorithms.presence_prob(model, X))
    code = ("import sys, joblib, numpy as np\nfrom occupancy import algorithms\n"
            f"m, X = joblib.load(r'{tmp_path / 'm.joblib'}')\n"
            f"assert np.array_equal(algorithms.presence_prob(m, X), np.load(r'{tmp_path / 'expected.npy'}'))\n"
            "assert 'xgboost' in sys.modules and 'torch' not in sys.modules\nprint('same')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "same", out.stderr
    assert all(isinstance(v, np.ndarray) for v in model.state.values())


def test_a_crashed_helper_is_reported_and_replaced(monkeypatch):
    X, y, issue = patterned(1200)
    model, _ = algorithms.fit_presence("gru", X, y, issue, 15, QUICK)
    expected = algorithms.presence_prob(model, X)
    monkeypatch.setitem(deep.CALL_TIMEOUT, "predict", 0.0)      # killed during the call
    with pytest.raises(deep.HelperError):
        algorithms.presence_prob(model, X)
    monkeypatch.undo()
    assert np.array_equal(algorithms.presence_prob(model, X), expected)
    deep._HELPER._proc.kill()                                   # died between two calls
    deep._HELPER._proc.wait()
    assert np.array_equal(algorithms.presence_prob(model, X), expected)


def test_a_failed_network_is_not_trained_again(monkeypatch):
    def broken(*a, **k):
        raise deep.HelperError("out of memory")

    monkeypatch.setattr(training, "train", broken)
    with pytest.raises(PermanentJobError):
        worker.handle_train(JobContext({"id": "x", "job_type": "occupancy.train", "payload": {}}, "w"))


@pytest.fixture(scope="module")
def mixed(session_env):
    """One bundle, trained and served in this process: an LSTM for presence, XGBoost for counts."""
    return training.train({"building_id": "b-room", "algorithm": "lstm",
                           "config": {"horizons": [15, 60], "count_algorithm": "xgboost", **QUICK}})


def test_xgboost_and_a_network_in_one_service_process(mixed, env):
    with db.connect() as conn:
        row = registry.get(conn, "occupancy-comfort", mixed["model_id"])
    assert row["algorithm"] == "lstm" and row["metrics"]["count_algorithm"] == "xgboost"
    with active(env, mixed["model_id"]):
        served = ask(horizons=[15, 60])
    assert all(p["count"] >= 0 and 0 <= p["presence_prob"] <= 1 for z in served["predictions"] for p in z["forecast"])
    assert "torch" not in sys.modules


def test_a_gap_in_the_sequence_is_reported_once(mixed, env):
    old = ("2022-02-14T00:00:00Z", "2022-02-14T00:30:00Z")      # 3 h before the issue time: no lag covers it
    with active(env, mixed["model_id"]), gap(env, "z-a", "occupancy_count", *old), gap(env, "z-a", "occupancy_presence", *old):
        found = assumptions(ask(horizons=[15, 60]))
    assert found["z-b"] == []
    entry, = found["z-a"]
    assert entry["field"] == "occupancy_last_8h"
    assert entry["reason"].startswith("gaps in the last 8 h; affects horizons 15, 60 min; marked as missing")


@pytest.mark.parametrize("h", [15, 1440])
def test_no_sequence_value_after_the_issue_time(h):
    index = pd.date_range("2022-02-01", periods=1500, freq="15min", tz="UTC")
    count = pd.Series(np.random.default_rng(0).poisson(1, 1500).astype(float), index=index)
    f = pd.DataFrame({"occupancy_count": count, "occupancy_presence": (count > 0) * 1.0,
                      "occupancy_count_measured": True, "occupancy_presence_measured": True})

    def X(frame):
        return features.build({"z": frame}, ["z"], h, "CALENDAR_LAGS", "UTC", True, inputs={"sequence": True}).X

    later = f.copy()
    later.iloc[1001:, :2] = 77.0
    pd.testing.assert_frame_equal(X(f).iloc[:1001], X(later).iloc[:1001])
    row = X(f).iloc[1000]
    assert [row[f"count_seq_{i:03d}"] for i in range(32)] == count.iloc[969:1001].tolist()[::-1]


def test_every_model_type_says_what_it_does_with_a_gap():
    X, y, issue = patterned(1200)
    said = {a: algorithms.missing_treatment(algorithms.fit_presence(a, X, y, issue, 15, QUICK if a in deep.KINDS else {})[0])
            for a in algorithms.ALGORITHMS}
    assert said["linear"] == said["random_forest"] == "filled with the training median"
    assert said["xgboost"] == "handled by the model as a missing value"
    assert said["lstm"] == said["gru"] == "marked as missing in the 8-h sequence, filled with the training median elsewhere"
    with pytest.raises(TypeError):
        algorithms.missing_treatment(object())


@pytest.mark.parametrize("config", [{"count_method": "poisson"}, {"max_epochs": 0}, {"n_estimators": 5}])
def test_invalid_network_settings_are_refused(config):
    with pytest.raises(ApiError):
        training.spec({"building_id": "b-room", "algorithm": "lstm", "config": config})

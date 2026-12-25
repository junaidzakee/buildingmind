"""Count methods, the count serving rule (research doc, section 8) and stored models without them."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from bm_common import db, registry
from bm_common.metrics import mae
from bm_common.problems import ApiError
from occupancy import algorithms, training, uncertainty
from tests.test_occupancy_comfort import assert_contract
from tests.test_phase1_regression import active, ask, forecasts, gap
from tests.test_prediction_reporting import RESPONSE

ISSUE = ("2022-02-14T03:00:00Z", "2022-02-14T03:15:00Z")


def sticky(n: int = 4000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Counts that mostly stay as they are; now and then a group arrives (a skewed change)."""
    rng = np.random.default_rng(seed)
    now = rng.poisson(3, n).astype(float)
    y = now + np.where(rng.random(n) < 0.2, rng.integers(5, 25, n), 0)
    X = pd.DataFrame({"count_lag_0": now, "presence_lag_0": (now > 0).astype(float), "noise": rng.normal(size=n)})
    return X, y, pd.Series(pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC"))


@pytest.mark.parametrize("algorithm", algorithms.CLASSICAL)
def test_median_methods_beat_the_mean_when_counts_mostly_stay(algorithm):
    X, y, issue = sticky()
    Xt, yt, _ = sticky(seed=1)
    score = {}
    for method in algorithms.COUNT_METHODS:
        presence, _ = algorithms.fit_presence(algorithm, X, (y > 0).astype(float), issue, 15, {})
        model, _ = algorithms.fit_count(algorithm, X, y, issue, 15, {}, method=method, presence=presence)
        pred = algorithms.count_pred(model, Xt)
        assert (pred >= 0).all()
        score[method] = mae(yt, pred)
    assert score["median"] < 0.8 * score["mean"] and score["median_change"] < 0.8 * score["mean"]


def test_a_change_needs_a_current_count():
    X, y, issue = sticky(1000)
    model, _ = algorithms.fit_count("linear", X, y, issue, 15, {}, method="median_change")
    unknown = X.iloc[:2].assign(count_lag_0=[np.nan, 4.0])
    assert np.isnan(algorithms.count_pred(model, unknown)).tolist() == [True, False]


def test_two_stage_is_zero_when_nobody_is_expected():
    X, y, issue = sticky(1000)
    y = np.where(X["noise"] > 0, y + 1, 0.0)
    presence, _ = algorithms.fit_presence("linear", X, (y > 0).astype(float), issue, 15, {})
    model, _ = algorithms.fit_count("linear", X, y, issue, 15, {}, method="two_stage", presence=presence)
    pred, prob = algorithms.count_pred(model, X), algorithms.presence_prob(presence, X)
    assert (pred[prob < 0.5] == 0).all() and (pred[prob >= 0.5] > 0).all()


def test_whole_days_are_resampled():
    """Ten days, each with one repeated value: 96 rows a day carry no more evidence than one."""
    days = np.repeat(np.arange(10), 96)
    value = np.repeat([-1.0, 1.0] * 5, 96) - 0.2
    mean, low, high = uncertainty.day_bootstrap({15: pd.Series(value, index=days)})
    once = uncertainty.day_bootstrap({15: pd.Series(value[::96], index=days[::96])})
    assert mean == pytest.approx(-0.2) and (low, high) == pytest.approx(once[1:])
    assert low == pytest.approx(-0.8, abs=0.11) and high == pytest.approx(0.4, abs=0.11)   # sd 1 / sqrt(10) x 1.96
    assert uncertainty.day_bootstrap({15: pd.Series([1.0], index=[0])})[1:] == (None, None)   # one day: no interval


def request(**config) -> dict:
    return {"building_id": "b-room", "algorithm": "linear", "config": {"horizons": [15, 60], **config}}


def bundle_of(model: dict) -> tuple[dict, dict]:
    with db.connect() as conn:
        row = registry.get(conn, "occupancy-comfort", model["model_id"])
    return row, registry.load(row)


def counts(response: dict) -> list[dict]:
    assert_contract(response, RESPONSE)
    return [p for z in response["predictions"] for p in z["forecast"]]


@pytest.fixture(scope="module")
def change_model(session_env):
    return training.train(request(count_method="median_change", count_algorithm="xgboost"))


def test_the_model_is_served_when_it_beats_persistence(change_model, env):
    row, bundle = bundle_of(change_model)
    m = row["metrics"]
    assert (m["count_method"], m["count_algorithm"], m["count_served"]) == ("median_change", "xgboost", "MODEL")
    assert m["val_count_mean_mae"] < m["val_persistence_count_mean_mae"]
    assert m["val_count_mean_mae"] == pytest.approx(np.mean([m[f"val_h{h}_count_mae"] for h in (15, 60)]))
    assert m["val_count_minus_persistence_low"] < m["val_count_minus_persistence"] < m["val_count_minus_persistence_high"]
    assert 0.8 < m["val_h15_count_coverage_other_days"] < 1 and m["val_h15_count_interval_width_other_days"] > 0
    with active(env, change_model["model_id"]):
        assert {p["count_method"] for p in counts(ask(horizons=[15, 60]))} == {"MODEL"}


def test_persistence_is_served_and_labelled_when_the_model_does_not_beat_it(env, monkeypatch):
    real = algorithms.count_pred
    monkeypatch.setattr(algorithms, "count_pred", lambda model, X: real(model, X) + 40)   # a useless count model
    model = training.train(request())
    monkeypatch.undo()
    row, bundle = bundle_of(model)
    assert row["metrics"]["count_served"] == "PERSISTENCE"
    now = env.execute("""SELECT o.value FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                              WHERE p.zone_id = 'z-a' AND p.point_type = 'occupancy_count' AND o.ts = %s""",
                          (ISSUE[0],)).fetchone()[0]
    with active(env, model["model_id"]):
        served = counts(ask(zones=["z-a"], horizons=[15, 60]))
    for p in served:
        lo, hi = bundle["models"][p["horizon_min"]]["persistence_q"]
        assert p["count"] == now and p["count_method"] == "PERSISTENCE"
        assert p["count_lower"] == pytest.approx(max(0, now + lo), abs=0.01)
        assert p["count_upper"] == pytest.approx(now + hi, abs=0.01)


def test_without_a_current_count_no_count_is_given_and_it_is_said(change_model, env):
    with active(env, change_model["model_id"]), gap(env, "z-a", "occupancy_count", *ISSUE):
        response = ask(zones=["z-a"], horizons=[15, 60])
    for p in counts(response):
        assert p["count"] is p["count_lower"] is p["count_upper"] is p["count_method"] is None
        assert 0 <= p["presence_prob"] <= 1
    said = {a["field"]: a["reason"] for a in response["predictions"][0]["assumptions"]}
    assert said["count"] == "no count at the issue time, so no count is predicted; affects horizons 15, 60 min"


def test_a_model_stored_before_count_methods_is_served_as_before(env):
    """The bundle layout of contract 1.1.0: no inputs, count_served or persistence_q."""
    model = training.train({"building_id": "b-room", "algorithm": "linear"})
    row, bundle = bundle_of(model)
    old = copy.deepcopy(bundle)
    for key in ("inputs", "count_served"):
        old.pop(key)
    for key in ("count_method", "count_algorithm"):
        old["spec"].pop(key)
    for part in old["models"].values():
        part.pop("persistence_q")
    with db.connect() as conn:
        stored = registry.save(conn, "occupancy-comfort", old, building_id="b-room", dataset_id=row["dataset_id"],
                               algorithm="linear", name="old-layout", version="v1", feature_set="CALENDAR_LAGS",
                               metrics={"kind": "occupancy"}, config={}, split="validation", job_id=None)
    with active(env, model["model_id"]):
        new = ask()
    with active(env, stored["model_id"]):
        served = ask()
    assert forecasts(served) == forecasts(new)
    assert {p["count_method"] for p in counts(served)} == {"MODEL"}
    assert training.evaluate([stored["model_id"]], "validation")["results"][0]["metrics"]["validation_h15_count_mae"] > 0


@pytest.mark.parametrize("config,field", [({"count_method": "mode"}, "config.count_method"),
                                          ({"count_algorithm": "nope"}, "config.count_algorithm")])
def test_unknown_count_options_are_refused(config, field):
    with pytest.raises(ApiError) as e:
        training.spec(request(**config))
    assert [x["field"] for x in e.value.errors] == [field]


def test_a_two_stage_count_model_does_not_depend_on_the_presence_algorithm(env):
    """Both stages use count_algorithm, so the model chosen in an experiment is the one that is registered."""
    alone = training.train(request(count_method="two_stage"))["metrics"]
    mixed = training.train({**request(count_method="two_stage", count_algorithm="linear"), "algorithm": "xgboost"})["metrics"]
    for h in (15, 60):
        assert mixed[f"val_h{h}_count_mae"] == alone[f"val_h{h}_count_mae"]
        assert mixed[f"val_h{h}_presence_brier"] != alone[f"val_h{h}_presence_brier"]

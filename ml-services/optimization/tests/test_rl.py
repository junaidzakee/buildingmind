"""The DQN/PPO investigation on made-up tables whose best action is known, and on the stand-in twin."""

import json

import numpy as np
import pandas as pd
import pytest

from bm_common.problems import ApiError
from optimization import clients, rl

BEST = len(rl.ACTIONS) - 1


def rows(n: int, seed: int = 0) -> list[dict]:
    """Halving both is best while the first input is positive; otherwise every action is infeasible but doing nothing."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x = rng.normal(size=5)
        ok = x[0] > 0
        out.append({"x": x.tolist(), "J": [0.6 - 0.02 * i for i in range(9)], "feasible": [i == 0 or bool(ok) for i in range(9)],
                    "saving": [3.0 * i for i in range(9)], "rule": 0})
    return out


def test_scores_count_infeasible_and_far_from_best_as_wrong():
    t = rl.Table([{**r, "feasible": [True] * 8 + [False]} for r in rows(4)])
    s = t.score(np.array([7, 6, 0, 8]))         # best, 0.02 above it, far from it, infeasible
    assert s["decision_accuracy_pct"] == 25.0 and s["infeasible_pct"] == 25.0 and s["acts_pct"] == 75.0
    assert s["mean_reward"] == pytest.approx((-0.46 - 0.48 - 0.6 - 1) / 4, abs=1e-4)


def test_missing_inputs_take_the_training_mean():
    train = rl.Table(rows(50))
    gap = rows(1)
    gap[0]["x"][2] = float("nan")
    assert rl.Table(gap, like=train).x[0, 2] == 0.0
    assert rl.Table(gap, like=train).mean is train.mean


def test_dqn_and_ppo_learn_when_to_act():
    pytest.importorskip("torch")
    train = rl.Table(rows(800))
    scores, nets = rl.compare(train, rl.Table(rows(300, seed=1), like=train), seeds=(1, 2))
    assert set(nets) == {"DQN-1", "DQN-2", "PPO-1", "PPO-2"}
    assert scores["exhaustive"]["decision_accuracy_pct"] == 100.0 and scores["never"]["infeasible_pct"] == 0.0
    for name in ("DQN", "PPO"):
        assert scores[name]["decision_accuracy_pct"]["min"] > 85, name
        assert scores[name]["mean_reward"]["min"] > max(scores["never"]["mean_reward"], scores["always_half"]["mean_reward"]), name


def test_times_of_training_and_comparison_do_not_overlap():
    train, test = rl.times("train"), rl.times("test")
    assert len(test) == 4 * 7 * 21 and len(train) == 366 * 7
    assert max(train) < min(test) and min(train) == pd.Timestamp("2019-07-01", tz="UTC")


STATE = {"weather": {"outdoor_temperature_degc": 10.0, "solar_irradiance_wm2": None}, "building": {"heating_power_kw": 1.0, "cooling_power_kw": 0.0},
         "zones": [{"zone_id": z, "air_temperature_degc": 21.0, "setpoint_degc": 21.0, "hvac_mode": "HEATING", "valve_position": 0.5,
                    "occupancy": {"presence": p}} for z, p in zip(rl.ZONES, (False, True))]}


def answer(building_id, start, horizon_min, candidates, store=False):
    results = []
    for c in candidates:
        acts = [a for a in c["actions"] if a["action_type"] != "NO_ACTION"]
        cut = sum(1 - a["value"] for a in acts) * 10
        results.append({"candidate_id": c["candidate_id"], "actions": c["actions"], "baseline": {"energy_kwh": 4.0}, "delta": {"energy_pct": -cut},
                        "result": {"energy_kwh": 4.0 * (1 - cut / 100), "comfort_violation_zone_h": 0.0}, "comfort": {}, "in_distribution": True, "zones": []})
    return {"results": results}


def test_a_row_holds_the_state_and_all_nine_answers(monkeypatch):
    monkeypatch.setattr(clients, "building_state", lambda b, at: STATE)
    monkeypatch.setattr(clients, "comfort_limits", lambda z, t: {})
    monkeypatch.setattr(clients, "simulate", answer)
    row = rl.one_time(pd.Timestamp("2020-01-06T08:00Z"))
    assert row["J"][0] == pytest.approx(0.6) and np.argmin(row["J"]) == BEST and row["saving"][BEST] == 10.0
    assert rl.ACTIONS[row["rule"]] == (0.5, 1.0)            # only the first zone is empty
    assert len(row["x"]) == 23 and np.isnan(row["x"][6])

    def refuse(code):
        def f(*_):
            raise ApiError(code, "no")
        return f
    monkeypatch.setattr(clients, "building_state", refuse("VALIDATION_FAILED"))
    assert rl.one_time(pd.Timestamp("2020-01-06T08:00Z")) is None
    monkeypatch.setattr(clients, "building_state", refuse("DEPENDENCY_UNAVAILABLE"))
    with pytest.raises(ApiError):
        rl.one_time(pd.Timestamp("2020-01-06T08:00Z"))


def test_the_result_is_recorded_as_a_finished_job(env, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from bm_common.settings import get_settings
    monkeypatch.setenv("BM_ARTEFACT_ROOT", str(tmp_path))
    get_settings.cache_clear()
    rl.path("train").parent.mkdir(parents=True)
    rl.path("train").write_text(json.dumps(rows(80)))
    rl.path("test").write_text(json.dumps(rows(40, seed=1)))
    result = rl.train_and_record(steps=20)
    stored = env.execute("SELECT status, result FROM ops.job WHERE job_type = 'optimization.rl'").fetchone()
    assert stored[0] == "SUCCEEDED" and stored[1] == result and len(list(rl.path("train").parent.glob("*.pt"))) == 10

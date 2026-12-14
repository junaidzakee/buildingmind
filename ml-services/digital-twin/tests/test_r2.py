"""Remediation step R2 (protocol m2.2, research doc 13.10): controller mode from the building meter.

Unit tests use small synthetic zones; database tests use the session's synthetic b-twin (meter = 20 x
summed valve heat, so its sign always agrees with the switch-over) and its frozen m2.1 control model,
which must stay untouched."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from twin import control, evaluation, rc
from tests.test_control import THERMAL, _zone

CTRL = {"kp": 0.5, "ki": 0.0, "u0": 0.1}


# ---------------------------------------------------------------- the meter mode

def test_meter_mode_uses_only_steps_before_t_and_marks_ambiguity():
    n = 600
    net = np.r_[np.full(200, 2.0), np.full(200, 0.02), np.full(200, -1.5)]
    mm = control.meter_mode(net)
    assert mm[0] == 0 and mm[47] == 0                                # fewer than 48 earlier steps
    assert mm[48] == 1 and mm[199] == 1 and mm[200] == 1             # step 200 sees only steps 104-199
    assert mm[300:400].tolist() == [0.0] * 100                       # near zero: ambiguous
    assert mm[599] == -1
    for t in (60, 250, 450, 599):                                    # nothing at or after t matters
        changed = net.copy()
        changed[t:] = -changed[t:] * 7 + 3
        assert control.meter_mode(changed)[t] == mm[t]
    conflict = np.tile(np.r_[np.full(8, 2.0), np.full(8, -1.5)], 20)  # heating and cooling in one day
    assert (control.meter_mode(conflict)[100:] == 0).all()
    gaps = np.full(200, 2.0)
    gaps[100:180] = np.nan                                           # only 16 present steps before 196
    assert control.meter_mode(gaps)[196] == 0 and control.meter_mode(gaps)[99] == 1


def _frame_with_mm(f: pd.DataFrame, mm: np.ndarray) -> pd.DataFrame:
    g = f.copy()
    g["Mm"] = mm
    return g


def test_controllers_without_the_flag_ignore_the_meter_mode():
    f = _zone(12, CTRL)
    rows = np.ones(len(f), bool)
    rng = np.random.default_rng(0)
    g = _frame_with_mm(f, rng.choice([-1.0, 0.0, 1.0], len(f)))
    r_f, r_g = control.runs(f, rows, 96, 8, "mixed"), control.runs(g, rows, 96, 8, "mixed")
    assert r_f.mm is None and r_g.mm is not None and len(r_f) == len(r_g)
    assert np.array_equal(control.replay(CTRL, "mixed", THERMAL, r_f), control.replay(CTRL, "mixed", THERMAL, r_g))
    for a, b in zip(control.closed_loop("1r1c", THERMAL, "mixed", CTRL, r_f), control.closed_loop("1r1c", THERMAL, "mixed", CTRL, r_g)):
        assert np.array_equal(a, b)
    flagged = {**CTRL, "meter_mode": 1.0}
    m = control.run_mode("mixed", THERMAL, r_g, flagged)
    clear = r_g.mm != 0
    assert (m[clear] == r_g.mm[clear][:, None]).all()                  # held over the run
    assert np.array_equal(m[~clear], control.mode("mixed", THERMAL, r_g.seg.Trm)[~clear])
    assert (control.run_mode("heating", THERMAL, r_g, flagged) == 1).all()


def _plant_zone(n_days: int = 90, seed: int = 4):
    """A mixed valve whose plant heats on alternate 30-day blocks regardless of the running mean (the
    switch-over is wrong there); the controller follows the plant's mode; the meter records it."""
    rng = np.random.default_rng(seed)
    n = n_days * 96
    hour = (np.arange(n) % 96) / 4
    To = 19 + 2 * np.sin(2 * np.pi * np.arange(n) / 96 / 20)              # running mean always above 15 degC
    Trm = pd.Series(To).rolling(96, min_periods=1).mean().to_numpy()
    plant = np.where((np.arange(n) // 2880) % 2 == 0, 1.0, -1.0)
    sp = 19.0 + 4.0 * ((hour // 6) % 2)                                       # 6-h setpoint steps: excitation
    T, u = np.empty(n), np.empty(n)
    t = 21.0
    for k in range(n):
        T[k] = t
        u[k] = np.clip(0.1 + 0.5 * plant[k] * (sp[k] - t), 0, 1)
        t = t + 0.02 * (To[k] - t) + plant[k] * u[k] * 0.3 + 0.0 + rng.normal(0, 0.003)
    f = pd.DataFrame({"To": To, "I": np.zeros(n), "Trm": Trm, "T": T, "Tmeas": T, "Tff": T, "u": u, "sp": sp},
                     index=pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC"))
    return f, plant * u * 2.0


def test_meter_mode_fit_recovers_a_controller_the_switch_over_cannot():
    f, net = _plant_zone()
    f["Mm"] = control.meter_mode(net)
    thermal = {"a": 0.02, "b": 0.0, "c": 0.3, "d": -0.02, "e": 0.0}          # switch-over at Trm 15: always "cooling"
    rows = np.ones(len(f), bool)
    r = control.runs(f, rows, 96, 24, "mixed")
    meter = control.fit("p", "setpoint", "mixed", thermal, r, meter_mode=True)
    plain = control.fit("p", "setpoint", "mixed", thermal, r)
    assert meter["params"]["meter_mode"] == 1.0 and "meter_mode" not in plain["params"]
    assert meter["params"]["kp"] == pytest.approx(0.5, rel=0.2)
    assert meter["train_valve_rmse"] < 0.5 * plain["train_valve_rmse"]
    states = evaluation.mode_states("mixed", thermal, r)
    assert set(states) <= set(evaluation.MODE_STATES) and (states == "clear_disagree").any()


# ---------------------------------------------------------------- the candidate on b-twin

def _rows(env):
    return env.execute("SELECT id, md5(m::text) FROM ml.model m ORDER BY id").fetchall()


@pytest.fixture()
def m22_approved(monkeypatch):
    """Test-only approval of the research protocol m2.2 (production default: none approved)."""
    from twin import control_training as ct
    monkeypatch.setattr(ct, "RESEARCH_TRAINING_APPROVED", frozenset({"m2.2"}))


def test_r2_spec_needs_a_base_model_and_a_mode_source(env, m22_approved):
    from bm_common.problems import ApiError
    from twin import control_training as ct
    with pytest.raises(ApiError) as exc:
        ct.spec({"building_id": "b-twin", "algorithm": "pi", "config": {"protocol": "m2.2"}})
    fields = {e["field"] for e in exc.value.errors}
    assert {"config.base_control_model_id", "config.mode_source"} <= fields
    with pytest.raises(ApiError):
        ct.spec({"building_id": "b-twin", "algorithm": "pi", "config": {"mode_source": "meter"}})


def test_r2_cross_validation_decides_without_touching_any_model(env, trained, control_m21_trained):
    before = _rows(env)
    result = evaluation.cross_validate("b-twin", control_m21_trained["model_id"], boot=50, r2=True)
    assert _rows(env) == before
    assert result["meta"]["stage"] == "R2"
    d = result["r2_decision"]
    assert set(d["checks"]) >= {"1_v1_average_at_least_2pct_lower", "3_criterion_interval_upper_within_6pct",
                                "4_plausible_in_both_directions"} and isinstance(d["passed"], bool)
    assert "V1: r2_meter_refit vs m21_refit" in result["comparisons"]
    assert f"{evaluation.CRITERION}: r2_meter_refit vs m21_refit" in result["comparisons"]
    for key, direction in result["directions"].items():
        for z in ("z-1r", "z-2r"):
            zr = direction["zones"][z]
            assert zr["r2_refit_params"]["meter_mode"] == 1.0
            assert set(zr["by_mode_state"]["V1"]) == set(evaluation.MODE_STATES)
            assert "r2_meter_mode_circular" in zr["direction"]["all"]
        assert "r2_meter_refit" in direction["power"]["metrics"]["E24_closed_loop"]
    assert evaluation.save(result).name.startswith("r2-cv-")


def test_r2_candidate_is_a_new_model_confirmed_once_and_test_scored_once(env, trained, control_m21_trained,
                                                                        m22_approved):
    from bm_common import db, registry
    from bm_common.problems import ApiError
    from twin import training
    base_id = control_m21_trained["model_id"]
    before = _rows(env)
    summary = training.train({"building_id": "b-twin", "algorithm": "pi",
                              "config": {"protocol": "m2.2", "mode_source": "meter", "base_control_model_id": base_id}})
    after = dict(_rows(env))
    assert all(after[i] == h for i, h in before)                            # every earlier row unchanged
    with db.connect() as conn:
        row = registry.get(conn, "digital-twin", summary["model_id"])
        base = registry.load(registry.get(conn, "digital-twin", base_id))
    b, m = registry.load(row), row["metrics"]
    assert m["protocol"] == "m2.2" and m["mode_source"] == "meter" and m["base_control_model_id"] == base_id
    assert b["base_control_model"]["sha256"] and b["meter"]["min_kw"] == control.METER_MODE_MIN_KW
    for z, p in b["zones"].items():
        assert p["structure"] == base["zones"][z]["structure"] and p["controller"]["meter_mode"] == 1.0
        assert p["base_controller"] == base["zones"][z]["controller"]
        assert f"{z}_val_valve_m21_rmse" in m and f"{z}_val_closed_loop_m21_rmse_24h" in m
    assert b["power"]["structure"] == base["power"]["structure"]
    assert b["power"]["fits"]["split"]["C_kwh_per_k"] == pytest.approx(base["power"]["fits"]["split"]["C_kwh_per_k"])
    assert "val_energy_model_closed_loop_m21_rmse_kwh_24h" in m
    assert row["status"] == ("READY" if b["confirmation"]["passed"] else "RETIRED")
    assert not any(k.startswith("test_") for k in m)
    if row["status"] == "RETIRED":
        with pytest.raises(ApiError, match="validation confirmation"):
            training.evaluate([summary["model_id"]], "test")
    else:
        out = training.evaluate([summary["model_id"]], "test")["results"][0]["metrics"]
        assert "test_valve_m21_rmse" in out and "test_meter_mode_clear_share" in out
        assert "test_energy_model_closed_loop_m21_rmse_kwh_24h" in out
        with pytest.raises(ApiError, match="already scored"):
            training.evaluate([summary["model_id"]], "test")
    assert all(dict(_rows(env))[i] == h for i, h in before)
    env.execute("UPDATE ml.model SET status = 'RETIRED' WHERE id = %s", (summary["model_id"],))

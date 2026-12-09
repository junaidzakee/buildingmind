"""S4 milestone 2: zone controllers, closed loop and HVAC thermal power.

Unit tests use small synthetic zones built here; database tests use the session's synthetic b-twin
(P-controlled valves, gain 0.6, switch-over at a 15 degC running mean, meter = 20 x summed valve heat)
and the milestone-1 thermal model trained on it, which must stay untouched."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from twin import control, rc

THERMAL = {"a": 0.02, "b": 0.4, "c": 0.6, "d": -0.04, "e": 0.01}         # switch-over at Trm 15 degC; sized to regulate
TRUE_PI = {"kp": 0.4, "ki": 0.15, "u0": 0.0}


def _zone(n_days: int = 40, ctrl: dict | None = TRUE_PI, seed: int = 3) -> pd.DataFrame:
    """One 1R1C zone with a mixed valve driven by control.step (the model's own controller law)."""
    rng = np.random.default_rng(seed)
    n = n_days * 96
    day = np.arange(n) / 96
    hour = (np.arange(n) % 96) / 4
    To = 14 + 10 * np.sin(2 * np.pi * day / 30) + 4 * np.sin(2 * np.pi * (hour - 9) / 24)
    I = np.clip(0.6 * np.sin(np.pi * (hour - 6) / 12), 0, None)
    Trm = pd.Series(To).rolling(96, min_periods=1).mean().to_numpy()
    sp = np.where((hour >= 6) & (hour < 20), 22.0, 19.0)
    T = np.empty(n)
    u = np.empty(n)
    t, Iint = 20.0, np.zeros(1)
    prev = np.array([1.0])
    for k in range(n):
        T[k] = t
        m = np.array([1.0 if Trm[k] < 15 else -1.0])
        uk, Iint = control.step(ctrl, m, prev, np.array([sp[k]]), np.array([t]), Iint)
        prev = m
        u[k] = uk[0]
        t = t + THERMAL["a"] * (To[k] - t) + THERMAL["b"] * I[k] + u[k] * (THERMAL["c"] + THERMAL["d"] * Trm[k]) \
            + THERMAL["e"] + rng.normal(0, 0.003)
    f = pd.DataFrame({"To": To, "I": I, "Trm": Trm, "T": T, "Tmeas": T, "Tff": T, "u": u, "sp": sp})
    return f


def test_closed_loop_on_the_measured_valve_is_the_open_loop_run():
    """Same start state, weather, setpoint and internal gains: only the valve differs."""
    f = _zone(20)
    rows = np.zeros(len(f), dtype=bool)
    rows[400:] = True
    r = control.runs(f, rows, 96, 8, "mixed")
    assert len(r) > 10
    for st, p in (("1r1c", THERMAL), ("2r2c", {"a": 0.006, "f": 0.12, "g": 0.03, "b": 0.3, "c": 0.12, "d": -0.008, "e": 0.004})):
        T_cl, u_cl = control.closed_loop(st, p, "mixed", None, r, measured_valve=True)
        assert np.array_equal(T_cl, rc.simulate(st, p, r.seg))
        assert np.array_equal(u_cl, r.seg.u)


def test_pi_controller_parameters_are_recovered_from_closed_loop_data():
    f = _zone(40)
    rows = np.ones(len(f), dtype=bool)
    r = control.runs(f, rows, 96, 24, "mixed")
    fit = control.fit("pi", "setpoint", "mixed", THERMAL, r)
    for k, v in TRUE_PI.items():
        assert fit["params"][k] == pytest.approx(v, rel=0.15, abs=0.01), (k, fit["params"])
    # saturated starts leave the integral state ambiguous, so even the true law does not replay exactly
    true_rmse = float(np.sqrt(np.mean((control.replay(TRUE_PI, "mixed", THERMAL, r) - r.seg.u) ** 2)))
    assert fit["train_valve_rmse"] < 1.5 * true_rmse
    pl = control.plausibility("pi", "mixed", "1r1c", THERMAL, fit["params"], fit["at_bounds"])
    assert pl["plausible"] and pl["closed_loop_stable"] and pl["integral_time_h"] == pytest.approx(0.4 / 0.15, rel=0.2)
    # the simulated closed loop reproduces the measured temperature (same law, same thermal model)
    Tcl, _ = control.closed_loop("1r1c", THERMAL, "mixed", fit["params"], control.runs(f, rows, 96, 96, "mixed"))
    r96 = control.runs(f, rows, 96, 96, "mixed")
    assert np.sqrt(np.nanmean((Tcl - r96.seg.Y) ** 2)) < 0.1


def test_integral_does_not_wind_up_while_saturated():
    ctrl = {"kp": 0.2, "ki": 0.3, "u0": 0.0}
    m = np.ones(1)
    I = np.zeros(1)
    for _ in range(500):                                  # 5 days 5 K too cold: valve pinned open
        u, I = control.step(ctrl, m, m, np.array([25.0]), np.array([20.0]), I)
        assert u[0] == 1.0
    assert ctrl["ki"] * I[0] <= 1.0 + 1e-12
    assert ctrl["ki"] * I[0] < 0.5                        # integration stopped once the valve saturated
    steps = 0
    while True:                                           # the zone overshoots by 0.5 K: the valve must leave 1 at once
        u, I = control.step(ctrl, m, m, np.array([25.0]), np.array([25.5]), I)
        steps += 1
        if u[0] < 1.0:
            break
    assert steps == 1
    # a naive integrator would hold the valve open for hours: (500 * 5 * 0.25) / 0.5 / 0.25 steps
    naive_I = 500 * 5 * 0.25
    assert ctrl["u0"] + ctrl["kp"] * -0.5 + ctrl["ki"] * naive_I > 1.0


def test_mode_change_resets_the_integral():
    ctrl = {"kp": 0.1, "ki": 0.2, "u0": 0.0}
    I = np.array([2.0])
    _, I2 = control.step(ctrl, np.array([-1.0]), np.array([1.0]), np.array([21.0]), np.array([21.0]), I)
    assert I2[0] == 0.0


def test_controller_plausibility_flags_missing_feedback_and_instability():
    ok = control.plausibility("p", "mixed", "1r1c", THERMAL, {"kp": 0.5, "ki": 0.0, "u0": 0.0}, [])
    assert ok["plausible"]
    none = control.plausibility("p", "mixed", "1r1c", THERMAL, {"kp": 0.0, "ki": 0.0, "u0": 0.3}, ["kp"])
    assert not none["gain_positive"] and not none["plausible"]
    # a huge gain overshoots every step: the linearised loop leaves the unit circle
    wild = control.plausibility("p", "mixed", "1r1c", THERMAL, {"kp": 4.9, "ki": 0.0, "u0": 0.0}, [])
    assert not wild["closed_loop_stable"] and not wild["plausible"]
    capped = control.plausibility("pi", "mixed", "1r1c", THERMAL, {"kp": 0.5, "ki": 2.0, "u0": 0.0}, ["ki"])
    assert capped["gains_at_upper_bound"] == ["ki"] and not capped["plausible"]


def test_setpoint_evidence_rule():
    many = {"n": 500.0, "rmse": 0.10}
    assert control.evidence(many, {"n": 500.0, "rmse": 0.20}) == "consistent"
    assert control.evidence({"n": 500.0, "rmse": 0.20}, {"n": 500.0, "rmse": 0.10}) == "not_consistent"
    assert control.evidence(many, {"n": 500.0, "rmse": 0.101}) == "inconclusive"
    assert control.evidence({"n": 50.0, "rmse": 0.01}, {"n": 50.0, "rmse": 0.5}) == "inconclusive"   # too few departures


def test_power_model_recovers_effective_capacity():
    rng = np.random.default_rng(1)
    q = rng.normal(0, 0.05, (2000, 3))
    P = (4.0 * q[:, 0] + 6.0 * q[:, 1] + 5.0 * q[:, 2]) / control.DT_H + 2.0 + rng.normal(0, 0.05, 2000)
    zone = control.fit_power(q, P, "per_zone")
    assert zone["C_kwh_per_k"] == pytest.approx([4.0, 6.0, 5.0], rel=0.02)
    assert zone["p0_kw"] == pytest.approx(2.0, abs=0.05)
    # capacities cannot go negative: a zone whose heat lowers the meter is pinned at zero (implausible)
    bad = control.fit_power(q, -P, "per_zone")
    assert bad["at_zero"]


def test_thermal_energy_is_heat_plus_heat_removed():
    P = np.array([[4.0, -4.0, 0.0, 2.0]])
    assert control.thermal_energy_kwh(P)[0] == pytest.approx((4 + 4 + 0 + 2) * 0.25)


# ---------------------------------------------------------------- database: synthetic b-twin

def _thermal(env, model_id):
    return env.execute("SELECT metrics, status, artefact_sha256 FROM ml.model WHERE id = %s", (model_id,)).fetchone()


def test_control_training_recovers_the_synthetic_controller_and_meter(env, trained, control_trained):
    from bm_common import db, registry
    with db.connect() as conn:
        row = registry.get(conn, "digital-twin", control_trained["model_id"])
    b = registry.load(row)
    m = row["metrics"]
    assert b["thermal_model_id"] == trained["model_id"] and m["thermal_model_id"] == trained["model_id"]
    assert set(b["zones"]) == {"z-1r", "z-2r"} and b["skipped"] == {"z-nov": "no valve"}
    for z in ("z-1r", "z-2r"):
        p = b["zones"][z]
        assert p["structure"] == "p", p["selection"]                 # the data were made by a P controller
        assert p["controller"]["kp"] == pytest.approx(0.6, rel=0.2), p["controller"]
        assert p["controller"]["u0"] < 0.05
        assert p["plausibility"]["plausible"] and p["plausibility"]["closed_loop_stable"]
        assert p["switch_over_trm_degc"] == pytest.approx(15.0, abs=2.0)
        # the synthetic setpoint schedule (21.5 / 19.5 degC) drives the valve
        assert p["setpoint_evidence"] == "consistent"
        for h in rc.HORIZONS:
            assert m[f"{z}_val_closed_loop_rmse_{h}"] < m[f"{z}_val_persistence_rmse_{h}"], (z, h)
            assert m[f"{z}_val_closed_loop_rmse_{h}"] < m[f"{z}_val_closed_loop_constant_ref_rmse_{h}"] + 1e-9, (z, h)
        # extrapolated interventions move the zone the right way
        for case in control_trained_cases():
            assert m[f"{z}_val_whatif_{case}_direction_ok_share"] > 0.95, (z, case)
    pw = b["power"]
    assert m["energy_basis"] == "HVAC_THERMAL" and pw["structure"] == "pooled"
    assert pw["fits"]["pooled"]["C_kwh_per_k"][0] == pytest.approx(5.0, rel=0.15)        # meter = 20 x q, q per 0.25 h
    assert m["val_power_selected_rmse_kw"] < m["val_power_weather_linear_rmse_kw"]
    assert m["val_energy_runs_24h"] > 0
    assert m["val_energy_model_closed_loop_rmse_kwh_24h"] < m["val_energy_persistence_yesterday_rmse_kwh_24h"]
    for case in ("setpoint_1k", "reduce_half", "off"):
        assert m[f"val_whatif_energy_{case}_mean_dE_kwh"] <= 0
    assert not any(k.startswith("test_") for k in m)


def control_trained_cases():
    return ("setpoint_1k", "reduce_half", "off")


def test_control_training_reads_nothing_after_validation(env, trained, monkeypatch):
    from twin import control_training, training
    seen = []
    real = control_training.load

    def spy(conn, info, start, end):
        seen.append(end)
        return real(conn, info, start, end)
    monkeypatch.setattr(control_training, "load", spy)
    training.train({"building_id": "b-twin", "algorithm": "pi", "config": {"thermal_model_id": trained["model_id"],
                                                                           "structures": ["p"]}})
    from tests.conftest import SPLIT
    assert seen and max(seen) <= pd.Timestamp(SPLIT["validation"]["end"])
    env.execute("UPDATE ml.model SET status = 'RETIRED' WHERE metrics ->> 'kind' = 'control' AND status = 'READY' "
                "AND id <> (SELECT id FROM ml.model WHERE metrics ->> 'kind' = 'control' ORDER BY trained_at LIMIT 1)")


def test_control_test_split_is_scored_once_and_the_thermal_model_is_untouched(env, trained, control_trained):
    from bm_common.problems import ApiError
    from twin import training
    before = _thermal(env, trained["model_id"])
    out = training.evaluate([control_trained["model_id"]], "test")["results"][0]["metrics"]
    assert out["test_closed_loop_rmse_24h"] < out["test_persistence_rmse_24h"]
    assert out["test_energy_runs_24h"] > 0 and "test_power_selected_rmse_kw" in out
    assert not any("whatif" in k for k in out)                           # no interventions on test
    with pytest.raises(ApiError) as exc:
        training.evaluate([control_trained["model_id"]], "test")
    assert exc.value.code == "CONFLICT"
    after = _thermal(env, trained["model_id"])
    assert after == before                                               # metrics, status and artefact unchanged


def test_control_models_are_not_activated_and_leave_the_thermal_model_active(env, trained, control_trained, client):
    t, c = trained["model_id"], control_trained["model_id"]
    assert client.post(f"/v1/models/{t}/activate").json()["status"] == "ACTIVE"
    r = client.post(f"/v1/models/{c}/activate")
    assert r.status_code == 409 and r.json()["code"] == "CONFLICT"
    st = dict(env.execute("SELECT id::text, status FROM ml.model WHERE id = ANY(%s::uuid[])", ([t, c],)).fetchall())
    assert st == {t: "ACTIVE", c: "READY"}


def test_control_request_validation(env, trained):
    from bm_common.problems import ApiError
    from twin import training
    bad = [({"config": {"structures": ["pid"]}}, "config.structures"),
           ({"config": {"window": 3}}, "config.window"),
           ({"split": "test"}, "split")]
    for extra, field in bad:
        with pytest.raises(ApiError) as exc:
            training.spec({"building_id": "b-twin", "algorithm": "pi", **extra})
        assert field in str(exc.value.errors)
    with pytest.raises(ApiError) as exc:
        training.train({"building_id": "b-short", "algorithm": "pi", "config": {"thermal_model_id": trained["model_id"]}})
    assert exc.value.code == "VALIDATION_FAILED"                         # thermal model of another building


def test_no_meter_means_no_power_model():
    from twin import control_training
    from twin.data import Loaded
    grid = pd.date_range("2022-01-01", periods=10, freq="15min", tz="UTC")
    loaded = Loaded(grid, pd.DataFrame({"To": 1.0, "I": 0.0, "Trm": 1.0}, index=grid), {}, pd.DataFrame())
    assert control_training.fit_power(loaded, np.ones(10, bool), np.ones(10, bool), {"zones": {}}) is None


@pytest.fixture()
def client(env):
    from fastapi.testclient import TestClient
    from twin.main import app
    return TestClient(app)

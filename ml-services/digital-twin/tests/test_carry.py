"""The carried model error (research doc 13.22, remedy E5): arithmetic, validation, storage and the service."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.test_bundle_validation import control_art, control_bundle, refused
from tests.test_pairing import scored  # noqa: F401  (fixture)
from tests.test_scenario_engine import START, _off, active  # noqa: F401  (fixture)
from tests.test_scenario_service import _body, _valid, client, s2  # noqa: F401  (fixtures)
from twin import carry, rc, scenario_service
from twin.bundle_validation import validate_bundle

ROOM = {"kind": "heating", "structure": "1r1c", "params": {"a": 0.01, "b": 0.0, "c": 0.2, "d": 0.0, "e": 0.0}}


def _frame(extra, n=2000):
    """A room that follows the model exactly but for an unknown heat source (K per step)."""
    rng = np.random.default_rng(3)
    To, u, T = 5 + rng.normal(0, 1, n), rng.uniform(0, 1, n), np.empty(n)
    t = 20.0
    for k in range(n):
        T[k] = t
        t += 0.01 * (To[k] - t) + 0.2 * u[k] + extra[k]
    index = pd.date_range("2020-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"To": To, "I": 0.0, "Trm": 5.0, "T": T, "u": u, "sp": 21.0, "Tmeas": T, "Tff": T}, index=index)


def test_a_model_without_error_carries_nothing():
    frame = _frame(np.zeros(2000))
    assert np.nanmax(np.abs(carry.errors_at(frame, ROOM))) < 1e-9
    assert carry.fit(frame, np.ones(2000, bool), ROOM)["k"] == pytest.approx(0.0, abs=1e-6)


def test_a_lasting_cause_is_carried_and_lowers_the_error():
    extra = np.repeat(np.random.default_rng(4).normal(0, 0.01, 5), 400)
    frame, rows = _frame(extra), np.ones(2000, bool)
    fitted = carry.fit(frame, rows, ROOM)
    assert 0.2 < fitted["k"] <= 1.0
    seg = rc.segments(frame, rows, 96, 4, "heating")
    left = seg.Y - rc.simulate("1r1c", ROOM["params"], seg)
    after = left - carry.correction(carry.errors_at(frame, ROOM)[seg.starts], fitted["k"], fitted["tau_steps"], 96)
    assert np.nanmean(after ** 2) < 0.7 * np.nanmean(left ** 2)


def test_the_error_uses_the_past_only():
    frame = _frame(np.full(2000, 0.01))
    k = 1000
    later = frame.copy()
    later.iloc[k + 1:] = np.nan
    assert carry.errors_at(later, ROOM)[k] == carry.errors_at(frame, ROOM)[k] != 0
    assert (carry.correction(np.array([np.nan]), 0.5, 8.0, 4) == 0).all()


def test_validator_accepts_and_refuses(caplog):
    bundle = control_bundle()
    zone = next(iter(bundle["zones"]))
    assert validate_bundle(control_art(bundle)).zones[zone].carry is None
    bundle["zones"][zone]["carry"] = {"k": 0.4, "tau_steps": 64.0}
    assert validate_bundle(control_art(bundle)).zones[zone].carry == (0.4, 64.0)
    for value, reason in (({"k": 0.4}, "zone"), ({"k": 1.1, "tau_steps": 8.0}, "out_of_bounds"),
                          ({"k": 0.4, "tau_steps": 0.0}, "zone"), ({"k": float("nan"), "tau_steps": 8.0}, "not_finite")):
        bundle["zones"][zone]["carry"] = value
        caplog.clear()
        refused(caplog, control_art(bundle), reason)


def test_scenarios_shift_both_temperatures_and_nothing_else(client, active, monkeypatch):  # noqa: F811
    body = _body([_off()], include_trajectories=True)
    plain = client.post("/v1/twin/scenarios", json=body).json()
    real, seen = scenario_service.with_carried_error, {}
    guard = scenario_service.execution_guard.run_guarded

    def with_carry(pid, fn):
        def go(compatible):
            for z in compatible.control.zones.values():
                object.__setattr__(z, "carry", (1.0, 1.0))
            return fn(compatible)
        return guard(pid, go)
    monkeypatch.setattr(scenario_service.execution_guard, "run_guarded", with_carry)
    monkeypatch.setattr(scenario_service, "with_carried_error", lambda runs, t: seen.setdefault("runs", real(runs, t)))
    out = _valid("ScenarioResult", client.post("/v1/twin/scenarios", json=body).json())
    assert (out["baseline"]["energy_kwh"], out["result"]["energy_kwh"], out["delta"]) == (
        plain["baseline"]["energy_kwh"], plain["result"]["energy_kwh"], plain["delta"])
    error = seen["runs"][0].carried
    assert set(error) == {z["zone_id"] for z in out["zones"]} and any(e != 0 for e in error.values())
    for new, old in zip(out["zones"], plain["zones"]):
        add = error[new["zone_id"]] * (1 - np.exp(-np.arange(1, 17)))
        for name in ("baseline", "result"):
            shift = np.subtract(new["trajectory"][f"{name}_temperature_degc"], old["trajectory"][f"{name}_temperature_degc"])
            assert shift == pytest.approx(add, abs=2e-4)
        assert new["trajectory"]["result_valve_position"] == old["trajectory"]["result_valve_position"]
        assert new["final_temp_delta_degc"] == pytest.approx(old["final_temp_delta_degc"], abs=2e-4)
    assert scenario_service.CARRIED_NOTE in out["validity_notes"] and scenario_service.CARRIED_NOTE not in plain["validity_notes"]


def test_add_carry_makes_a_new_model_and_keeps_the_base(env, control_m21_trained):
    from bm_common import db, registry
    from twin import SERVICE, energy_upgrade
    base_id = control_m21_trained["model_id"]
    with db.connect() as conn:
        before = registry.get(conn, SERVICE, base_id)
        base = registry.load(before)
    row = energy_upgrade.add_carry(base_id)
    with db.connect() as conn:
        assert registry.get(conn, SERVICE, base_id) == before
        new = registry.load(registry.get(conn, SERVICE, row["model_id"]))
    assert new["power"]["fits"] == base["power"]["fits"]
    for z, p in new["zones"].items():
        assert set(p) - set(base["zones"][z]) == {"carry"} and p["controller"] == base["zones"][z]["controller"]
    assert not any(k.startswith("test_") or "_test_" in k for k in row["metrics"])
    assert "val_closed_loop_carried_rmse_24h" in row["metrics"]

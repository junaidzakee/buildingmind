"""Energy upgrade of a frozen control model (research doc 13.21) and the expected daily energy it adds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_bundle_validation import control_art, control_bundle, refused
from tests.test_pairing import scored  # noqa: F401  (fixture)
from tests.test_scenario_engine import START, _off, active  # noqa: F401  (fixture)
from tests.test_scenario_service import _body, _valid, client, s2  # noqa: F401  (fixtures)
from twin import control_training as ct
from twin import daily_energy, scenario_service
from twin.bundle_validation import DAILY_WEIGHTS, validate_bundle


def test_weights_are_recovered_and_never_negative():
    rng = np.random.default_rng(1)
    twin, yesterday, change = rng.uniform(5, 40, 400), rng.uniform(5, 40, 400), rng.normal(0, 2, (400, 2))
    metered = 0.4 * twin + 0.5 * yesterday + change @ [0.9, -2.0] + 20
    out = daily_energy.fit(twin, yesterday, change, metered)
    assert out["weights"] == pytest.approx([0.4, 0.5, 0.9, -2.0, 20.0], abs=1e-6) and out["runs"] == 400.0
    assert daily_energy.estimate(out["weights"], twin, yesterday, change) == pytest.approx(metered)
    assert min(daily_energy.fit(twin, yesterday, change, 50 - twin)["weights"][:2]) >= 0
    assert daily_energy.estimate([1, 0, 0, 0, -100], twin, yesterday, change).max() == 0.0


def test_weather_change_compares_the_day_with_the_day_before():
    To = np.r_[np.full(96, 5.0), np.full(96, 18.0)]                      # 10 K from the balance point, then 3 K
    sun = np.r_[np.full(96, 0.1), np.full(96, 0.3)]
    assert daily_energy.weather_change(To, sun, np.array([96]))[0] == pytest.approx([-7.0, 0.2])


def test_expected_day_over_http(client, active, monkeypatch):  # noqa: F811
    day = _body([_off()], horizon_min=1440)
    plain = _valid("ScenarioResult", client.post("/v1/twin/scenarios", json=day).json())
    assert plain["expected_daily_energy_kwh"] is None                    # this model has no weights
    real = scenario_service.simulate

    def with_weights(*a):
        runs, pairing = real(*a)
        return [scenario_service.replace(r, daily_weights=(0.0, 1.0, 0.0, 0.0, 0.0)) for r in runs], pairing
    monkeypatch.setattr(scenario_service, "simulate", with_weights)
    out = _valid("ScenarioResult", client.post("/v1/twin/scenarios", json=day).json())
    metered = active["admin"].execute("""SELECT sum(abs(o.value)) * 0.25 FROM ts.observation o JOIN core.point p ON p.id = o.point_id
        WHERE p.building_id = 'b-twin' AND p.point_type = 'hvac_power'
          AND o.ts >= %s::timestamptz - interval '1 day' AND o.ts < %s::timestamptz""", (START, START)).fetchone()[0]
    assert out["expected_daily_energy_kwh"] == pytest.approx(metered, abs=1e-3)
    assert (out["baseline"], out["result"], out["delta"]) == (plain["baseline"], plain["result"], plain["delta"])
    monkeypatch.setattr(scenario_service, "day_before", lambda *a: None)  # an incomplete meter
    assert client.post("/v1/twin/scenarios", json=day).json()["expected_daily_energy_kwh"] is None


def test_upgrade_adds_energy_and_changes_nothing_else(env, control_m21_trained):
    from bm_common import db, registry
    from twin import energy_upgrade, SERVICE
    base_id = control_m21_trained["model_id"]
    with db.connect() as conn:
        before = registry.get(conn, SERVICE, base_id)
        base = registry.load(before)
    row = energy_upgrade.upgrade(base_id, daily=True)
    with db.connect() as conn:
        assert registry.get(conn, SERVICE, base_id) == before
        new = registry.load(registry.get(conn, SERVICE, row["model_id"]))
    assert row["model_id"] != base_id and row["status"] == "READY"
    assert not any(k.startswith("test_") or "_test_" in k for k in row["metrics"])
    assert {k: v for k, v in new.items() if k not in ("version", "power")} == {k: v for k, v in base.items() if k not in ("version", "power")}
    assert new["power"]["fits"] == base["power"]["fits"] and len(new["power"]["daily_energy"]["weights"]) == 5
    assert "val_energy_daily_estimate_rmse_kwh_24h" in row["metrics"]


def test_net_meter_is_heating_minus_cooling(monkeypatch):
    class L:
        grid = None
        weather: dict = {}
    monkeypatch.setattr(ct, "meter", lambda *a: (np.array([1.0, -2.0]), "heating_power - cooling_power"))
    assert ct.with_net_meter(None, None, L) == "heating_power - cooling_power" and list(L.weather["hvac_power"]) == [1.0, -2.0]
    assert ct.with_net_meter(None, None, L) == "hvac_power"               # its own meter is never replaced


def test_validator_accepts_good_weights_and_refuses_bad_ones(caplog):
    assert DAILY_WEIGHTS == len(daily_energy.WEIGHTS)
    bundle = control_bundle()
    assert validate_bundle(control_art(bundle)).power.daily_weights is None
    good = [0.4, 0.5, 0.9, -2.0, 3.0]
    bundle["power"]["daily_energy"] = {"weights": good, "runs": 400.0}
    assert validate_bundle(control_art(bundle)).power.daily_weights == tuple(good)
    for value, reason in (({"weights": good}, "power"), ({"weights": good[:4], "runs": 1.0}, "power"),
                          ({"weights": tuple(good), "runs": 1.0}, "bad_type"), ({"weights": [-0.1, *good[1:]], "runs": 1.0}, "power"),
                          ({"weights": [float("nan"), *good[1:]], "runs": 1.0}, "not_finite")):
        bundle["power"]["daily_energy"] = value
        caplog.clear()
        refused(caplog, control_art(bundle), reason)

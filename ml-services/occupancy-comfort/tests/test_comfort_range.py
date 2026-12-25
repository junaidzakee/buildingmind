"""Allowed temperature range and people affected."""

from __future__ import annotations

import numpy as np
import pytest

from occupancy import comfort, comfort_range as cr, constraints

SUMMER = {"relative_humidity_pct": 60.0, "outdoor_temperature_degc": 29.0}
WINTER = {"relative_humidity_pct": 50.0, "outdoor_temperature_degc": 0.0}


def case(season: dict, t: float, count: float | None, prob: float | None = 1.0, standard: str = "ISO7730_PMV", **inputs) -> dict:
    items = [{"ref": "z", "air_temperature_degc": t, **season, **inputs}]
    low, high = cr.comfortable_temperatures(comfort.fill_defaults(items), standard)
    limits = constraints.for_prediction("z", count, prob)
    ppd = comfort.evaluate(items, standard)[0]["ppd"]
    return {**cr.temperature_range(limits, t, (low[0], high[0])), "strictness": limits["strictness"],
            "dissatisfied": cr.expected_dissatisfied(count, prob, ppd), "comfortable": (low[0], high[0])}


def test_the_comfortable_temperatures_are_where_pmv_reaches_the_limits():
    assert case(SUMMER, 25, 2)["comfortable"] == pytest.approx((24.6, 27.3), abs=0.1)     # 'about', as the task gives them
    assert case(WINTER, 23, 2)["comfortable"] == pytest.approx((21.5, 25.3), abs=0.1)
    for standard in ("ISO7730_PMV", "ASHRAE55_PMV"):
        for v in (0.1, 0.3):
            low, high = case(SUMMER, 25, 2, standard=standard, air_velocity_mps=v)["comfortable"]
            for t, pmv in ((low, -0.5), (high, 0.5)):
                r = comfort.evaluate([{"ref": "", "air_temperature_degc": t, **SUMMER, "air_velocity_mps": v}], standard)[0]
                assert r["pmv"] == pytest.approx(pmv, abs=0.002) and r["within_limits"]


def test_two_people_at_22_degrees_and_one_expected_in_summer():
    """The specification's example: cooling can be reduced."""
    r = case(SUMMER, 22.0, 1)
    assert r["position"] == "BELOW" and r["room_to_raise_k"] == pytest.approx(5.0) and r["room_to_lower_k"] == 0
    assert (r["t_min_degc"], r["t_max_degc"]) == (pytest.approx(24.6, abs=0.1), 27.0)


def test_the_same_in_winter():
    r = case(WINTER, 22.0, 1)
    assert r["position"] == "INSIDE" and 0 < r["room_to_lower_k"] < 1 and r["room_to_raise_k"] > 3


def test_forty_five_people_need_a_tighter_upper_limit_and_more_of_them_are_dissatisfied():
    """The specification's second example."""
    few, many = case(SUMMER, 22.0, 2), case(SUMMER, 22.0, 45)
    assert many["t_max_degc"] == 26.0 < few["t_max_degc"] == 27.0
    assert many["room_to_raise_k"] < few["room_to_raise_k"]
    ppd = comfort.evaluate([{"ref": "", "air_temperature_degc": 22.0, **SUMMER}])[0]["ppd"]
    exact = [cr.expected_dissatisfied(n, 1.0, ppd)[0] for n in (2, 45)]
    assert exact == [pytest.approx(n * ppd / 100, abs=0.005) for n in (2, 45)] and exact[1] / exact[0] == pytest.approx(22.5, abs=0.2)


def test_nobody_expected_gives_the_setback_band():
    r = case(SUMMER, 22.0, 0, 0.1)
    assert (r["t_min_degc"], r["t_max_degc"], r["room_to_raise_k"], r["room_to_lower_k"]) == (16.0, 30.0, 8.0, 6.0)
    assert r["dissatisfied"] == (0.0, None) and "setback" in r["reason"]


def test_presence_likely_but_count_zero_keeps_the_occupied_limits():
    r = case(SUMMER, 22.0, 0, 0.8)
    assert r["strictness"] == "OCCUPIED_LOW" and r["t_max_degc"] == 27.0
    value, why = r["dissatisfied"]
    assert value is None and "presence is likely" in why


def test_unknown_occupancy_is_treated_as_occupied_and_counts_nobody():
    r = case(SUMMER, 22.0, None, None)
    assert r["strictness"] == "OCCUPIED_HIGH" and r["t_max_degc"] == 26.0 and r["dissatisfied"][0] is None


@pytest.mark.parametrize("inputs", [{"clothing_clo": 2.0, "metabolic_rate_met": 2.0}, {"clothing_clo": 0.1, "metabolic_rate_met": 0.9}])
def test_no_overlap_gives_no_range_and_a_reason(inputs):
    r = case(WINTER, 22.0, 3, **inputs)
    assert all(r[k] is None for k in ("t_min_degc", "t_max_degc", "position", "room_to_raise_k", "room_to_lower_k"))
    assert "do not overlap" in r["reason"] and "19 to 27" in r["reason"]


def test_a_temperature_above_the_range_may_only_fall():
    r = case(SUMMER, 29.0, 3)
    assert r["position"] == "ABOVE" and r["room_to_raise_k"] == 0 and r["room_to_lower_k"] > 4


def test_the_rounded_range_is_still_comfortable():
    rng, checked = np.random.default_rng(0), 0
    for _ in range(25):
        season = {"relative_humidity_pct": rng.uniform(20, 80), "outdoor_temperature_degc": rng.uniform(-5, 33),
                  "air_velocity_mps": rng.uniform(0.05, 0.4)}
        r = case(season, 23.0, 3)
        if r["t_min_degc"] is None:
            continue
        for t in (r["t_min_degc"], r["t_max_degc"]):
            pmv, _ = comfort.pmv_ppd(comfort.fill_defaults([{"ref": "", "air_temperature_degc": t, **season}]), "ISO7730_PMV")
            assert 19 <= t <= 27 and abs(pmv[0]) <= 0.5
            checked += 1
    assert checked > 30


def test_the_adaptive_standard_uses_its_own_band():
    r = case({"outdoor_temperature_degc": 20.0}, 24.0, 3, standard="ADAPTIVE_EN16798")
    low, high = r["comfortable"]
    for t, ok in ((low + 0.01, True), (high - 0.01, True), (low - 0.05, False), (high + 0.05, False)):
        assert comfort.evaluate([{"ref": "", "air_temperature_degc": t, "outdoor_temperature_degc": 20.0}], "ADAPTIVE_EN16798")[0]["within_limits"] is ok

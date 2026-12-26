"""Strategies of the energy study: same scene for all, and no look into the future (research doc, section 8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from occupancy import control_study as cs, room_model as rm
from occupancy.comfort_range import comfortable_temperatures, temperature_range
from occupancy.constraints import constraints

DAYS = 12
OCCUPANCY_BASED = [cs.Strategy(n) for n in ("CURRENT", "CURRENT_HOLD", "PERSISTENCE_FORECAST", "S2_ARRIVALS", "S2_FULL", "PERFECT_ARRIVALS", "PERFECT_FULL")]


def scene(present=None, count=None, seed=0, building=cs.ROBOD, forecast=None) -> cs.Scene:
    n = 96 * DAYS
    rng = np.random.default_rng(seed)
    index = pd.date_range("2021-09-26T16:00Z", periods=n, freq="15min")     # Monday 00:00 in Singapore
    local = index.tz_convert("Asia/Singapore")
    if present is None:
        present = np.repeat(rng.random(n // 8 + 1) < 0.4, 8)[:n]
    present = np.asarray(present, bool)
    count = (present * 6.0 if building == cs.ROBOD else np.full(n, np.nan)) if count is None else np.asarray(count, float)
    hour = np.arange(n) / 4 % 24
    room = rm.ROBOD_ROOM if building == cs.ROBOD else rm.solace_room(1500.0)
    d = rm.drivers(room, 28 + 4 * np.sin((hour - 9) / 12 * np.pi), 800 * np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None),
                   np.nan_to_num(count, nan=1.0) * present, 300.0 + 900 * present)
    if forecast is None:
        forecast = {h: rng.random(n) for h in cs.HORIZONS}
    return cs.Scene(building, "z", room, index, local, np.arange(n) >= 96, present, np.where(np.isnan(count), 1.0 * present, count), count, d,
                    rm.size(room, d), np.full(n, 0.012), forecast)


def changed_after(s: cs.Scene, k: int) -> cs.Scene:
    """Everything that is measured in step k or later is different; forecasts issued before it are not."""
    flip = np.arange(len(s.present)) >= k
    present = s.present ^ flip
    count = np.where(flip, 25.0 * present, s.count)
    d = rm.Drivers(s.drivers.outdoor + 5 * flip, s.drivers.solar, s.drivers.internal, s.drivers.h_air)
    later = np.arange(len(s.present)) > k     # the forecast for decision k was issued on step k - 1
    return cs.Scene(s.building_id, s.zone, s.room, s.index, s.local, s.scored, present, s.people, count, d, s.limits, s.moisture + 0.002 * flip,
                    {h: np.where(later, 1 - p, p) for h, p in s.forecast.items()})


@pytest.mark.parametrize("k", [96 * 3 + 37, 96 * 5 + 50, 96 * 8])
def test_changing_the_future_changes_no_decision_except_for_perfect(k):
    s = scene()
    t = changed_after(s, k)
    for st in cs.strategies(cs.ROBOD):
        for lead in cs.LEADS:
            a, b = (cs.decide(x, st._replace(lead=lead))[:k + 1] for x in (s, t))
            if not st.name.startswith("PERFECT"):
                assert np.array_equal(a, b), st
    for case in cs.CASES:       # and no setpoint
        for x, y in zip(cs.allowed(s, case), cs.allowed(t, case)):
            assert np.array_equal(x[:k + 1], y[:k + 1]) and not np.array_equal(x, y)
    assert not np.array_equal(cs.wanted(s, cs.Strategy("PERFECT_FULL"))[:k + 1], cs.wanted(t, cs.Strategy("PERFECT_FULL"))[:k + 1])


def test_current_reacts_one_step_late_and_perfect_arrivals_starts_early():
    present = np.zeros(96 * DAYS, bool)
    present[96 * 2 + 36:96 * 2 + 60] = True             # 09:00 to 15:00
    s = scene(present)
    at = 96 * 2 + 36
    on = {n: np.flatnonzero(cs.decide(s, cs.Strategy(n, lead=60)) == rm.COMFORT) for n in ("CURRENT", "CURRENT_HOLD", "PERFECT_ARRIVALS", "PERFECT_FULL")}
    assert (on["CURRENT"][0], on["CURRENT"][-1]) == (at + 1, at + 24)            # decided at 09:15, ends 15:15
    assert on["CURRENT_HOLD"][-1] == at + 28
    assert (on["PERFECT_ARRIVALS"][0], on["PERFECT_ARRIVALS"][-1]) == (at - 3, at + 24)   # 60 min of S2 horizon is 45 min before the step
    assert (on["PERFECT_FULL"][0], on["PERFECT_FULL"][-1]) == (at - 3, at + 20)
    assert set(cs.decide(s, cs.Strategy("PERFECT_FULL", lead=60))[at + 21:at + 24]) == {rm.EASE}


@pytest.mark.parametrize("lead", cs.LEADS)
def test_persistence_forecast_equals_current(lead):
    s = scene()
    assert np.array_equal(cs.decide(s, cs.Strategy("PERSISTENCE_FORECAST", lead)), cs.decide(s, cs.Strategy("CURRENT")))


@pytest.mark.parametrize("building", [cs.ROBOD, cs.SOLACE])
def test_an_always_occupied_room_gives_the_same_result_for_all_occupancy_strategies(building):
    n = 96 * DAYS
    s = scene(np.ones(n, bool), building=building, forecast={h: np.ones(n) for h in cs.HORIZONS})
    p = cs.Prepared(s, "main")
    reference = p.run(cs.Strategy("ALWAYS_ON"), "medium", "slow")
    for st in OCCUPANCY_BASED:
        pd.testing.assert_frame_equal(p.run(st, "medium", "slow"), reference)


def test_an_always_empty_room_never_uses_the_comfort_setpoint():
    n = 96 * DAYS
    s = scene(np.zeros(n, bool), forecast={h: np.zeros(n) for h in cs.HORIZONS})
    for st in [*OCCUPANCY_BASED, cs.Strategy("RULE_5")]:
        assert set(cs.decide(s, st)) == {rm.SETBACK}
    for name in ("ALWAYS_ON", "TIMETABLE"):
        assert rm.COMFORT in cs.decide(s, cs.Strategy(name))
    r = cs.Prepared(s, "main").run(cs.Strategy("CURRENT"), "light", "fast")
    assert r["occupied_h"].sum() == 0 and r["discomfort_h"].sum() == 0


def test_every_state_lasts_at_least_30_minutes():
    s = scene(np.random.default_rng(3).random(96 * DAYS) < 0.5)
    for st in cs.strategies(cs.ROBOD):
        state = cs.decide(s, st)
        starts = np.flatnonzero(np.diff(state)) + 1
        assert len(starts) == 0 or np.diff(starts).min() >= cs.MIN_STEPS
    assert np.array_equal(cs.limit_switching(np.array([0, 1, 0, 0, 1, 1], np.int8), 2), [0, 1, 1, 0, 0, 1])


def test_timetable_and_rule():
    s = scene(count=np.tile(np.repeat([0.0, 3, 4, 5, 6, 0], 16), DAYS), present=np.tile(np.repeat([0, 1, 1, 1, 1, 0], 16), DAYS))
    on = s.local[cs.wanted(s, cs.Strategy("TIMETABLE")) == rm.COMFORT]
    assert set(on.hour) == set(range(8, 18)) and set(on.day_of_week) == {0, 1, 2, 3, 4}
    rule = cs.wanted(s, cs.Strategy("RULE_5"))
    assert np.array_equal(rule[1:] == rm.COMFORT, s.count[:-1] >= 5)
    assert "RULE_5" not in [x.name for x in cs.strategies(cs.SOLACE)]


def test_the_allowed_range_is_s2s_own():
    s = scene(count=np.tile(np.repeat([0.0, 3, 25], 32), DAYS))
    low, high = cs.allowed(s, "main")
    for k in (5, 40, 70, 90):
        out, w, n = s.drivers.outdoor[k - 1:k], s.moisture[k - 1:k], s.count[k - 1]
        cold, warm = (comfortable_temperatures(cs.person(s.building_id, "main", out, np.array([t]), w))[i][0] for i, t in ((0, low[k]), (1, high[k])))
        r = temperature_range(constraints("z", max(n, 1), True), 24.0, (cold, warm))
        assert low[k] == pytest.approx(r["t_min_degc"], abs=0.02) and high[k] == pytest.approx(r["t_max_degc"], abs=0.02)
    assert high[70] <= 26.0       # 20 people or more: the narrower band


def test_the_score_is_s2s_definition():
    """The same hours as predict.zone_score gives: |PMV| > 0.5 on occupied steps, radiant = air temperature."""
    from occupancy import comfort
    s = scene()
    p = cs.Prepared(s, "main")
    trace, state = p.trace(cs.Strategy("RULE_5"), "medium", "fast")
    got = p.score(trace, state)
    k = s.scored & s.present
    pmv, ppd = comfort.pmv_ppd(cs.person(s.building_id, "main", s.drivers.outdoor[k], trace[k, rm.AIR_T], s.moisture[k]), "ISO7730_PMV")
    assert got["warm_h"].sum() == pytest.approx(0.25 * (pmv > 0.5).sum(), abs=0.5) and got["cool_h"].sum() == pytest.approx(0.25 * (pmv < -0.5).sum(), abs=0.5)
    assert got["discomfort_h"].sum() == pytest.approx(float((ppd * s.people[k]).sum()) / 400, rel=0.002)
    assert got["electric_kwh"].sum() == pytest.approx(trace[s.scored, rm.ELECTRIC].sum() * 0.25 * 100 / 1000)
    assert got["warm_h"].sum() > 0


def test_moisture_is_kept_when_temperature_changes():
    w = cs.moisture_content(24.0, 60.0)
    assert w == pytest.approx(0.0112, abs=2e-4) and cs.relative_humidity(24.0, w) == pytest.approx(60.0)
    assert cs.relative_humidity(28.0, w) == pytest.approx(47.4, abs=0.4)

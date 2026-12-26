"""Exploratory additions to the energy study (research doc, section 13)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from occupancy import control_study as cs, energy_study as es, room_model as rm, study_additions as sa
from tests.test_control_study import scene

ZONE = "Asia/Singapore"
TRAIN_END = pd.Timestamp("2021-09-26T16:00Z")      # Monday 00:00 in Singapore


def frame(days=28, seed=0) -> pd.DataFrame:
    """Occupied 09:00 to 17:00 on weekdays; two weeks of training, two of validation."""
    index = pd.date_range(TRAIN_END - pd.Timedelta(days=14), periods=96 * days, freq="15min")
    local = index.tz_convert(ZONE)
    here = (local.hour >= 9) & (local.hour < 17) & (local.day_of_week < 5)
    return pd.DataFrame({"presence": np.where(here, 1.0, 0.0), "measured": True}, index=index)


def test_the_trained_timetable_reads_training_days_only():
    z = frame()
    hours = cs.trained_hours(z, ZONE, TRAIN_END)
    assert hours["TIMETABLE_TRAINED"] == (8 * 60 + 30, 17 * 60)
    later = z.copy()
    later.loc[later.index >= TRAIN_END, "presence"] = 1 - later.loc[later.index >= TRAIN_END, "presence"]    # every validation day differs
    assert cs.trained_hours(later, ZONE, TRAIN_END) == hours
    earlier = z.copy()
    earlier.iloc[7 * 4 + 96, 0] = 1.0                       # Tuesday 07:00, in training
    assert cs.trained_hours(earlier, ZONE, TRAIN_END)["TIMETABLE_TRAINED"] == (6 * 60 + 30, 17 * 60)


def test_weekends_unmeasured_steps_and_zones_without_a_pattern():
    z = frame()
    hours = cs.trained_hours(z, ZONE, TRAIN_END)
    saturday = z.copy()
    saturday.iloc[96 * 5 + 4, 0] = 1.0
    assert cs.trained_hours(saturday, ZONE, TRAIN_END) == hours
    filled = z.copy()
    filled.iloc[4, 0], filled.iloc[4, 1] = 1.0, False       # gap-filled presence at 01:00
    assert cs.trained_hours(filled, ZONE, TRAIN_END) == hours
    night = z.copy()
    night.iloc[[0, 95], 0] = 1.0                            # one stray step at each end of the day
    got = cs.trained_hours(night, ZONE, TRAIN_END)
    assert got["TIMETABLE_TRAINED"] == (0, 1440) and got["TIMETABLE_TYPICAL"][0] > 8 * 60
    never = z.assign(presence=0.0)
    assert set(cs.trained_hours(never, ZONE, TRAIN_END).values()) == {(0, 1440)}


def test_the_trained_timetable_is_followed_on_weekdays_only():
    s = scene()
    s.hours = {"TIMETABLE_TRAINED": (8 * 60 + 30, 17 * 60), "TIMETABLE_TYPICAL": (9 * 60, 16 * 60)}
    for name, first, end in (("TIMETABLE_TRAINED", 510, 1020), ("TIMETABLE_7_22", 420, 1320)):
        on = s.local[cs.decide(s, cs.Strategy(name)) == rm.COMFORT]
        minute = on.hour * 60 + on.minute
        assert (minute.min(), minute.max()) == (first, end - 15) and set(on.day_of_week) == {0, 1, 2, 3, 4}


def test_the_planned_strategies_are_the_same_as_before():
    assert not set(cs.TRAINED) & {s.name for b in (cs.ROBOD, cs.SOLACE) for s, _ in es.variants(b)}
    p = cs.Prepared(scene(), "main")
    for st in cs.strategies(cs.ROBOD):
        pd.testing.assert_frame_equal(p.run(st, "medium", "fast"), p.run(st, "medium", "fast", setback=(16.0, 30.0)))


def test_day_and_night_add_up():
    s = scene()
    p = cs.Prepared(s, "main")
    trace, state = p.trace(cs.Strategy("CURRENT"), "medium", "fast")
    day = np.asarray((s.local.hour >= 7) & (s.local.hour < 22))
    whole, a, b = p.score(trace, state), p.score(trace, state, day), p.score(trace, state, ~day)
    add = [c for c in cs.METRICS if c != "peak_kw"]
    pd.testing.assert_frame_equal(a[add] + b[add], whole[add])
    assert 0 < b["electric_kwh"].sum() < a["electric_kwh"].sum()


def test_a_milder_setback_keeps_an_empty_room_inside_it():
    n = 96 * 12
    s = scene(np.zeros(n, bool), forecast={h: np.zeros(n) for h in cs.HORIZONS})
    p = cs.Prepared(s, "main")
    warmest, energy = [], []
    for band in sa.SETBACKS:
        trace, _ = p.trace(cs.Strategy("CURRENT"), "medium", "fast", setback=band)
        warmest.append(trace[96:, rm.AIR_T].max())
        energy.append(trace[96:, rm.COOL_OUT].sum())
        assert trace[96:, rm.AIR_T].max() <= band[1] + 0.3
    assert energy[0] < energy[1] < energy[2] and warmest[0] > warmest[1] > warmest[2]


def test_every_configuration_is_reported():
    s = scene()
    s.hours = {"TIMETABLE_TRAINED": (0, 1440), "TIMETABLE_TYPICAL": (540, 960)}
    r = sa.answer(sa.simulate([s], cs.ROBOD), cs.ROBOD)
    n = len(sa.names(cs.ROBOD))
    assert [len(r[k]) for k in ("against_always_on", "against_timetable", "by_part_of_day", "by_setback", "h5_at_the_same_margin")] == [n, 12, 2 * n, 3 * n, 6]
    assert len(sa.by_case([s], cs.ROBOD)) == 2 * 3 * 3
    on = next(x for x in r["by_part_of_day"] if x["strategy"] == "CURRENT" and x["part"] == "day")
    night = next(x for x in r["by_part_of_day"] if x["strategy"] == "CURRENT" and x["part"] == "night")
    assert on["saving_kwh_share_of_total"] + night["saving_kwh_share_of_total"] == pytest.approx(1)

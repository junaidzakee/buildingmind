"""The comparison at equal comfort (research doc, section 8, design of Phase 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from occupancy import control_study as cs, energy_study as es

DAYS = pd.Index(pd.date_range("2021-07-05", periods=70).strftime("%Y-%m-%d"), name="day")
CONFIG = {"case": "main", "mass": "medium", "equipment": "fast"}


def daily(energy, warm=0.0, cool=0.0, discomfort=0.5) -> pd.DataFrame:
    d = pd.DataFrame({m: 0.0 for m in cs.METRICS}, index=DAYS)
    d["electric_kwh"], d["heat_kwh"], d["warm_h"], d["cool_h"], d["discomfort_h"] = energy, 3.0, warm, cool, discomfort
    d["occupied_h"], d["person_h"] = 8.0, 40.0
    return d


def runs(table: dict[tuple[str, float], tuple[float, float]]) -> pd.DataFrame:
    """(strategy, margin) -> (energy, warm hours) per day."""
    return pd.concat([daily(e, w).reset_index().assign(zone="z", **CONFIG, margin=m, strategy=s, lead=cs.LEAD, threshold=cs.THRESHOLD)
                      for (s, m), (e, w) in table.items()], ignore_index=True)


def test_equal_comfort_needs_both_measures():
    ref = daily(1.0, warm=0.5, discomfort=0.5)
    assert es.strict(daily(1.0, warm=0.2, cool=0.3, discomfort=0.5), ref)          # too cool counts like too warm
    assert not es.strict(daily(1.0, warm=0.2, cool=0.31, discomfort=0.5), ref)
    assert not es.strict(daily(1.0, warm=0.0, discomfort=0.51), ref)
    assert es.practical(daily(1.0, warm=0.57, discomfort=0.89), ref) and not es.practical(daily(1.0, warm=0.59), ref)


def test_a_saving_has_an_interval_over_whole_weeks():
    rng = np.random.default_rng(0)
    week = np.repeat(rng.normal(0, 1, 10), 7)            # days of a week share their luck
    b = daily(10.0)
    a = daily(9.5 + week)
    by_week, by_day = es.compare(a, b, cs.SOLACE), es.compare(a, b, cs.ROBOD)
    assert by_week["saving_pct"] == pytest.approx(100 * (1 - (9.5 + week).mean() / 10))
    width = [np.diff(r["saving_pct_ci"])[0] for r in (by_week, by_day)]
    assert width[0] > 1.8 * width[1]
    assert es.compare(daily(8.0), b, cs.SOLACE)["p"] == pytest.approx(1 / es.DRAWS)
    assert es.compare(b, b, cs.SOLACE)["p"] == 1.0
    with pytest.raises(ValueError):
        es.compare(a.iloc[:-1], b, cs.SOLACE)


def test_the_margin_is_chosen_on_training_and_scored_on_validation():
    tuning = runs({("ALWAYS_ON", 0.5): (10, 0.1), **{("CURRENT", m): (6 + m, max(0.0, 0.4 - 0.4 * m)) for m in cs.MARGINS}})
    # on validation the chosen margin turns out not to be comfortable enough
    valid = runs({("ALWAYS_ON", 0.5): (10, 0.1), **{("CURRENT", m): (6 + m, max(0.0, 0.6 - 0.4 * m)) for m in cs.MARGINS}})
    assert es.matching_margin(tuning, "CURRENT", "ALWAYS_ON", CONFIG) == 0.75
    r = es.equal_comfort(valid, tuning, "CURRENT", "ALWAYS_ON", cs.SOLACE, CONFIG)
    assert r["margin"] == 0.75 and r["saving_pct"] == pytest.approx(32.5) and not r["strict"]
    assert r["matching_on_validation"]["margin"] == 1.5
    r = es.equal_comfort(valid, None, "CURRENT", "ALWAYS_ON", cs.ROBOD, CONFIG)      # ROBOD: nothing is chosen
    assert r["margin"] == 0.5 and r["saving_pct"] == pytest.approx(35.0) and not r["tuned"]


def test_a_strategy_that_can_never_match_says_so():
    t = runs({("ALWAYS_ON", 0.5): (10, 0.0), **{("CURRENT", m): (6 + m, 0.2) for m in cs.MARGINS}})
    r = es.equal_comfort(t, t, "CURRENT", "ALWAYS_ON", cs.SOLACE, CONFIG)
    assert r["chosen_on_training"] is None and r["matching_on_validation"] is None and r["margin"] == cs.MARGIN and not r["strict"]


def test_every_planned_variant_is_there_once():
    v = es.variants(cs.SOLACE)
    assert len(v) == len(set(v)) == 9 * 6 + 2 * 8 + 2 * 2
    assert {(s.lead, s.threshold) for s, _ in v if s.name == "S2_FULL"} == {(a, b) for a in cs.LEADS for b in cs.THRESHOLDS}
    assert not any(s.name == "RULE_5" for s, _ in v) and any(s.name == "RULE_5" for s, _ in es.variants(cs.ROBOD))


def test_weeks_and_days():
    assert len(set(es.cluster(DAYS, cs.SOLACE))) == 10 and len(set(es.cluster(DAYS, cs.ROBOD))) == 70
    assert es.cluster(pd.Index(["2022-01-01"]), cs.SOLACE)[0] == "2021-52"


def test_only_validation_and_the_last_training_year_are_simulated():
    split = {"train": {"start": "2019-07-01T00:00:00Z", "end": "2021-07-01T00:00:00Z"}, "validation": {"start": "2021-07-01T00:00:00Z", "end": "2022-07-01T00:00:00Z"},
             "test": {"start": "2022-07-01T00:00:00Z", "end": "2023-07-01T00:00:00Z"}}
    valid, tuning = es.periods(cs.SOLACE, split)
    assert [str(t.date()) for t in (*valid, *tuning)] == ["2021-07-01", "2022-07-01", "2020-07-01", "2021-07-01"]
    assert es.periods(cs.ROBOD, split)[1] is None


def test_arrivals_are_grouped_by_the_absence_before_them():
    from tests.test_control_study import scene
    present = np.zeros(96 * 12, bool)
    for day in range(2, 6):
        present[96 * day + 36:96 * day + 44] = True          # 09:00 to 11:00, empty for 21.5 h (from the visit below)
        present[96 * day + 46:96 * day + 50] = True          # 11:30 to 12:30, empty for 0.5 h
    s = scene(present, forecast={h: np.zeros(96 * 12) for h in cs.HORIZONS})
    r = es.arrivals([s], CONFIG)
    assert [(x["empty_for_h"], x["arrivals"]) for x in r] == [("0 to 1", 4), ("over 12", 3)]       # the first arrival has no known absence
    night = r[1]
    assert night["outside_h CURRENT"] == night["outside_h S2_ARRIVALS 30"] > night["outside_h PERFECT_ARRIVALS 60"]
    assert night["expected S2_ARRIVALS 30"] == 0.0

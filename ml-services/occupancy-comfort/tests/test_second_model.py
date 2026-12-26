"""The independent room model: sane on its own, and the comparison of rankings."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from occupancy import control_study as cs, second_model as sm
from tests.test_control_study import scene


def steady(n=96 * 20, **kw):
    a = dict(outdoor=np.full(n, 35.0), gain=np.full(n, 10.0), conductance=np.full(n, 1.0), comfort_state=np.ones(n, bool), margin=np.full(n, 0.5),
             low=np.full(n, 22.0), high=np.full(n, 26.5), cool_power=60.0, heat_power=0.0, capacity=175e3, store_s=0.0, start=26.0) | kw
    return sm.temperatures(*a.values())


@pytest.mark.parametrize("store", [0.0, 7200.0])
def test_mean_cooling_matches_a_hand_calculation(store):
    r = steady(store_s=store)[96 * 10:]
    assert r[:, 0].mean() == pytest.approx(26.0, abs=0.3)
    assert r[:, 1].mean() == pytest.approx(10 + (35 - r[:, 0].mean()) * 1.0, rel=0.01)       # gains and conduction, nothing else


def test_free_floating_reaches_the_balance_temperature():
    assert steady(comfort_state=np.zeros(96 * 20, bool), outdoor=np.full(96 * 20, 18.0), cool_power=0.0)[-1, 0] == pytest.approx(28.0, abs=0.01)


def test_perfect_occupancy_logic_is_shared_and_days_are_scored():
    s = scene()
    low, high = cs.allowed(s, "main")
    a, b = (sm.run(s, "main", cs.Strategy(n), low, high, "medium", "fast") for n in ("CURRENT", "PERSISTENCE_FORECAST"))
    pd.testing.assert_frame_equal(a, b)
    assert a["occupied_h"].sum() == pytest.approx(0.25 * (s.scored & s.present).sum())
    assert a["electric_kwh"].sum() < sm.run(s, "main", cs.Strategy("ALWAYS_ON"), low, high, "medium", "fast")["electric_kwh"].sum()


def test_agreement_lists_reversed_pairs_and_ignores_ties():
    a, b = pd.Series({"x": 1.0, "y": 2.0, "z": 2.001}), pd.Series({"x": 3.0, "y": 2.0, "z": 1.0})
    r = sm.agreement(a, b, 0.01)
    assert r["reversed"] == [["x", "y"], ["x", "z"]] and r["pairs_compared"] == 2

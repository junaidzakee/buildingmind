"""Comfort limits from a forecast: presence and count come from two models and can disagree."""

from __future__ import annotations

import uuid

import pandas as pd
import pytest

from occupancy import constraints, predict


@pytest.mark.parametrize("count,prob,level,says", [
    (0, 0.5, "OCCUPIED_LOW", "presence_prob=0.5 >= 0.5 although occupancy_count=0"),   # disagreement: likely occupied
    (0, 0.97, "OCCUPIED_LOW", "although occupancy_count=0"),
    (3, 0.2, "OCCUPIED_LOW", "occupancy_count=3 < 20"),                                # disagreement the other way
    (30, 0.2, "OCCUPIED_HIGH", "occupancy_count=30 >= 20"),
    (0, 0.49, "UNOCCUPIED", "occupancy_count=0 = 0"),                                  # agreement
    (3, 0.9, "OCCUPIED_LOW", "occupancy_count=3 < 20"),
    (30, 0.9, "OCCUPIED_HIGH", "occupancy_count=30 >= 20"),
    (None, 0.9, "OCCUPIED_LOW", "presence=true, count unknown"),                       # count unknown
    (None, 0.1, "UNOCCUPIED", "presence=false"),
    (0, None, "UNOCCUPIED", "occupancy_count=0 = 0"),
    (None, None, "OCCUPIED_HIGH", "occupancy unknown; strictest band")])
def test_limits_from_a_forecast(count, prob, level, says):
    c = constraints.for_prediction("z", count, prob, "predicted for t")
    assert c["strictness"] == level and says in c["basis"] and c["basis"].endswith("(predicted for t)")
    assert {k: c[k] for k in constraints.BANDS[level]} == constraints.BANDS[level]


def test_a_measured_count_still_decides_alone():
    """The shared definition of occupied (contracts/README.md)."""
    assert constraints.constraints("z", 0, True)["strictness"] == "UNOCCUPIED"
    assert constraints.constraints("z", 2, False)["strictness"] == "OCCUPIED_LOW"


def test_the_endpoint_uses_it_for_a_stored_forecast(env):
    at = pd.Timestamp("2022-03-01T03:00:00Z")      # after the seeded data: only a forecast exists
    env.execute("""INSERT INTO occ.prediction (id, zone_id, issued_at, target_ts, count, presence_prob, source)
                   VALUES (%s, 'z-a', %s, %s, 0, 0.6, 'PREDICTED')""", (str(uuid.uuid4()), at, at))
    c = predict.comfort_constraints("z-a", None, at)
    assert c["strictness"] == "OCCUPIED_LOW" and c["t_max_degc"] == 27.0

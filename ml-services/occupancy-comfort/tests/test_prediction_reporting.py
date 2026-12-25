"""What an occupancy prediction says about its own inputs: which ones the model had to fill
(assumptions). The values themselves are pinned in test_phase1_regression."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.test_occupancy_comfort import assert_contract, trained  # noqa: F401 - session fixture
from tests.test_phase1_regression import active, ask, gap, linear_with_sensors  # noqa: F401 - session fixture

RESPONSE = "occupancy-comfort.v1.yaml#/components/schemas/OccupancyResponse"
WINDOW = ("2022-02-01T00:00:00Z", "2022-02-20T00:00:00Z")   # covers the whole lookback of ask()


def assumptions(response: dict) -> dict:
    assert_contract(response, RESPONSE)
    return {z["zone_id"]: z["assumptions"] for z in response["predictions"]}


# ---------------------------------------------------------------- filled inputs (step 3)
def test_nothing_missing_gives_empty_lists(linear_with_sensors, env):  # noqa: F811
    with active(env, linear_with_sensors["model_id"]):
        assert assumptions(ask()) == {"z-a": [], "z-b": []}


def test_one_dead_sensor_is_one_entry_for_its_zone_only(linear_with_sensors, env):  # noqa: F811
    """CO2 feeds two inputs at four horizons; the caller gets one entry, and the other zone none."""
    with active(env, linear_with_sensors["model_id"]), gap(env, "z-a", "co2", *WINDOW):
        found = assumptions(ask())
    assert found["z-b"] == []
    assert found["z-a"] == [{"field": "co2", "value": None, "unit": None,
                             "reason": "no data in the 8-day lookback; affects horizons 15, 30, 60, 1440 min; "
                                       "filled with the training median"}]


@pytest.mark.parametrize("start,end,reason", [
    ("2022-02-14T03:00:00Z", "2022-02-14T03:15:00Z", "no value at the issue time"),
    ("2022-02-14T02:00:00Z", "2022-02-14T02:15:00Z", "no value 1 h before the issue time"),
])
def test_a_short_sensor_gap_says_what_is_missing(linear_with_sensors, env, start, end, reason):  # noqa: F811
    with active(env, linear_with_sensors["model_id"]), gap(env, "z-a", "co2", start, end):
        entry, = assumptions(ask())["z-a"]
    assert entry["field"] == "co2" and entry["reason"].startswith(reason)


def test_missing_last_week_names_only_the_horizon_that_uses_it(linear_with_sensors, env):  # noqa: F811
    """Presence and count are missing for the same reason: one entry. Only the day-ahead target
    (2022-02-15 03:00) has its last-week value in the gap."""
    week_ago = ("2022-02-08T03:00:00Z", "2022-02-08T03:15:00Z")
    with active(env, linear_with_sensors["model_id"]), gap(env, "z-b", "occupancy_count", *week_ago), \
            gap(env, "z-b", "occupancy_presence", *week_ago):
        found = assumptions(ask())
    assert found["z-a"] == []
    assert found["z-b"] == [{"field": "occupancy_last_week", "value": None, "unit": None,
                             "reason": "no value one week before the target time; affects horizons 1440 min; "
                                       "filled with the training median"}]


def test_count_gap_with_presence_known_is_reported_as_count(linear_with_sensors, env):  # noqa: F811
    with active(env, linear_with_sensors["model_id"]), gap(env, "z-a", "occupancy_count", *WINDOW):
        found = assumptions(ask())
    assert [(a["field"], a["reason"].split(";")[0]) for a in found["z-a"]] == [
        ("occupancy_count", "no data in the 8-day lookback")]
    assert found["z-b"] == []


def test_recent_occupancy_gap(linear_with_sensors, env):  # noqa: F811
    recent = ("2022-02-14T02:30:00Z", "2022-02-14T03:00:00Z")
    with active(env, linear_with_sensors["model_id"]), gap(env, "z-a", "occupancy_count", *recent), \
            gap(env, "z-a", "occupancy_presence", *recent):
        entry, = assumptions(ask())["z-a"]
    assert entry["field"] == "occupancy_recent" and entry["reason"].startswith("gaps in the last 45 min;")


def test_xgboost_says_it_handles_the_gap_itself(trained, env):  # noqa: F811
    with active(env, trained[("xgboost", "WITH_SENSORS")]["model_id"]), gap(env, "z-a", "co2", *WINDOW):
        entry, = assumptions(ask(zones=["z-a"], horizons=[60]))["z-a"]
    assert entry["reason"] == ("no data in the 8-day lookback; affects horizons 60 min; "
                               "handled by the model as a missing value")


# ---------------------------------------------------------------- true lead time (step 4)
@pytest.mark.parametrize("issue,data_through", [
    ("2022-02-14T03:00:00Z", "2022-02-14T03:15:00Z"),
    ("2022-02-14T03:07:30Z", "2022-02-14T03:15:00Z"),   # not on a 15-min boundary: floored first
])
def test_lead_time_counts_from_the_end_of_the_data(linear_with_sensors, env, issue, data_through):  # noqa: F811
    """The step labelled 03:00 covers 03:00-03:15, so the data run to 03:15 and the next step
    (horizon 15) starts exactly there: no lead at all."""
    with active(env, linear_with_sensors["model_id"]):
        response = ask(issue)
    assert_contract(response, RESPONSE)
    assert response["data_through"] == data_through
    for zone in response["predictions"]:
        assert [(p["horizon_min"], p["lead_time_min"]) for p in zone["forecast"]] == [
            (15, 0), (30, 15), (60, 45), (1440, 1425)]
        for p in zone["forecast"]:   # the lead is the time from the last data to the start of the target step
            lead = pd.Timestamp(p["target_time"]) - pd.Timestamp(response["data_through"])
            assert lead == pd.Timedelta(minutes=p["lead_time_min"])

"""A value filled in over a gap must not pass for a measured one: control by current occupancy relies on it."""

from __future__ import annotations

from contextlib import contextmanager

import pandas as pd
import pytest
import yaml

from occupancy import predict
from tests.conftest import REPO
from tests.test_phase1_regression import ISSUE, active, ask


@contextmanager
def filled(admin, zone: str, types=("occupancy_count", "occupancy_presence")):
    """The zone's occupancy at the issue time was filled in by ingestion (quality 1); its value is unchanged."""
    where = "point_id IN (SELECT id FROM core.point WHERE zone_id = %s AND point_type = ANY(%s)) AND ts = %s"
    assert admin.execute(f"UPDATE ts.observation SET quality = 1 WHERE {where}", (zone, list(types), ISSUE)).rowcount == len(types)
    try:
        yield
    finally:
        admin.execute(f"UPDATE ts.observation SET quality = 0 WHERE {where}", (zone, list(types), ISSUE))


def test_a_filled_step_is_marked_and_nothing_else_changes(env, linear_with_sensors):
    with active(env, linear_with_sensors["model_id"]):
        before = ask()["predictions"]
        with filled(env, "z-a"):
            after = ask()["predictions"]
            forecast = predict.forecast_comfort({"building_id": "b-room", "zone_ids": ["z-a", "z-b"], "issue_time": pd.Timestamp(ISSUE), "horizons_min": [60]})
    assert [z["current"]["measured"] for z in before] == [True, True]
    assert [z["current"]["measured"] for z in after] == [False, True]
    for a, b in zip(before, after):
        assert {k: v for k, v in a["current"].items() if k != "measured"} == {k: v for k, v in b["current"].items() if k != "measured"}
        assert a["forecast"] == b["forecast"]
    assert [z["current"]["occupancy"]["measured"] for z in forecast["forecasts"]] == [False, True]


def test_the_flag_follows_the_series_that_gave_the_value(env, linear_with_sensors):
    """The count decides where it exists, so a filled presence value beside a measured count does not matter."""
    with active(env, linear_with_sensors["model_id"]), filled(env, "z-a", ("occupancy_presence",)):
        assert ask()["predictions"][0]["current"]["measured"] is True


def test_the_basis_of_the_limits_says_so_too(env):
    at = pd.Timestamp(ISSUE)
    measured = predict.comfort_constraints("z-a", None, at)
    with filled(env, "z-a"):
        gap = predict.comfort_constraints("z-a", None, at)
    assert "measured at 2022-02-14T03:00:00Z" in measured["basis"]
    assert "measured" not in gap["basis"] and "filled in over a gap at 2022-02-14T03:00:00Z" in gap["basis"]
    assert {k: v for k, v in measured.items() if k != "basis"} == {k: v for k, v in gap.items() if k != "basis"}


def test_consumers_that_do_not_know_the_field_keep_working():
    spec = yaml.safe_load((REPO / "contracts/openapi/occupancy-comfort.v1.yaml").read_text())["components"]["schemas"]["OccupancyNow"]
    assert spec["properties"]["measured"]["type"] == "boolean" and "measured" not in spec["required"]
    source = yaml.safe_load((REPO / "contracts/openapi/common.v1.yaml").read_text())["components"]["schemas"]["OccupancySource"]
    assert source["enum"] == ["MEASURED_COUNT", "MEASURED_PRESENCE", "PREDICTED", "SYNTHETIC_SCHEDULE"]     # no new value to trip over

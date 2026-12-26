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


@contextmanager
def occupancy_at_issue(admin, zone: str, count: float | None, presence: float, quality: int):
    """Another occupancy at the issue time, with its quality; count None removes the count. Restored afterwards."""
    kept = admin.execute("""SELECT o.point_id, p.point_type, o.value, o.quality FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                            WHERE p.zone_id = %s AND p.point_type IN ('occupancy_count', 'occupancy_presence') AND o.ts = %s""", (zone, ISSUE)).fetchall()
    assert len(kept) == 2

    def put(point_id, value, q):
        admin.execute("UPDATE ts.observation SET value = %s, quality = %s WHERE point_id = %s AND ts = %s", (value, q, point_id, ISSUE))
    for point_id, point_type, value, _ in kept:
        if point_type == "occupancy_presence":
            put(point_id, presence, quality)
        else:      # quality 4 (out of range) reads as no value
            put(point_id, value if count is None else count, 4 if count is None else quality)
    try:
        yield
    finally:
        for point_id, _, value, q in kept:
            put(point_id, value, q)


def limits(c: dict) -> dict:
    return {k: v for k, v in c.items() if k != "basis"}


def test_the_basis_of_the_limits_says_so_too(env):
    """A filled "occupied" keeps the limits of the same measured value; only the reason differs."""
    at = pd.Timestamp(ISSUE)
    measured = predict.comfort_constraints("z-a", None, at)
    with filled(env, "z-a"):
        gap = predict.comfort_constraints("z-a", None, at)
    assert measured["strictness"] != "UNOCCUPIED"
    assert "measured at 2022-02-14T03:00:00Z" in measured["basis"]
    assert "measured" not in gap["basis"] and "filled in over a gap at 2022-02-14T03:00:00Z" in gap["basis"]
    assert limits(measured) == limits(gap)


@pytest.mark.parametrize("count", [0.0, None])
def test_a_filled_empty_step_gets_the_limits_of_unknown_occupancy(env, count):
    """A guess must not relax the limits: only a measured empty step may."""
    at = pd.Timestamp(ISSUE)
    unknown = predict.comfort_constraints("z-a", None, None)
    with occupancy_at_issue(env, "z-a", count, 0.0, quality=1):
        guess = predict.comfort_constraints("z-a", None, at)
    with occupancy_at_issue(env, "z-a", count, 0.0, quality=0):
        empty = predict.comfort_constraints("z-a", None, at)
    assert limits(guess) == limits(unknown) and guess["strictness"] == "OCCUPIED_HIGH"
    assert "filled in over a gap at 2022-02-14T03:00:00Z" in guess["basis"] and "unknown" in guess["basis"]
    assert empty["strictness"] == "UNOCCUPIED" and "measured at 2022-02-14T03:00:00Z" in empty["basis"]


@pytest.mark.parametrize("count, level", [(1.0, "OCCUPIED_LOW"), (19.0, "OCCUPIED_LOW"), (20.0, "OCCUPIED_HIGH"), (None, "OCCUPIED_LOW")])
def test_a_filled_occupied_step_is_never_looser_than_a_measured_one(env, count, level):
    at = pd.Timestamp(ISSUE)
    for quality in (0, 1):
        with occupancy_at_issue(env, "z-a", count, 1.0, quality):
            assert predict.comfort_constraints("z-a", None, at)["strictness"] == level


@pytest.mark.parametrize("count", [0.0, None])
def test_the_zone_score_treats_a_filled_step_as_unknown_occupancy(env, count):
    """A filled "empty" step may have had people in it: it is scored. Every filled step is reported as unknown."""
    start = pd.Timestamp("2022-02-14T00:00:00Z")

    def score(presence, quality):
        with occupancy_at_issue(env, "z-a", count if presence == 0 else 5.0, presence, quality):
            return predict.zone_score("z-a", start, start + pd.Timedelta(days=1))
    occupied, empty = score(1.0, 0), score(0.0, 0)
    assert occupied["unknown_occupancy_h"] == empty["unknown_occupancy_h"] == 0
    assert empty["assessed_h"] == occupied["assessed_h"] - 0.25          # a measured empty step is left out
    for filled_step in (score(0.0, 1), score(1.0, 1)):                   # filled "empty", filled "occupied"
        assert filled_step == {**occupied, "unknown_occupancy_h": 0.25}


def test_consumers_that_do_not_know_the_field_keep_working():
    spec = yaml.safe_load((REPO / "contracts/openapi/occupancy-comfort.v1.yaml").read_text())["components"]["schemas"]["OccupancyNow"]
    assert spec["properties"]["measured"]["type"] == "boolean" and "measured" not in spec["required"]
    source = yaml.safe_load((REPO / "contracts/openapi/common.v1.yaml").read_text())["components"]["schemas"]["OccupancySource"]
    assert source["enum"] == ["MEASURED_COUNT", "MEASURED_PRESENCE", "PREDICTED", "SYNTHETIC_SCHEDULE"]     # no new value to trip over

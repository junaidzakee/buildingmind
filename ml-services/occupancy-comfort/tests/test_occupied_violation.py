"""Comfort results say whether a step counts as a violation: an uncomfortable empty room does not,
and unknown occupancy is treated as occupied, as the zone score does."""

from __future__ import annotations

import pandas as pd
import pytest

from bm_common import db
from occupancy import comfort, features, predict
from occupancy.data import load_zones
from tests.test_occupancy_comfort import assert_contract
from tests.test_phase1_regression import gap

COMFORTABLE, UNCOMFORTABLE = 26.0, 21.0   # degC, at 29.5 degC outdoors (0.46 clo)


def result(temperature: float, standard: str = "ISO7730_PMV", **occupancy) -> dict:
    r, = comfort.evaluate([{"ref": "x", "air_temperature_degc": temperature, "outdoor_temperature_degc": 29.5,
                            **occupancy}], standard)
    assert_contract(r, "occupancy-comfort.v1.yaml#/components/schemas/ComfortResult")
    return r


@pytest.mark.parametrize("standard,uncomfortable", [("ISO7730_PMV", UNCOMFORTABLE), ("ADAPTIVE_EN16798", 33.0)])
@pytest.mark.parametrize("occupancy,basis,counts", [
    ({"occupancy_count": 12}, "OCCUPIED", True),
    ({"occupancy_count": 0.5}, "OCCUPIED", True),
    ({"occupancy_count": 0}, "UNOCCUPIED", False),
    ({"occupancy_count": None}, "UNKNOWN_ASSUMED_OCCUPIED", True),
    ({}, "UNKNOWN_ASSUMED_OCCUPIED", True),
])
def test_violation_needs_discomfort_and_possible_occupants(standard, uncomfortable, occupancy, basis, counts):
    good, bad = result(COMFORTABLE, standard, **occupancy), result(uncomfortable, standard, **occupancy)
    assert good["within_limits"] and not bad["within_limits"]
    assert good["occupancy_basis"] == bad["occupancy_basis"] == basis
    assert good["occupied_violation"] is False and bad["occupied_violation"] is counts


def test_occupancy_changes_neither_pmv_nor_assumptions():
    results = [result(UNCOMFORTABLE, occupancy_count=n) for n in (12, 0, None)]
    for r in results:
        del r["occupied_violation"], r["occupancy_basis"]
    assert results[0] == results[1] == results[2]


def test_summed_violations_agree_with_the_zone_score(env):
    """A caller that sends a zone's steps gets the zone score's violation hours, with occupied, empty
    and unknown steps in the window."""
    start, end = pd.Timestamp("2022-02-14T00:00:00Z"), pd.Timestamp("2022-02-15T00:00:00Z")
    unknown = ("2022-02-14T02:00:00Z", "2022-02-14T04:00:00Z")
    with gap(env, "z-a", "occupancy_count", *unknown), gap(env, "z-a", "occupancy_presence", *unknown):
        score = predict.zone_score("z-a", start, end)
        with db.connect() as conn:
            frame = load_zones(conn, "b-room", ["z-a"], start, end)["z-a"]
    presence = features.occupied(frame)[0]
    assert set(presence.dropna()) == {0.0, 1.0} and presence.isna().sum() == 8
    count = frame["occupancy_count"]
    items = [{"ref": str(t), "air_temperature_degc": frame["zone_air_temperature"][t],
              "relative_humidity_pct": frame["indoor_humidity"][t],
              "outdoor_temperature_degc": frame["outdoor_temperature"][t],
              "occupancy_count": None if pd.isna(count[t]) else count[t]} for t in frame.index]
    results = comfort.evaluate(items)
    hours = sum(r["occupied_violation"] for r in results) * 0.25
    assert hours == score["violation_zone_h"] > 0
    assert sum(not r["within_limits"] for r in results) * 0.25 > hours   # empty steps were outside limits too

"""S1 uses only the holidays of the building's own region."""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd
import pytest

from bm_common import db
from forecasting import features
from forecasting.data import LOOKAHEAD, LOOKBACK, building_info, load_frame

SWISS, SINGAPORE = date(2022, 1, 1), date(2022, 2, 1)   # New Year; Chinese New Year


@pytest.fixture()
def both_regions(env):
    """Singapore's holidays loaded next to Zurich's, as Phase 2 will do."""
    env.execute("INSERT INTO ctx.holiday (region, day, name) VALUES ('SG', %s, 'Chinese New Year')", (SINGAPORE,))
    yield env
    env.execute("DELETE FROM ctx.holiday WHERE region = 'SG'")


@pytest.fixture()
def moved(env):
    """Puts the test building in another timezone for one test."""
    def move(timezone: str) -> None:
        env.execute("UPDATE core.building SET timezone = %s WHERE id = 'b-syn'", (timezone,))
    yield move
    move("Europe/Zurich")


def info():
    with db.connect() as conn:
        return building_info(conn, "b-syn", "electric_power_total")


def test_a_swiss_building_gets_only_swiss_holidays(both_regions):
    assert info().holidays == {SWISS}


def test_a_singapore_building_gets_only_singapore_holidays(both_regions, moved):
    moved("Asia/Singapore")
    assert info().holidays == {SINGAPORE}


def test_an_unknown_timezone_gets_no_holidays_and_a_warning(both_regions, moved, caplog):
    moved("America/New_York")
    with caplog.at_level(logging.WARNING, logger="bm.forecasting"):
        assert info().holidays == set()
    assert "b-syn" in caplog.text and "America/New_York" in caplog.text


@pytest.mark.parametrize("horizon", [15, 1440])
def test_features_of_the_test_building_are_what_they_were(both_regions, horizon):
    """Before the change every row of ctx.holiday was used, and only CH-ZH was loaded: the features
    equal those built with exactly that set, Singapore's rows now present or not."""
    start = pd.Timestamp("2021-12-30T00:00:00Z")
    with db.connect() as conn:
        now = building_info(conn, "b-syn", "electric_power_total")
        frame = load_frame(conn, "b-syn", start - LOOKBACK, start + timedelta(days=40) + LOOKAHEAD)
    args = (frame, "electric_power_total", horizon, "ENERGY_WEATHER_OCCUPANCY", now.timezone)
    before, after = features.build(*args, {SWISS}), features.build(*args, now.holidays)
    pd.testing.assert_frame_equal(after.X, before.X, check_exact=True)
    assert after.X["is_holiday"].sum() == 96   # one local day, and not Chinese New Year

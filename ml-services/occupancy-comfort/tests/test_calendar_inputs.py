"""Holidays and season (feature set CALENDAR_HOLIDAYS)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date

import numpy as np
import pandas as pd
import pytest

from bm_common import db, registry
from bm_common.problems import ApiError
from occupancy import data, features, training
from tests.test_phase1_regression import active, ask

SG_DAY = date(2022, 2, 1)   # a Tuesday


def frame(start: str, days: int) -> dict[str, pd.DataFrame]:
    index = pd.date_range(start, periods=days * 96, freq="15min", tz="UTC")
    busy = pd.Series(((index.hour >= 1) & (index.hour < 9)).astype(float), index=index)
    return {"z": pd.DataFrame({"occupancy_presence": busy, "occupancy_presence_measured": True}, index=index)}


@contextmanager
def holidays_in(admin, *rows: tuple[str, str]):
    for region, day in rows:
        admin.execute("INSERT INTO ctx.holiday (region, day, name) VALUES (%s, %s, 'test')", (region, day))
    try:
        yield
    finally:
        for region, day in rows:
            admin.execute("DELETE FROM ctx.holiday WHERE region = %s AND day = %s", (region, day))


def build(frames, h, holidays, tz="Asia/Singapore", feature_set="CALENDAR_HOLIDAYS", **inputs):
    return features.build(frames, ["z"], h, feature_set, tz, False, [], inputs={"holiday": True, "season": True, **inputs},
                          holidays=holidays)


@pytest.mark.parametrize("h", [15, 1440])
def test_a_holiday_is_the_local_date_of_the_target(h):
    """Singapore is UTC+8: 1 February local runs from 31 January 16:00 to 1 February 16:00 UTC."""
    fs = build(frame("2022-01-25", 14), h, {SG_DAY})
    days = fs.meta["target_time"][fs.X["is_holiday"].to_numpy() == 1]
    assert days.min() == pd.Timestamp("2022-01-31T16:00Z") and days.max() == pd.Timestamp("2022-02-01T15:45Z")
    assert len(days) == 96


def test_season_is_the_local_day_of_the_year_of_the_target():
    fs = build(frame("2021-12-28", 6), 60, {SG_DAY})
    turn = (fs.meta["target_time"] == pd.Timestamp("2021-12-31T16:00Z")).to_numpy()   # 1 January, 00:00 local
    assert fs.X["doy_sin"][turn].item() == pytest.approx(np.sin(2 * np.pi / 365.25))
    assert fs.X["doy_cos"][turn].item() == pytest.approx(np.cos(2 * np.pi / 365.25))


def test_a_year_without_a_holiday_calendar_is_unknown_not_holiday_free():
    fs = build(frame("2022-12-25", 14), 15, {SG_DAY})   # the calendar covers 2022 only
    local_year = pd.DatetimeIndex(fs.meta["target_time"]).tz_convert("Asia/Singapore").year
    assert (fs.X["is_holiday"][local_year == 2022] == 0).all()
    assert fs.X["is_holiday"][local_year == 2023].isna().all()
    assert features.missing_inputs({"is_holiday"}, frame("2022-12-25", 1)["z"], [], 8) == {
        "public_holiday": "no holiday calendar for the target's year"}


def test_only_the_buildings_own_region_is_read(env):
    with holidays_in(env, ("SG", "2022-02-01"), ("CH-ZH", "2022-01-03")), db.connect() as conn:
        assert data.load_holidays(conn, "Asia/Singapore") == {date(2022, 2, 1)}
        assert data.load_holidays(conn, "Europe/Zurich") == {date(2022, 1, 3)}
        assert data.load_holidays(conn, "Europe/Paris") == set()   # unknown region


def test_what_cannot_be_used_is_left_out_with_a_reason():
    short, long = frame("2022-01-01", 30), frame("2021-01-01", 366)

    def choose(frames, holidays, tz="Asia/Singapore"):
        return features.calendar_inputs("CALENDAR_HOLIDAYS", frames, holidays, tz)

    inputs, left_out = choose(short, {SG_DAY})
    assert inputs == {"holiday": True, "season": False}
    assert left_out == {"season": "the training data span 30 days; a season input needs a full year"}
    assert choose(long, {SG_DAY}) == ({"holiday": True, "season": True}, {})
    inputs, left_out = choose(long, set(), "Europe/Paris")
    assert inputs == {"holiday": False, "season": True}
    assert left_out == {"holiday": "no holiday region is known for timezone Europe/Paris"}
    assert choose(long, {date(2019, 1, 1)})[1] == {"holiday": "no SG holidays loaded for the training period"}
    with pytest.raises(ApiError) as e:                       # nothing left: it would be CALENDAR_LAGS by another name
        choose(short, set())
    assert e.value.code == "CAPABILITY_MISSING"
    assert features.calendar_inputs("CALENDAR_LAGS", short, set(), "Asia/Singapore") == ({}, {})


def test_existing_feature_sets_do_not_change():
    frames = frame("2022-01-25", 14)
    before = features.build(frames, ["z"], 60, "CALENDAR_LAGS", "Asia/Singapore", False)
    after = build(frames, 60, {SG_DAY}, feature_set="CALENDAR_LAGS")
    pd.testing.assert_frame_equal(before.X, after.X)
    assert not {"is_holiday", "doy_sin", "doy_cos"} & set(before.X)


def test_train_and_serve_with_holidays(env):
    request = {"building_id": "b-room", "algorithm": "linear", "config": {"feature_set": "CALENDAR_HOLIDAYS", "horizons": [60]}}
    with holidays_in(env, ("SG", "2022-02-01"), ("CH-ZH", "2022-01-03")):
        model = training.train(request)
        with db.connect() as conn:
            row = registry.get(conn, "occupancy-comfort", model["model_id"])
        bundle = registry.load(row)
        assert "is_holiday" in bundle["models"][60]["columns"] and "doy_sin" not in bundle["models"][60]["columns"]
        assert "span 30 days" in row["metrics"]["left_out"]["season"]
        with active(env, model["model_id"]):
            served = ask(horizons=[60])["predictions"]
    assert all(z["assumptions"] == [] for z in served)
    with active(env, model["model_id"]):                     # the calendar is gone: said, not hidden
        gone = ask(horizons=[60])["predictions"]
    assert [a["field"] for a in gone[0]["assumptions"]] == ["public_holiday"]

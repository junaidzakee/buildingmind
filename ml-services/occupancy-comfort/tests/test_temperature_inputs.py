"""Temperature inputs (feature sets WITH_TEMPERATURE and CALENDAR_HOLIDAYS_TEMPERATURE)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from bm_common import db, registry
from bm_common.problems import ApiError
from occupancy import FEATURE_SETS, features, training
from tests.test_phase1_regression import active, ask, gap

TEMPERATURES = ["zone_air_temperature", "outdoor_temperature"]
COLUMNS = {f"{t}_{e}" for t in TEMPERATURES for e in ("now", "change_1h", "mean_24h")}
INPUTS = {"holiday": True, "season": True, "temperatures": TEMPERATURES}
WINDOW = ("2022-02-01T00:00:00Z", "2022-02-20T00:00:00Z")


def frame(days: int = 16) -> pd.DataFrame:
    index = pd.date_range("2022-02-01", periods=days * 96, freq="15min", tz="UTC")
    rng = np.random.default_rng(3)
    count = pd.Series(rng.poisson(2, len(index)).astype(float), index=index)
    out = pd.DataFrame({"occupancy_count": count, "occupancy_presence": (count > 0).astype(float),
                        "occupancy_count_measured": True, "occupancy_presence_measured": True}, index=index)
    for name in (*TEMPERATURES, "co2"):
        out[name] = 20 + rng.normal(size=len(index)).cumsum() / 10
    return out


def build(f: pd.DataFrame, feature_set: str, h: int = 60) -> features.FeatureSet:
    return features.build({"z": f}, ["z"], h, feature_set, "Europe/Zurich", True, ["co2"], inputs=INPUTS,
                          holidays={date(2022, 2, 8)})


def test_the_sets_add_exactly_their_own_group():
    columns = {s: set(build(frame(), s).X) for s in FEATURE_SETS}
    base = columns["CALENDAR_LAGS"]
    calendar = {"is_holiday", "doy_sin", "doy_cos"}
    assert columns["WITH_TEMPERATURE"] - base == COLUMNS and base < columns["WITH_TEMPERATURE"]
    assert columns["CALENDAR_HOLIDAYS"] - base == calendar
    assert columns["CALENDAR_HOLIDAYS_TEMPERATURE"] - base == COLUMNS | calendar
    assert columns["WITH_SENSORS"] - base == {"co2_now", "co2_change_1h"}


def test_values():
    f = frame()
    X = build(f, "WITH_TEMPERATURE").X
    t = f["zone_air_temperature"]
    assert X["zone_air_temperature_now"].iloc[500] == t.iloc[500]
    assert X["zone_air_temperature_change_1h"].iloc[500] == pytest.approx(t.iloc[500] - t.iloc[496])
    assert X["zone_air_temperature_mean_24h"].iloc[500] == pytest.approx(t.iloc[405:501].mean())


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
@pytest.mark.parametrize("h", [15, 30, 60, 1440])
def test_nothing_after_the_issue_time_is_an_input(feature_set, h):
    """Every measured value after the issue time is replaced; no input up to it may move."""
    f = frame()
    cut = 1000
    changed = f.copy()
    numbers = [c for c in f if not c.endswith("_measured")]
    changed.iloc[cut + 1:, [f.columns.get_loc(c) for c in numbers]] = 77.0
    before, after = build(f, feature_set, h), build(changed, feature_set, h)
    pd.testing.assert_frame_equal(before.X.iloc[:cut + 1], after.X.iloc[:cut + 1])
    assert not before.X.iloc[cut + 1:].equals(after.X.iloc[cut + 1:])   # the change does reach later rows


def test_a_temperature_without_training_data_is_left_out_with_a_reason():
    f = frame().drop(columns="outdoor_temperature")
    assert features.available_temperatures("WITH_TEMPERATURE", {"z": f}) == (
        ["zone_air_temperature"], {"outdoor_temperature": "no data in the training period"})
    assert features.available_temperatures("CALENDAR_LAGS", {"z": f}) == ([], {})
    with pytest.raises(ApiError) as e:
        features.available_temperatures("WITH_TEMPERATURE", {"z": f.drop(columns="zone_air_temperature")})
    assert e.value.code == "CAPABILITY_MISSING"


@pytest.fixture(scope="module")
def model(session_env):
    return training.train({"building_id": "b-room", "algorithm": "linear", "config": {"feature_set": "WITH_TEMPERATURE"}})


def reported(admin, model, zone, point_type, start, end) -> dict:
    with active(admin, model["model_id"]), gap(admin, zone, point_type, start, end):
        return {z["zone_id"]: z["assumptions"] for z in ask()["predictions"]}


def test_missing_temperatures_are_reported(model, env):
    with db.connect() as conn:
        bundle = registry.load(registry.get(conn, "occupancy-comfort", model["model_id"]))
    assert COLUMNS <= set(bundle["models"][60]["columns"])
    with active(env, model["model_id"]):
        assert all(z["assumptions"] == [] for z in ask()["predictions"])
    found = reported(env, model, "z-a", "zone_air_temperature", *WINDOW)
    assert found["z-b"] == []
    assert found["z-a"] == [{"field": "zone_air_temperature", "value": None, "unit": None,
                             "reason": "no data in the 8-day lookback; affects horizons 15, 30, 60, 1440 min; "
                                       "filled with the training median"}]
    outdoor = "point_id IN (SELECT id FROM core.point WHERE building_id = 'b-room' AND point_type = 'outdoor_temperature')"
    env.execute(f"UPDATE ts.observation SET quality = 4 WHERE {outdoor}")    # one sensor for the building
    try:
        with active(env, model["model_id"]):
            found = {z["zone_id"]: z["assumptions"] for z in ask()["predictions"]}
    finally:
        env.execute(f"UPDATE ts.observation SET quality = 0 WHERE {outdoor}")
    assert [[a["field"] for a in found[z]] for z in ("z-a", "z-b")] == [["outdoor_temperature"]] * 2


@pytest.mark.parametrize("start,end,reason", [
    ("2022-02-14T03:00:00Z", "2022-02-14T03:15:00Z", "no value at the issue time;"),
    ("2022-02-14T02:00:00Z", "2022-02-14T02:15:00Z", "no value 1 h before the issue time;"),
    ("2022-02-13T00:00:00Z", "2022-02-14T01:45:00Z", "under 6 h of values in the last 24 h;"),
])
def test_a_short_temperature_gap_says_what_is_missing(model, env, start, end, reason):
    entry, = reported(env, model, "z-a", "zone_air_temperature", start, end)["z-a"]
    assert entry["field"] == "zone_air_temperature" and entry["reason"].startswith(reason)

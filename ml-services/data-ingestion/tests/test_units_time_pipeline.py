"""Pure functions: units, time zones (including mislabelled DST), quality and resampling."""

import numpy as np
import pandas as pd
import pytest

from bm_common import points
from ingestion.pipeline import canonicalise
from ingestion.timeutil import to_utc


def test_unit_conversions():
    assert points.convert(212.0, "degF", "zone_air_temperature") == pytest.approx(100.0)
    assert points.convert(1500.0, "W", "electric_power_total") == pytest.approx(1.5)
    assert points.convert(0.1, "kWh/5min", "lighting_power") == pytest.approx(1.2)  # 0.1 kWh in 5 min = 1.2 kW
    assert points.convert(3600.0, "CMH", "supply_air_flow") == pytest.approx(1.0)
    assert points.convert(50.0, "%", "valve_position") == pytest.approx(0.5)
    assert points.convert(36.0, "km/h", "wind_speed") == pytest.approx(10.0)
    assert points.convert(21.0, "Celsius", "zone_air_temperature") == 21.0
    with pytest.raises(points.UnitError):
        points.converter("degC", "electric_power_total")
    with pytest.raises(points.UnitError):
        points.canonical_unit("no_such_type")


def test_spring_dst_hour_is_dropped_and_rest_shift_by_offset():
    raw = pd.Series(["2020-03-29 01:45", "2020-03-29 02:00", "2020-03-29 02:45", "2020-03-29 03:00"])
    idx = to_utc(raw, "Europe/Zurich", "%Y-%m-%d %H:%M")
    assert idx[0] == pd.Timestamp("2020-03-29T00:45Z")      # CET (+1)
    assert pd.isna(idx[1]) and pd.isna(idx[2])               # 02:xx does not exist that night
    assert idx[3] == pd.Timestamp("2020-03-29T01:00Z")      # CEST (+2)


def test_autumn_ambiguous_hour_is_read_as_first_occurrence():
    raw = pd.Series(["2019-10-27 01:45", "2019-10-27 02:15", "2019-10-27 03:00"])
    idx = to_utc(raw, "Europe/Zurich", "%Y-%m-%d %H:%M")
    assert list(idx) == [pd.Timestamp("2019-10-26T23:45Z"), pd.Timestamp("2019-10-27T00:15Z"),
                         pd.Timestamp("2019-10-27T02:00Z")]


def test_offsets_and_utc_sources():
    assert to_utc(pd.Series(["2021-09-07 08:00 +08:00"]), "Asia/Singapore")[0] == pd.Timestamp("2021-09-07T00:00Z")
    assert to_utc(pd.Series(["2019-07-01T00:00"]), "UTC", "%Y-%m-%dT%H:%M")[0] == pd.Timestamp("2019-07-01T00:00Z")
    with pytest.raises(ValueError):
        to_utc(pd.Series(["2021-09-07 08:00 +08:00", "2021-09-07 08:05"]), "UTC")


def _mapping(**over):
    m = {"resample": {"step_min": 15, "aggregation": {"default": "mean"}},
         "quality": {"rules": [{"when_column": "filled", "equals": 1, "apply_to": "all", "quality": 1},
                               {"when_column": "synthetic", "equals": 1, "apply_to": ["occ"], "quality": 2}],
                     "plausible_ranges": {"zone_air_temperature": [10, 35]}}}
    m.update(over)
    return m


def test_canonicalise_quality_range_and_resampling():
    idx = pd.date_range("2022-07-15T10:00Z", periods=6, freq="5min")
    df = pd.DataFrame({"t": [20.0, 21.0, 22.0, 50.0, np.nan, 24.0], "filled": [0, 1, 0, 0, 0, 0],
                       "synthetic": [1] * 6, "occ": [3] * 6}, index=idx)
    s = canonicalise(df, {"column": "t", "point_type": "zone_air_temperature", "unit": "degC", "kind": "sensor"},
                     _mapping(), "z-1").frame
    assert list(s.index) == [pd.Timestamp("2022-07-15T10:00Z"), pd.Timestamp("2022-07-15T10:15Z")]
    assert s["value"].tolist() == [21.0, 37.0]          # mean; NaN dropped
    assert s["quality"].tolist() == [1, 4]              # gap-filled; then out of range (50 degC)

    occ = canonicalise(df, {"column": "occ", "point_type": "occupancy_synthetic", "unit": "count", "kind": "sensor"},
                       _mapping(), None).frame
    assert set(occ["quality"]) == {2}                    # synthetic rule applies only to listed column


def test_transform_and_per_point_aggregation():
    idx = pd.date_range("2022-07-15T10:00Z", periods=3, freq="5min")
    df = pd.DataFrame({"p": [0.0, 1.0, 0.0]}, index=idx)
    m = _mapping(resample={"step_min": 15, "aggregation": {"default": "mean", "occupancy_presence": "max"}})
    s = canonicalise(df, {"column": "p", "point_type": "occupancy_presence", "unit": "binary", "kind": "sensor"},
                     m, None).frame
    assert s["value"].tolist() == [1.0]
    neg = canonicalise(pd.DataFrame({"p": [2.0]}, index=idx[:1]),
                       {"column": "p", "point_type": "hvac_power", "unit": "kW", "kind": "meter",
                        "transform": {"scale": 0.5, "sign": -1}}, m, None).frame
    assert neg["value"].tolist() == [-1.0]


def test_sum_aggregation_keeps_empty_buckets_out():
    idx = pd.DatetimeIndex(["2022-07-15T10:00Z", "2022-07-15T10:40Z"])  # nothing in 10:15-10:30
    df = pd.DataFrame({"v": [0.001, 0.002]}, index=idx)
    m = _mapping(resample={"step_min": 15, "aggregation": {"default": "mean", "dhw_volume": "sum"}})
    s = canonicalise(df, {"column": "v", "point_type": "dhw_volume", "unit": "m3", "kind": "meter"}, m, None).frame
    assert list(s.index) == [pd.Timestamp("2022-07-15T10:00Z"), pd.Timestamp("2022-07-15T10:30Z")]
    assert s["quality"].dtype == "int16"


def test_run_ids_keep_sign_and_percent():
    from ingestion.adapters.scenario_runs import snake
    assert snake("FCU_SensorBias_RMTemp_+2C") == "fcu_sensor_bias_rmtemp_plus2c"
    assert snake("FCU_SensorBias_RMTemp_-2C") == "fcu_sensor_bias_rmtemp_minus2c"
    assert snake("FCU_FilterRestriction_10%") == "fcu_filter_restriction_10pct"
    assert snake("FCU_FaultFree") == "fcu_fault_free"

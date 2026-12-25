"""Temperature and humidity forecast: what it may know, which signals it reads, what it stores."""

from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
import pytest

from bm_common import db, registry
from bm_common.jobs import JobContext
from bm_common.problems import ApiError
from occupancy import SERVICE, algorithms, comfort, comfort_forecast as cf, data, worker
from occupancy.data import Signal

SETS = (*cf.FEATURE_SETS, cf.TRUE_FUTURE)
SIGNALS = [Signal("zone_setpoint", "zone_setpoint", True), Signal("valve_position", "valve_position", True),
           Signal("building_heating_power", "heating_power", False), Signal("building_cooling_power", "cooling_power", False)]


class Off:
    def predict(self, X):
        return np.full(len(X), 5.0)


def frame(n: int = 1500, seed: int = 0, **fixed) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq="15min", tz="UTC")
    columns = {"zone_air_temperature": 22 + rng.normal(0, 1, n), "indoor_humidity": 50 + rng.normal(0, 3, n),
               "outdoor_temperature": 10 + rng.normal(0, 3, n), "occupancy_presence": rng.integers(0, 2, n).astype(float),
               "occupancy_count": rng.integers(0, 9, n).astype(float), "hvac_zone_setpoint": 22 + rng.normal(0, 1, n),
               "hvac_valve_position": rng.uniform(0, 1, n), "hvac_building_heating_power": rng.uniform(0, 2, n),
               "hvac_building_cooling_power": rng.uniform(0, 2, n)}
    f = pd.DataFrame({k: fixed.get(k, v) for k, v in columns.items()}, index=idx)
    for t in ("zone_air_temperature", "indoor_humidity", "occupancy_presence", "occupancy_count"):
        f[f"{t}_measured"] = True
    return f


def rows_of(frames, h, feature_set, forecast=None):
    return cf.build(frames, list(frames), h, feature_set, "Europe/Zurich", True, SIGNALS, True, True, forecast)


@pytest.mark.parametrize("h", [15, 60, 1440])
@pytest.mark.parametrize("feature_set", cf.FEATURE_SETS)
def test_nothing_after_the_issue_step_reaches_the_inputs(h, feature_set):
    before = frame()
    issue = before.index[1000]
    after = before.copy()
    values = [c for c in after if not c.endswith("_measured")]
    after.loc[after.index > issue, values] = -999.0
    a, b = (rows_of({"z": f}, h, feature_set) for f in (before, after))
    known = (a.meta["issue"] <= issue).to_numpy()
    pd.testing.assert_frame_equal(a.X[known], b.X[known])
    pd.testing.assert_frame_equal(a.now[known], b.now[known])


def test_the_upper_bound_does_read_the_future_and_can_not_be_registered(env):
    a = frame()
    b = a.copy()
    b.loc[b.index[1001]:, "occupancy_presence"] = 1 - b["occupancy_presence"]
    b.loc[b.index[1001]:, "occupancy_count"] = 1 - b["occupancy_presence"]
    x, y = (rows_of({"z": f}, 15, cf.TRUE_FUTURE).X.loc[1000, "presence_future"] for f in (a, b))
    assert x != y
    with pytest.raises(ApiError):
        cf.train({"building_id": "b-room", "algorithm": "linear", "config": {"feature_set": cf.TRUE_FUTURE}})


def test_groups_are_added_one_at_a_time():
    columns = [set(rows_of({"z": frame()}, 60, s).X.columns) for s in cf.FEATURE_SETS]
    for small, large in zip(columns, columns[1:]):
        assert small < large
    assert not any(c.startswith(("hvac", "presence", "count")) for c in columns[0])
    assert columns[3] - columns[2] == {"presence_forecast"}


@pytest.mark.parametrize("algorithm", cf.ALGORITHMS)
def test_constant_data_give_a_forecast_of_no_change(algorithm):
    n = 1500
    f = frame(n, zone_air_temperature=np.full(n, 23.0), indoor_humidity=np.full(n, 55.0))
    fr = rows_of({"z": f}, 60, "HISTORY_HVAC_OCCUPANCY")
    ok = cf.scorable(fr, True)
    part = {"columns": list(fr.X.columns)}
    for q in cf.QUANTITIES:
        part[q] = algorithms.fit_change(algorithm, fr.X[ok], (fr.target[q] - fr.now[q])[ok].to_numpy(), fr.meta["issue"][ok].reset_index(drop=True), 60)
    out = cf.predict(part, fr, ok)
    assert np.allclose(out["temperature"], 23.0, atol=1e-6) and np.allclose(out["humidity"], 55.0, atol=1e-6)


def test_one_valve_for_heating_and_cooling_is_split_by_mode():
    """Half the time heating, half cooling: the raw valve says nothing, its two parts have opposite effects."""
    n = 4000
    heating = (np.arange(n) // 400) % 2 == 0
    f = frame(n, hvac_building_heating_power=np.where(heating, 1.0, 0.0), hvac_building_cooling_power=np.where(heating, 0.0, 1.0))
    X = rows_of({"z": f}, 15, "HISTORY_HVAC").X
    assert "hvac_valve_position_now" not in X
    valve, mode = f["hvac_valve_position"].to_numpy(), np.where(heating, 1, -1)
    settled = (np.arange(n) % 400) > 96   # a day after the change of mode
    warm, cool = X["hvac_valve_position_heating_now"].to_numpy(), X["hvac_valve_position_cooling_now"].to_numpy()
    assert np.allclose(warm[settled & heating], valve[settled & heating]) and np.all(cool[settled & heating] == 0)
    assert np.allclose(cool[settled & ~heating], valve[settled & ~heating]) and np.all(warm[settled & ~heating] == 0)
    slope = np.linalg.lstsq(np.column_stack([warm, cool, np.ones(n)])[settled], (mode * valve)[settled], rcond=None)[0]
    assert slope[0] == pytest.approx(1, abs=0.01) and slope[1] == pytest.approx(-1, abs=0.01)


def test_points_that_share_a_type_in_a_zone_are_kept_apart(env):
    with db.connect() as conn:
        signals = data.find_signals(conn, "b-room", ["z-a", "z-b"])
        start = pd.Timestamp("2022-02-01T00:00:00Z")
        with_, without = (data.load_zones(conn, "b-room", ["z-a", "z-b"], start, start + pd.Timedelta(days=1), s)
                          for s in (signals, None))
        loft = data.find_signals(conn, "b-loft", ["z-loft"])
    assert [s.name for s in signals] == ["zone_setpoint", "fan_power_1", "fan_power_2"]
    for f in with_.values():
        assert f["hvac_fan_power_1"].max() < 0.2 and f["hvac_fan_power_2"].min() > 4   # an average would be near 2.8
    pd.testing.assert_frame_equal(with_["z-a"][without["z-a"].columns], without["z-a"])   # what occupancy models read
    assert [s.name for s in loft] == ["zone_setpoint", "valve_position", "building_cooling_power", "building_heating_power"]


def test_predicted_occupancy_never_comes_from_a_model_that_saw_the_row(env, loft_occupancy, monkeypatch):
    loaded = cf.load("b-loft")
    with db.connect() as conn:
        occupancy = cf.occupancy_inputs(conn, loft_occupancy["model_id"], "b-loft")
    cuts, end = cf.forward_cuts(loaded.info), pd.Timestamp("2021-05-16T00:00:00Z")
    fits, real = [], algorithms.fit_presence
    monkeypatch.setattr(algorithms, "fit_presence", lambda a, X, y, issue, h, c, **k: fits.append(issue.max()) or real(a, X, y, issue, h, c, **k))
    out = cf.forward_presence(loaded.frames, loaded.info, loaded.holidays, *occupancy, cuts, end, 60)
    assert len(fits) == len(cuts) == 4 and cuts[-1] == pd.Timestamp("2021-05-01T00:00:00Z")
    issue = out.index.get_level_values("issue")
    assert issue.min() >= cuts[0] >= pd.Timestamp("2021-01-29T00:00:00Z") and not out.index.duplicated().any()
    for last, a in zip(fits, cuts):
        assert last + pd.Timedelta(minutes=60) < a      # targets of the fitting rows end before the block

    t = pd.Timestamp("2021-04-10T12:00:00Z")            # the future cannot reach a forecast made at t
    changed = {z: f.copy() for z, f in loaded.frames.items()}
    for f in changed.values():
        f.loc[f.index > t, "occupancy_presence"] = 1 - f["occupancy_presence"]
    again = cf.forward_presence(changed, loaded.info, loaded.holidays, *occupancy, cuts, end, 60)
    known = issue <= t
    np.testing.assert_allclose(again[known], out[known])
    assert not np.allclose(again[~known], out[~known])


def test_predicted_occupancy_needs_enough_training_days(env, trained):
    model = trained[("linear", "CALENDAR_LAGS")]["model_id"]
    with pytest.raises(ApiError, match="too short") as e:     # b-room has 30 training days, like ROBOD
        cf.train({"building_id": "b-room", "algorithm": "linear", "config": {"feature_set": cf.PREDICTED, "occupancy_model_id": model}})
    assert e.value.code == "CAPABILITY_MISSING"


def test_trained_model_beats_persistence_where_the_building_is_predictable(env, loft_occupancy):
    out = {s: cf.train({"building_id": "b-loft", "algorithm": "linear", "config": {
        "feature_set": s, "horizons": [15, 60], **({"occupancy_model_id": loft_occupancy["model_id"]} if s == cf.PREDICTED else {})}})
        for s in ("HISTORY", "HISTORY_HVAC", cf.PREDICTED)}
    m = {s: v["metrics"] for s, v in out.items()}
    assert m["HISTORY_HVAC"]["val_h60_model_temperature_mae"] < 0.8 * m["HISTORY"]["val_h60_model_temperature_mae"]
    assert m["HISTORY_HVAC"]["val_model_mean_pmv_mae"] < m["HISTORY_HVAC"]["val_persistence_mean_pmv_mae"]
    assert len({m[s]["val_h60_persistence_pmv_mae"] for s in m}) == 1 and len({m[s]["val_h60_n"] for s in m}) == 1   # same rows
    with db.connect() as conn:
        row = registry.get(conn, SERVICE, out["HISTORY_HVAC"]["model_id"])
    assert (row["status"], row["metrics"]["kind"], row["metrics"]["served"]) == ("READY", cf.KIND, "MODEL")
    assert not [k for k in row["metrics"] if k.startswith("test_")]
    part = registry.load(row)["models"][60]
    assert part["humidity"] is None and "humidity" not in part["errors"]["MODEL"]
    for method in ("MODEL", "PERSISTENCE"):
        low, high = part["errors"][method]["temperature"]
        assert low < 0 < high


def test_persistence_is_served_when_the_model_does_not_beat_it(env, monkeypatch):
    """Room temperatures of b-room are noise around the count; a model that adds 5 K is worse than none."""
    monkeypatch.setattr(cf.algorithms, "fit_change", lambda *a, **k: Off())
    m = cf.train({"building_id": "b-room", "algorithm": "linear", "config": {"horizons": [15]}})
    with db.connect() as conn:
        assert registry.get(conn, SERVICE, m["model_id"])["metrics"]["served"] == "PERSISTENCE"


def test_errors_use_the_issue_weather_for_the_forecast_and_the_target_weather_for_the_truth():
    f = frame()
    fr = rows_of({"z": f}, 60, "HISTORY")
    at = np.zeros(len(fr.X), dtype=bool)
    at[500] = True
    e = cf.errors(cf.predict({}, fr, at), fr, at).iloc[0]
    v = {c: f[c].to_numpy() for c in ("zone_air_temperature", "indoor_humidity", "outdoor_temperature")}

    def pmv(i, weather):
        return comfort.evaluate([{"ref": "", "air_temperature_degc": v["zone_air_temperature"][i], "relative_humidity_pct": v["indoor_humidity"][i],
                                  "outdoor_temperature_degc": v["outdoor_temperature"][weather]}])[0]["pmv"]
    assert e["pmv"] == pytest.approx(abs(pmv(500, 500) - pmv(504, 504)), abs=0.0011)
    assert e["temperature"] == pytest.approx(abs(v["zone_air_temperature"][500] - v["zone_air_temperature"][504]))


def test_scoring_again_is_validation_by_default_and_test_once(env):
    model = cf.train({"building_id": "b-loft", "algorithm": "linear", "config": {"horizons": [60]}})
    again = cf.evaluate(model["model_id"])
    assert again["validation_h60_model_pmv_mae"] == pytest.approx(model["metrics"]["val_h60_model_pmv_mae"])
    worker.handle_evaluate(JobContext({"id": str(uuid.uuid4()), "job_type": "occupancy.evaluate", "payload": {
        "model_ids": [model["model_id"]], "split": "test"}}, "w"))
    with db.connect() as conn:
        assert "test_h60_model_pmv_mae" in registry.get(conn, SERVICE, model["model_id"])["metrics"]
    with pytest.raises(ApiError, match="already"):
        cf.evaluate(model["model_id"], "test")

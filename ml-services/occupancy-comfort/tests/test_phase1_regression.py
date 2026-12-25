"""Phase 1 must not change any prediction or comfort result.

golden/phase1_baseline.json was recorded with the code at commit 5df95d6, before any Phase 1
change, by running `snapshot` below on the seeded test data. The test repeats it and compares every
value recorded then; fields added later are ignored. Never re-record the file to make this pass.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest

from occupancy import comfort, predict, training

GOLDEN = Path(__file__).parent / "golden" / "phase1_baseline.json"
ISSUE = "2022-02-14T03:00:00Z"   # Monday 11:00 local, rooms in use
PREDICTION_FIELDS = ("horizon_min", "target_time", "presence_prob", "count", "count_lower", "count_upper")
COMFORT_FIELDS = ("ref", "pmv", "ppd", "comfort_class", "comfort_score", "within_limits", "assumptions")
SCORE_FIELDS = ("comfort_score", "violation_zone_h", "mean_pmv", "assessed_h", "unknown_occupancy_h")
COMFORT_ITEMS = [
    {"ref": "defaults", "air_temperature_degc": 24.0, "outdoor_temperature_degc": 29.5, "occupancy_count": 12},
    {"ref": "winter", "air_temperature_degc": 21.0, "outdoor_temperature_degc": 2.0, "relative_humidity_pct": 35},
    {"ref": "neutral", "air_temperature_degc": 25.5, "outdoor_temperature_degc": 20.0, "occupancy_count": 0},
    {"ref": "full", "air_temperature_degc": 22.0, "mean_radiant_temperature_degc": 22.0, "relative_humidity_pct": 60,
     "air_velocity_mps": 0.1, "metabolic_rate_met": 1.2, "clothing_clo": 0.5, "outdoor_temperature_degc": 15.0},
    {"ref": "hot", "air_temperature_degc": 33.0, "outdoor_temperature_degc": 34.0, "occupancy_count": None},
]


@contextmanager
def gap(admin, zone: str, point_type: str, start: str, end: str):
    """The zone's series has no usable values in [start, end): flagged out of range (quality 4)."""
    where = """point_id IN (SELECT id FROM core.point WHERE zone_id = %s AND point_type = %s) AND ts >= %s AND ts < %s"""
    changed = admin.execute(f"UPDATE ts.observation SET quality = 4 WHERE {where} AND quality = 0",
                            (zone, point_type, start, end)).rowcount
    assert changed > 0, "the gap removed nothing"
    try:
        yield
    finally:
        admin.execute(f"UPDATE ts.observation SET quality = 0 WHERE {where}", (zone, point_type, start, end))


@contextmanager
def active(admin, model_id: str):
    """The model serves b-room; the previously active model is restored afterwards."""
    before = [r[0] for r in admin.execute("SELECT id FROM ml.model WHERE status = 'ACTIVE' AND building_id = 'b-room'")]
    admin.execute("UPDATE ml.model SET status = 'READY' WHERE status = 'ACTIVE' AND building_id = 'b-room'")
    admin.execute("UPDATE ml.model SET status = 'ACTIVE' WHERE id = %s", (model_id,))
    try:
        yield
    finally:
        admin.execute("UPDATE ml.model SET status = 'READY' WHERE id = %s", (model_id,))
        for m in before:
            admin.execute("UPDATE ml.model SET status = 'ACTIVE' WHERE id = %s", (m,))


def ask(issue: str = ISSUE, zones=("z-a", "z-b"), horizons=(15, 30, 60, 1440)) -> dict:
    return predict.predict_occupancy({"building_id": "b-room", "zone_ids": list(zones), "issue_time": pd.Timestamp(issue),
                                      "horizons_min": list(horizons)})


def forecasts(response: dict) -> dict:
    return {z["zone_id"]: {"current": {k: z["current"][k] for k in ("count", "presence", "source")},
                           "forecast": [{k: p[k] for k in PREDICTION_FIELDS} for p in z["forecast"]]}
            for z in response["predictions"]}


def snapshot(admin, model_id: str) -> dict:
    out: dict = {}
    with active(admin, model_id):
        out["complete"] = forecasts(ask())
        with gap(admin, "z-a", "co2", "2022-02-01T00:00:00Z", "2022-02-20T00:00:00Z"):
            out["no_co2_in_one_zone"] = forecasts(ask())
        # day-ahead target 2022-02-15 03:00: its value last week is at 2022-02-08 03:00
        with gap(admin, "z-b", "occupancy_count", "2022-02-08T03:00:00Z", "2022-02-08T03:15:00Z"), \
                gap(admin, "z-b", "occupancy_presence", "2022-02-08T03:00:00Z", "2022-02-08T03:15:00Z"):
            out["no_last_week_day_ahead"] = forecasts(ask())
    for standard in comfort.STANDARDS:
        out[f"comfort_{standard}"] = [{k: r[k] for k in COMFORT_FIELDS} for r in comfort.evaluate(COMFORT_ITEMS, standard)]
    for zone in ("z-a", "z-c"):
        score = predict.zone_score(zone, pd.Timestamp("2022-02-14T00:00:00Z"), pd.Timestamp("2022-02-16T00:00:00Z"))
        out[f"score_{zone}"] = {k: score[k] for k in SCORE_FIELDS}
    return out


@pytest.fixture(scope="session")
def linear_with_sensors(session_env):
    """Linear on purpose: a convex fit gives the same coefficients on every platform (CI is Linux)."""
    return training.train({"building_id": "b-room", "algorithm": "linear", "config": {"feature_set": "WITH_SENSORS"}})


def same(now, then, path=""):
    if isinstance(then, dict):
        assert set(now) == set(then), path
        for k in then:
            same(now[k], then[k], f"{path}/{k}")
    elif isinstance(then, list):
        assert len(now) == len(then), path
        for i, (a, b) in enumerate(zip(now, then)):
            same(a, b, f"{path}/{i}")
    elif isinstance(then, float):
        # served values are rounded to 2-4 decimals; the margin only covers a last-digit platform difference
        assert now == pytest.approx(then, abs=0.011 if "count" in path or path.endswith("ppd") else 0.0011), path
    else:
        assert now == then, path


def test_predictions_and_comfort_are_what_they_were_before_phase_1(linear_with_sensors, env):
    same(snapshot(env, linear_with_sensors["model_id"]), json.loads(GOLDEN.read_text()))

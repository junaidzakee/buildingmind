"""POST /v1/comfort/forecast on ROBOD-like data (b-room: count and humidity) and SolAce-like data
(b-loft: presence only, no humidity)."""

from __future__ import annotations

from contextlib import contextmanager

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bm_common import db
from occupancy import comfort, comfort_forecast as cf, predict
from tests.test_occupancy_comfort import assert_contract
from tests.test_phase1_regression import gap

ROOM = {"building_id": "b-room", "zone_ids": ["z-b", "z-a"], "issue_time": "2022-02-14T03:07:00Z", "horizons_min": [60, 15, 30, 1440]}
LOFT = {"building_id": "b-loft", "zone_ids": ["z-loft"], "issue_time": "2021-05-17T10:00:00Z", "horizons_min": [15, 30, 60, 1440]}
RESPONSE = "occupancy-comfort.v1.yaml#/components/schemas/ComfortForecastResponse"
URL = "/v1/comfort/forecast"


@pytest.fixture()
def client(env):
    from occupancy.main import app
    return TestClient(app)


@pytest.fixture(scope="session")
def forecasters(session_env, trained, loft_occupancy):
    def train(building, algorithm, feature_set, **config):
        return cf.train({"building_id": building, "algorithm": algorithm, "config": {"feature_set": feature_set, **config}})["model_id"]
    return {"room": train("b-room", "xgboost", "HISTORY_HVAC_OCCUPANCY"), "loft": train("b-loft", "linear", "HISTORY_HVAC"),
            "loft_predicted": train("b-loft", "linear", cf.PREDICTED, occupancy_model_id=loft_occupancy["model_id"]),
            "room_occupancy": trained[("linear", "CALENDAR_LAGS")]["model_id"], "loft_occupancy": loft_occupancy["model_id"]}


@contextmanager
def serving(env, building: str, *model_ids: str, served: str | None = None):
    """Exactly these models are ACTIVE for the building; what was active before is restored."""
    before = [r[0] for r in env.execute("SELECT id FROM ml.model WHERE status = 'ACTIVE' AND building_id = %s", (building,))]
    env.execute("UPDATE ml.model SET status = 'READY' WHERE status = 'ACTIVE' AND building_id = %s", (building,))
    env.execute("UPDATE ml.model SET status = 'ACTIVE' WHERE id = ANY(%s::uuid[])", (list(model_ids),))
    try:
        yield
    finally:
        env.execute("UPDATE ml.model SET status = 'READY' WHERE id = ANY(%s::uuid[])", (list(model_ids),))
        env.execute("UPDATE ml.model SET status = 'ACTIVE' WHERE id = ANY(%s::uuid[])", (before,))


def ask(client, body, **changes) -> dict:
    r = client.post(URL, json={**body, **changes})
    assert r.status_code == 200, r.text
    assert_contract(r.json(), RESPONSE)
    return r.json()


def test_a_building_with_counts_and_humidity(client, env, forecasters):
    with serving(env, "b-room", forecasters["room"], forecasters["room_occupancy"]):
        body = ask(client, ROOM)
        occupancy = client.post("/v1/occupancy/predict", json=ROOM).json()
    assert body["data_through"] == occupancy["data_through"] == "2022-02-14T03:15:00Z"
    assert [z["zone_id"] for z in body["forecasts"]] == ["z-b", "z-a"]
    for z, o in zip(body["forecasts"], occupancy["predictions"]):
        assert z["current"]["occupancy"] == o["current"]
        assert [{k: p[k] for k in q} for p, q in zip(z["forecast"], o["forecast"])] == o["forecast"]   # identical occupancy values
        assert [p["horizon_min"] for p in z["forecast"]] == ROOM["horizons_min"]
        for p in z["forecast"]:
            assert p["air_temperature_lower_degc"] <= p["air_temperature_upper_degc"] and p["relative_humidity_pct"] is not None
            again = comfort.evaluate([{"ref": "", "air_temperature_degc": p["air_temperature_degc"], "relative_humidity_pct": p["relative_humidity_pct"],
                                       "outdoor_temperature_degc": z["current"]["outdoor_temperature_degc"]}])[0]
            assert p["pmv"] == pytest.approx(again["pmv"], abs=0.005) and p["comfort_class"] == again["comfort_class"]   # inputs shown rounded
            assert p["expected_dissatisfied"] == pytest.approx(p["count"] * p["ppd"] / 100, abs=0.01) or p["expected_dissatisfied_reason"]
            r = p["allowed_range"]
            assert p["limits"]["t_min_degc"] <= r["t_min_degc"] <= r["t_max_degc"] <= p["limits"]["t_max_degc"]
            assert {"mean_radiant_temperature", "air_velocity", "metabolic_rate", "clothing", "outdoor_temperature"} <= {a["field"] for a in p["assumptions"]}
    assert body["comfort_provenance"]["model_id"] == forecasters["room"]
    assert body["occupancy_provenance"]["model_id"] == forecasters["room_occupancy"]


@pytest.mark.parametrize("model", ["loft", "loft_predicted"])
def test_a_building_with_presence_only_and_no_humidity(client, env, forecasters, model):
    with serving(env, "b-loft", forecasters[model], forecasters["loft_occupancy"]):
        body = ask(client, LOFT)
    now = body["forecasts"][0]["current"]["air_temperature_degc"]
    points = body["forecasts"][0]["forecast"]
    assert {p["forecast_method"] for p in points} == {"MODEL"} and any(abs(p["air_temperature_degc"] - now) > 0.05 for p in points)
    for p in points:
        assert p["count"] is p["relative_humidity_pct"] is p["relative_humidity_lower_pct"] is p["expected_dissatisfied"] is None
        assert "no count" in p["expected_dissatisfied_reason"]
        assert next(a for a in p["assumptions"] if a["field"] == "relative_humidity")["value"] == 50.0


def test_without_an_active_comfort_model_conditions_stay_the_same_and_are_labelled(client, env, forecasters):
    with serving(env, "b-room", forecasters["room_occupancy"]):
        body = ask(client, ROOM)
    assert body["comfort_provenance"].get("model_id") is None
    for z in body["forecasts"]:
        for p in z["forecast"]:
            assert p["forecast_method"] == "PERSISTENCE" and p["air_temperature_degc"] == z["current"]["air_temperature_degc"]
            assert p["relative_humidity_pct"] == z["current"]["relative_humidity_pct"] and p["air_temperature_lower_degc"] is None


def test_a_model_that_did_not_beat_persistence_serves_persistence_with_its_error_range(client, env, forecasters, monkeypatch):
    real = predict.registry.load
    monkeypatch.setattr(predict.registry, "load", lambda row: {**real(row), "served": "PERSISTENCE"} if row["metrics"]["kind"] == cf.KIND else real(row))
    with serving(env, "b-room", forecasters["room"], forecasters["room_occupancy"]):
        body = ask(client, ROOM)
    for z in body["forecasts"]:
        for p in z["forecast"]:
            assert p["forecast_method"] == "PERSISTENCE" and p["air_temperature_degc"] == z["current"]["air_temperature_degc"]
            assert p["air_temperature_lower_degc"] < p["air_temperature_degc"] < p["air_temperature_upper_degc"]


def test_all_zones_or_none(client, env, forecasters):
    stored = "SELECT count(*) FROM occ.prediction"
    with serving(env, "b-room", forecasters["room"]):
        r = client.post(URL, json=ROOM)
        assert (r.status_code, r.json()["code"]) == (409, "MODEL_NOT_READY")
    with serving(env, "b-room", forecasters["room"], forecasters["room_occupancy"]):
        before = env.execute(stored).fetchone()
        with gap(env, "z-a", "zone_air_temperature", "2022-02-14T03:00:00Z", "2022-02-14T03:15:00Z"):
            r = client.post(URL, json=ROOM)
        assert (r.status_code, r.json()["code"]) == (422, "CAPABILITY_MISSING") and "z-a" in r.json()["detail"]
        assert env.execute(stored).fetchone() == before     # a refused request leaves nothing behind
        assert client.post(URL, json={**ROOM, "zone_ids": ["z-a", "nope"]}).status_code == 404
        ask(client, ROOM)
        assert env.execute(stored).fetchone()[0] == before[0] + 8


def test_the_data_are_read_once_for_all_horizons(client, env, forecasters, monkeypatch):
    calls, real = [], predict.load_zones
    monkeypatch.setattr(predict, "load_zones", lambda *a, **k: calls.append(a) or real(*a, **k))
    with serving(env, "b-room", forecasters["room"], forecasters["room_occupancy"]):
        ask(client, ROOM)
    assert len(calls) == 1


def test_the_forecast_uses_nothing_after_the_issue_step(client, env, forecasters):
    with serving(env, "b-loft", forecasters["loft_predicted"], forecasters["loft_occupancy"]):
        before = ask(client, LOFT)["forecasts"]
        later = """point_id IN (SELECT id FROM core.point WHERE building_id = 'b-loft') AND ts > '2021-05-17T10:00:00Z'"""
        env.execute(f"UPDATE ts.observation SET value = value + 7 WHERE {later}")
        try:
            assert ask(client, LOFT)["forecasts"] == before
        finally:
            env.execute(f"UPDATE ts.observation SET value = value - 7 WHERE {later}")


def test_missing_model_inputs_are_named(client, env, forecasters):
    with serving(env, "b-room", forecasters["room"], forecasters["room_occupancy"]), \
            gap(env, "z-a", "zone_setpoint", "2022-02-14T00:00:00Z", "2022-02-14T03:15:00Z"):
        body = ask(client, ROOM)
    b, a = ({x["field"]: x["reason"] for x in z["assumptions"]} for z in body["forecasts"])
    assert "comfort_forecast.zone_setpoint" in a and "comfort_forecast.zone_setpoint" not in b
    assert "affects horizons 15, 30, 60, 1440 min" in a["comfort_forecast.zone_setpoint"]


def test_given_inputs_and_standard_are_used(client, env, forecasters):
    with serving(env, "b-room", forecasters["room"], forecasters["room_occupancy"]):
        still, moving = ask(client, ROOM, clothing_clo=0.5), ask(client, ROOM, clothing_clo=0.5, air_velocity_mps=0.3, standard="ASHRAE55_PMV")
        adaptive = ask(client, ROOM, standard="ADAPTIVE_EN16798")
    p, q = (x["forecasts"][0]["forecast"][0] for x in (still, moving))
    assert q["pmv"] < p["pmv"] and q["allowed_range"]["t_min_degc"] >= p["allowed_range"]["t_min_degc"]
    assert "clothing" not in {a["field"] for a in p["assumptions"]} and "air_velocity" not in {a["field"] for a in q["assumptions"]}
    assert adaptive["forecasts"][0]["forecast"][0]["allowed_range"]["reason"]


@pytest.mark.parametrize("change,field", [({"standard": "x"}, "standard"), ({"air_velocity_mps": -1}, "air_velocity_mps"),
                                          ({"clothing_clo": "warm"}, "clothing_clo"), ({"horizons_min": [45]}, "horizons_min"), ({"zone_ids": []}, "zone_ids")])
def test_bad_requests_name_the_field(client, change, field):
    r = client.post(URL, json={**ROOM, **change})
    assert r.status_code == 400 and field in {e["field"] for e in r.json()["errors"]}


def test_it_needs_the_comfort_permission(env, monkeypatch):
    monkeypatch.setenv("BM_AUTH_ENABLED", "true")
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    from occupancy.main import app
    assert TestClient(app).post(URL, json=ROOM).status_code == 401


def test_reading_signals_does_not_change_an_occupancy_forecast(env, forecasters):
    from occupancy.data import find_signals
    request = {**ROOM, "issue_time": pd.Timestamp(ROOM["issue_time"])}
    with db.connect() as conn:
        signals = find_signals(conn, "b-room", ["z-a", "z-b"])
    with serving(env, "b-room", forecasters["room_occupancy"]):
        a, b = (predict._occupancy(request, s)[0]["predictions"] for s in (None, signals))
    assert a == b

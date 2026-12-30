"""The building state (twin.state): what is reported, what is null, and what is never passed off as measured.
The buildings are made up here; every value a test expects is one it stored."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from tests.test_digital_twin import _schema

AT = datetime(2022, 6, 1, 12, 0, tzinfo=timezone.utc)


@pytest.fixture()
def client(env):
    from twin.main import app
    return TestClient(app)


@pytest.fixture()
def house(env):
    """put(zone, type, value, minutes before AT, quality) in a building of its own, removed afterwards."""
    env.execute("INSERT INTO core.building (id, name, timezone) VALUES ('b-state', 'State', 'UTC')")
    points: list[int] = []

    def put(zone, ptype, value, age=0, quality=0):
        if zone is not None:
            env.execute("INSERT INTO core.zone (id, building_id, code) VALUES (%s, 'b-state', %s) ON CONFLICT DO NOTHING", (zone, zone))
        pid = env.execute("""INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                             VALUES ('b-state', %s, 'twinsyn', %s, 'x', 'sensor', %s) RETURNING id""",
                          (zone, ptype, f"state-{len(points)}")).fetchone()[0]
        points.append(pid)
        if value is not None:
            env.execute("INSERT INTO ts.observation (point_id, ts, value, quality) VALUES (%s, %s, %s, %s)",
                        (pid, AT - timedelta(minutes=age), value, quality))
    yield put
    env.execute("DELETE FROM ts.observation WHERE point_id = ANY(%s)", (points,))
    env.execute("DELETE FROM core.point WHERE building_id = 'b-state'")
    env.execute("DELETE FROM core.zone WHERE building_id = 'b-state'")
    env.execute("DELETE FROM core.building WHERE id = 'b-state'")


def _get(client, at=AT):
    r = client.get("/v1/twin/state", params={"building_id": "b-state", **({} if at is None else {"at": at.isoformat()})})
    if r.status_code == 200:
        errors = list(_schema("BuildingState", "digital-twin.v1.yaml").iter_errors(r.json()))
        assert not errors, errors
    return r


def test_every_part_of_the_building_is_reported(client, house):
    for ptype, value in (("outdoor_temperature", 28.0), ("outdoor_humidity", 50.0), ("solar_irradiance", 600.0),
                         ("electric_power_total", 4.5), ("hvac_power", -2.0)):
        house(None, ptype, value)
    for ptype, value in (("zone_air_temperature", 25.0), ("zone_setpoint", 23.0), ("valve_position", 0.5),
                         ("indoor_humidity", 45.0), ("co2", 700.0), ("lighting_power", 0.2), ("occupancy_count", 3.0),
                         ("window_state", 1.0)):
        house("z-a", ptype, value)
    s = _get(client).json()
    assert s["weather"]["outdoor_temperature_degc"] == 28.0 and s["weather"]["solar_irradiance_wm2"] == 600.0
    assert s["building"]["electric_power_kw"] == 4.5 and s["building"]["hvac_power_kw"] == -2.0
    (z,) = s["zones"]
    assert (z["air_temperature_degc"], z["setpoint_degc"], z["valve_position"], z["relative_humidity_pct"], z["co2_ppm"]) == (
        25.0, 23.0, 0.5, 45.0, 700.0)
    assert z["hvac_mode"] == "COOLING"                    # valve open while the building meter shows heat removed
    assert z["equipment"] == {"lighting_power_kw": 0.2, "window_open": True}
    assert z["occupancy"] == {"count": 3.0, "presence": True, "source": "MEASURED_COUNT"}
    assert s["freshness_s"] == 0 and s["twin_model"] is None


def test_old_future_and_bad_readings_are_not_used(client, house):
    house("z-a", "zone_air_temperature", 21.0)
    house("z-a", "zone_setpoint", 20.0, age=121)                       # older than two hours
    house("z-a", "co2", 900.0, age=-15)                                # after the time asked for
    house("z-a", "indoor_humidity", 40.0, quality=3)
    house("z-b", "zone_air_temperature", 48.0)                         # physically impossible
    a, b = _get(client).json()["zones"]
    assert a["air_temperature_degc"] == 21.0
    assert a["setpoint_degc"] is a["co2_ppm"] is a["relative_humidity_pct"] is b["air_temperature_degc"] is None


def test_guessed_occupancy_is_never_reported_as_measured(client, house):
    house("z-a", "zone_air_temperature", 21.0)
    house("z-a", "occupancy_count", 2.0, quality=1)                    # gap-filled
    house(None, "occupancy_synthetic", 5.0, quality=2)
    s = _get(client).json()
    assert "occupancy" not in s["zones"][0] and "occupancy_synthetic" not in s["building"]     # it has a real sensor
    house("z-b", "occupancy_presence", 0.0)
    assert _get(client).json()["zones"][1]["occupancy"] == {"count": None, "presence": False, "source": "MEASURED_PRESENCE"}


def test_the_synthetic_schedule_has_its_own_name(client, house):
    house("z-a", "zone_air_temperature", 21.0)
    house(None, "occupancy_synthetic", 5.0, quality=2)
    s = _get(client).json()
    assert s["building"]["occupancy_synthetic"] == 5.0 and "occupancy" not in s["zones"][0]


@pytest.mark.parametrize("valve, meter, mode", [(0.0, -2.0, "OFF"), (0.5, 2.0, "HEATING"), (0.5, 0.05, None), (0.5, None, None)])
def test_hvac_mode_says_only_what_the_sensors_say(client, house, valve, meter, mode):
    house("z-a", "zone_air_temperature", 21.0)
    house("z-a", "valve_position", valve)
    house(None, "hvac_power", meter)
    assert _get(client).json()["zones"][0]["hvac_mode"] == mode


def test_a_valve_or_meter_with_a_missing_part_is_null(client, house):
    house("z-a", "zone_air_temperature", 21.0)
    house("z-a", "zone_air_temperature", 23.0)
    house("z-a", "valve_position", 1.0)
    house("z-a", "valve_position", None)
    z = _get(client).json()["zones"][0]
    assert z["air_temperature_degc"] == 22.0 and z["valve_position"] is None


def test_without_a_time_it_is_the_latest_state(client, house):
    house("z-a", "zone_air_temperature", 21.0, age=60)
    assert _get(client, at=None).json()["at"] == "2022-06-01T11:00:00Z"


def test_refusals(client, house):
    assert client.get("/v1/twin/state", params={"building_id": "b-none"}).status_code == 404
    assert client.get("/v1/twin/state").status_code == 400
    r = client.get("/v1/twin/state", params={"building_id": "b-state", "at": "2022-06-01T12:00:00"})
    assert r.status_code == 400 and r.json()["errors"][0]["field"] == "at"
    assert _get(client).status_code == 404 and _get(client, at=None).status_code == 404       # no measurements at all

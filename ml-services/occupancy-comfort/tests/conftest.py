"""Real PostgreSQL with all migrations; the service connects as the least-privilege
bm_occupancy login. Seeded once per session:

- b-room (Asia/Singapore): zones z-a and z-b with measured count and presence, CO2, Wi-Fi
  devices, air temperature and humidity; z-c with temperature only; outdoor temperature; a
  building-level synthetic schedule (quality 2) that must never be used. 50 days, weekdays
  occupied about 09-17 local time with day-to-day variation.
- b-room also has HVAC points for the comfort forecast: a setpoint, and two fan_power points per room.
- b-loft (Europe/Zurich, like SolAce): one zone, presence only, no humidity, one valve for heating and
  cooling, heating and cooling power of the building; 140 days, its own split.
- b-schedule: only a synthetic schedule (no measured occupancy).
- 'ashrae-db2' survey: 900 records from 45 buildings, sensation = PMV-like response + noise.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import psycopg
import pytest
from psycopg.types.json import Jsonb

REPO = Path(__file__).resolve().parents[3]
MIGRATIONS = sorted((REPO / "infrastructure" / "database" / "migrations").glob("V*.sql"),
                    key=lambda p: int(p.name[1:].split("__")[0]))
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from testcontainers.postgres import PostgresContainer

# local midnights in UTC (Singapore = UTC+8)
SPLIT = {"train": {"start": "2022-01-02T16:00:00Z", "end": "2022-02-01T16:00:00Z"},
         "validation": {"start": "2022-02-01T16:00:00Z", "end": "2022-02-11T16:00:00Z"},
         "test": {"start": "2022-02-11T16:00:00Z", "end": "2022-02-21T16:00:00Z"}}


LOFT_SPLIT = {"train": {"start": "2021-01-01T00:00:00Z", "end": "2021-05-01T00:00:00Z"},
              "validation": {"start": "2021-05-01T00:00:00Z", "end": "2021-05-16T00:00:00Z"},
              "test": {"start": "2021-05-16T00:00:00Z", "end": "2021-05-20T00:00:00Z"}}


def seed_hvac(admin, copy_rows) -> None:
    """Its own random numbers: the data seeded before it stay the same."""
    rng = np.random.default_rng(11)

    def point(building, zone, ptype, ds, source):
        return admin.execute("""INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                                VALUES (%s, %s, %s, %s, 'x', 'sensor', %s) RETURNING id""",
                             (building, zone, ds, ptype, source)).fetchone()[0]

    idx = np.arange(np.datetime64("2021-12-25T16:00"), np.datetime64("2022-02-23T16:00"), np.timedelta64(15, "m"))
    for zone in ("z-a", "z-b"):
        for ptype, source, values in (("zone_setpoint", "sp", 24 + rng.integers(0, 2, len(idx))),
                                      ("fan_power", "ceiling", rng.uniform(0, 0.1, len(idx))),
                                      ("fan_power", "plant", rng.uniform(5, 6, len(idx)))):
            pid = point("b-room", zone, ptype, "roomsyn", source)
            copy_rows((pid, t, float(v), 0) for t, v in zip(idx.astype(str), values))

    admin.execute("INSERT INTO core.dataset (id, name, status) VALUES ('loftsyn', 'loftsyn', 'READY')")
    admin.execute("INSERT INTO core.dataset_mapping (dataset_id, adapter, mapping, checksum, valid) "
                  "VALUES ('loftsyn', 'wide_csv', %s, repeat('0', 64), true)", (Jsonb({"split": LOFT_SPLIT}),))
    admin.execute("INSERT INTO core.building (id, name, timezone) VALUES ('b-loft', 'Loft', 'Europe/Zurich')")
    admin.execute("INSERT INTO core.zone (id, building_id, code) VALUES ('z-loft', 'b-loft', 'l')")
    idx = np.arange(np.datetime64("2021-01-01T00:00"), np.datetime64("2021-05-20T00:00"), np.timedelta64(15, "m"))
    n = len(idx)
    hour = (np.arange(n) % 96) / 4
    heating = (np.arange(n) // (96 * 10)) % 2 == 0   # ten days of heating, ten days of cooling
    valve = np.repeat(rng.uniform(0, 1, n // 8 + 1), 8)[:n]
    presence = ((hour >= 9) & (hour < 17) & (np.repeat(rng.random(n // 96 + 1), 96)[:n] > 0.2)).astype(float)
    outdoor = 8 + 5 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.3, n)
    temp = np.empty(n)
    temp[0] = 22
    for i in range(1, n):
        drive = 0.35 * valve[i - 1] * (1 if heating[i - 1] else -1) + 0.1 * presence[i - 1]
        temp[i] = temp[i - 1] + 0.08 * (22 - temp[i - 1]) + drive + rng.normal(0, 0.03)
    for zone, ptype, values in (("z-loft", "zone_air_temperature", temp), ("z-loft", "valve_position", valve),
                                ("z-loft", "zone_setpoint", np.full(n, 22.0)), ("z-loft", "occupancy_presence", presence),
                                (None, "outdoor_temperature", outdoor), (None, "heating_power", 2 * valve * heating),
                                (None, "cooling_power", 2 * valve * ~heating)):
        pid = point("b-loft", zone, ptype, "loftsyn", ptype)
        copy_rows((pid, t, float(v), 0) for t, v in zip(idx.astype(str), values))


def seed(admin) -> None:
    for ds, adapter in (("roomsyn", "per_entity_csv"), ("schedsyn", "wide_csv"), ("ashrae-db2", "survey_rows")):
        admin.execute("INSERT INTO core.dataset (id, name, status) VALUES (%s, %s, 'READY')", (ds, ds))
        admin.execute("INSERT INTO core.dataset_mapping (dataset_id, adapter, mapping, checksum, valid) "
                      "VALUES (%s, %s, %s, repeat('0', 64), true)", (ds, adapter, Jsonb({"split": SPLIT})))
    admin.execute("INSERT INTO core.building (id, name, timezone) VALUES ('b-room', 'Rooms', 'Asia/Singapore'), "
                  "('b-schedule', 'Schedule only', 'Europe/Zurich')")
    for z in ("a", "b", "c"):
        admin.execute("INSERT INTO core.zone (id, building_id, code) VALUES (%s, 'b-room', %s)", (f"z-{z}", z))
    admin.execute("INSERT INTO core.zone (id, building_id, code) VALUES ('z-s', 'b-schedule', 's')")

    def point(building, zone, ptype, ds="roomsyn"):
        return admin.execute("""INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                                VALUES (%s, %s, %s, %s, 'x', 'sensor', %s) RETURNING id""",
                             (building, zone, ds, ptype, f"{zone}-{ptype}")).fetchone()[0]

    rng = np.random.default_rng(7)
    idx = np.arange(np.datetime64("2021-12-25T16:00"), np.datetime64("2022-02-23T16:00"), np.timedelta64(15, "m"))
    local = idx + np.timedelta64(8, "h")
    hour = (local.astype("datetime64[m]").astype(int) // 60) % 24 + ((local.astype("datetime64[m]").astype(int) % 60) / 60)
    dow = (local.astype("datetime64[D]").astype(int) + 3) % 7   # 1970-01-01 was a Thursday -> Monday = 0
    day = local.astype("datetime64[D]").astype(int)
    rows = []
    for zone, size, start in (("z-a", 25, 9.0), ("z-b", 8, 8.5)):
        day_factor = {d: rng.uniform(0.3, 1.0) if rng.random() > 0.15 else 0.0 for d in np.unique(day)}
        lam = np.array([size * day_factor[d] if (w < 5 and start <= h < 17.5) else 0.0 for d, w, h in zip(day, dow, hour)])
        count = rng.poisson(lam).astype(float)
        co2 = 420 + 25 * np.convolve(count, np.ones(4) / 4, mode="full")[: len(count)] + rng.normal(0, 10, len(count))
        wifi = np.maximum(0, count + rng.normal(0, 1.5, len(count))).round()
        temp = 23.5 + 0.08 * count + rng.normal(0, 0.3, len(count))
        rh = 60 + rng.normal(0, 3, len(count))
        series = {"occupancy_count": count, "occupancy_presence": (count > 0).astype(float), "co2": co2,
                  "wifi_connected_devices": wifi, "zone_air_temperature": temp, "indoor_humidity": rh}
        for ptype, values in series.items():
            pid = point("b-room", zone, ptype)
            rows += [(pid, t, v, 0) for t, v in zip(idx.astype(str), values)]
    pid = point("b-room", "z-c", "zone_air_temperature")
    rows += [(pid, t, 30.0, 0) for t in idx.astype(str)]
    pid = point("b-room", None, "outdoor_temperature")
    rows += [(pid, t, 30.0, 0) for t in idx.astype(str)]
    pid = point("b-room", None, "occupancy_synthetic")
    rows += [(pid, t, 99.0, 2) for t in idx.astype(str)]
    pid = point("b-schedule", None, "occupancy_synthetic", "schedsyn")
    rows += [(pid, t, 3.0, 2) for t in idx.astype(str)]
    def copy_rows(values) -> None:
        with admin.cursor() as cur, cur.copy("COPY ts.observation (point_id, ts, value, quality) FROM STDIN") as copy:
            for r in values:
                copy.write_row((r[0], r[1] + "+00", r[2], r[3]))

    copy_rows(rows)
    seed_hvac(admin, copy_rows)

    survey = []
    for i in range(900):
        ta = rng.uniform(18, 30)
        clo, met, rh, v = rng.uniform(0.4, 1.1), rng.uniform(1.0, 1.4), rng.uniform(30, 70), rng.uniform(0.05, 0.3)
        tsv = float(np.clip(np.round(0.35 * (ta - 24.5) + 0.8 * (clo - 0.7) + rng.normal(0, 0.6)), -3, 3))
        survey.append(Jsonb({"record_id": i, "source_building_id": i % 45, "air_temperature_degc": ta,
                             "radiant_temperature_degc": ta + 0.5, "relative_humidity_pct": rh, "air_velocity_mps": v,
                             "met": met, "clo": clo, "thermal_sensation": tsv, "outdoor_temperature_degc": 15.0,
                             "pmv": None}))
    with admin.cursor() as cur:
        cur.executemany("INSERT INTO occ.comfort_survey (dataset_id, record) VALUES ('ashrae-db2', %s)", [(s,) for s in survey])


@pytest.fixture(scope="session")
def pg():
    with PostgresContainer("postgres:16.16-alpine", username="postgres", password="postgres", dbname="buildingmind") as c:
        admin = psycopg.connect(host=c.get_container_host_ip(), port=c.get_exposed_port(5432), user="postgres",
                                password="postgres", dbname="buildingmind", autocommit=True)
        admin.execute("CREATE ROLE bm_occupancy LOGIN PASSWORD 'occupancy-test'")
        for m in MIGRATIONS:
            admin.execute(m.read_text())
        seed(admin)
        yield {"host": c.get_container_host_ip(), "port": int(c.get_exposed_port(5432)), "admin": admin}
        admin.close()


def _settings(pg, artefacts) -> dict[str, str]:
    return {"BM_DB_HOST": pg["host"], "BM_DB_PORT": str(pg["port"]), "BM_DB_USER": "bm_occupancy",
            "BM_DB_PASSWORD": "occupancy-test", "BM_AUTH_ENABLED": "false", "BM_ARTEFACT_ROOT": str(artefacts)}


@pytest.fixture(scope="session")
def session_env(pg, tmp_path_factory):
    os.environ.update(_settings(pg, tmp_path_factory.getbasetemp() / "artefacts"))
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    return pg["admin"]


# Trained models live here, not in a test file: a fixture imported by a second file is set up again, and
# two trainings of one model within a second get the same version and fail.
@pytest.fixture(scope="session")
def trained(session_env):
    from occupancy import training
    out = {}
    for algorithm, fset in (("linear", "CALENDAR_LAGS"), ("xgboost", "WITH_SENSORS")):
        out[(algorithm, fset)] = training.train({"building_id": "b-room", "algorithm": algorithm,
                                                 "config": {"feature_set": fset}})
    return out


@pytest.fixture(scope="session")
def linear_with_sensors(session_env):
    """Linear on purpose: a convex fit gives the same coefficients on every platform (CI is Linux)."""
    from occupancy import training
    return training.train({"building_id": "b-room", "algorithm": "linear", "config": {"feature_set": "WITH_SENSORS"}})


@pytest.fixture(scope="session")
def loft_occupancy(session_env):
    """The occupancy model whose forecasts serve as an input for b-loft."""
    from occupancy import training
    return training.train({"building_id": "b-loft", "algorithm": "linear"})


@pytest.fixture()
def env(session_env, pg, tmp_path_factory, monkeypatch):
    for k, v in _settings(pg, tmp_path_factory.getbasetemp() / "artefacts").items():
        monkeypatch.setenv(k, v)
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    yield pg["admin"]
    get_settings.cache_clear()

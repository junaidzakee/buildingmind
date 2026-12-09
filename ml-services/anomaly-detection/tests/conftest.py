"""Real PostgreSQL with all migrations; the service connects as the least-privilege bm_anomaly
login. Seeded once per session (all values synthetic, made for these tests):

- b-unit (Europe/Zurich, like a NEST unit): building electric load with a daily cycle, heating
  power driven by outdoor temperature, a cooling meter, a synthetic occupancy schedule (quality 2,
  context only) and one zone with temperature, setpoint and valve. Injected in the test split:
  +6 kW for 6 h at night on 2022-03-20 (unexpected consumption) and heating with cooling for 3 h
  on 2022-03-23 (simultaneous heating and cooling).
- b-rooms (Asia/Singapore, like ROBOD): rooms r1 and r2 with lighting and plug meters and
  measured occupancy counts. Injected in the test split: r1 lights at full power for 4 h on the
  empty night of 2022-03-21 (empty-room load).
- b-nometer: temperatures only (no energy meter).
- lbnl-fdd-fcu: three simulated runs written as parquet (fault-free, cooling valve leak 20 % and
  80 %), ten weeks of 2018.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import pytest
from psycopg.types.json import Jsonb

REPO = Path(__file__).resolve().parents[3]
MIGRATIONS = sorted((REPO / "infrastructure" / "database" / "migrations").glob("V*.sql"),
                    key=lambda p: int(p.name[1:].split("__")[0]))
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from testcontainers.postgres import PostgresContainer

SPLIT = {"train": {"start": "2022-01-01T00:00:00Z", "end": "2022-03-01T00:00:00Z"},
         "validation": {"start": "2022-03-01T00:00:00Z", "end": "2022-03-15T00:00:00Z"},
         "test": {"start": "2022-03-15T00:00:00Z", "end": "2022-03-29T00:00:00Z"}}
STEP_SPIKE = (pd.Timestamp("2022-03-20T00:00:00Z"), pd.Timestamp("2022-03-20T06:00:00Z"))
HEAT_COOL = (pd.Timestamp("2022-03-23T10:00:00Z"), pd.Timestamp("2022-03-23T13:00:00Z"))
EMPTY_LIGHTS = (pd.Timestamp("2022-03-21T16:00:00Z"), pd.Timestamp("2022-03-21T20:00:00Z"))   # 00-04 local
INDEX = pd.date_range("2021-12-29T00:00:00Z", "2022-03-31T00:00:00Z", freq="15min", inclusive="left")
LBNL_RUNS = (("fcu_fault_free", "fault_free", None, True), ("fcu_vlvleak_cooling_20", "vlvleak_cooling", "20", False),
             ("fcu_vlvleak_cooling_80", "vlvleak_cooling", "80", False))


def _inside(idx: pd.DatetimeIndex, span) -> np.ndarray:
    return ((idx >= span[0]) & (idx < span[1]))


def seed(admin) -> None:
    for ds, adapter in (("nestsyn", "wide_csv"), ("robodsyn", "per_entity_csv")):
        admin.execute("INSERT INTO core.dataset (id, name, status) VALUES (%s, %s, 'READY')", (ds, ds))
        admin.execute("INSERT INTO core.dataset_mapping (dataset_id, adapter, mapping, checksum, valid) "
                      "VALUES (%s, %s, %s, repeat('0', 64), true)", (ds, adapter, Jsonb({"split": SPLIT})))
    admin.execute("INSERT INTO core.dataset (id, name, status) VALUES ('lbnl-fdd-fcu', 'LBNL FCU', 'READY')")
    admin.execute("INSERT INTO core.building (id, name, timezone) VALUES ('b-unit', 'Unit', 'Europe/Zurich'), "
                  "('b-rooms', 'Rooms', 'Asia/Singapore'), ('b-nometer', 'No meter', 'UTC')")
    for zone, building in (("z-u1", "b-unit"), ("r1", "b-rooms"), ("r2", "b-rooms"), ("z-n", "b-nometer")):
        admin.execute("INSERT INTO core.zone (id, building_id, code) VALUES (%s, %s, %s)", (zone, building, zone))

    def point(building, zone, ptype, ds):
        return admin.execute("""INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                                VALUES (%s, %s, %s, %s, 'x', 'sensor', %s) RETURNING id""",
                             (building, zone, ds, ptype, f"{zone}-{ptype}")).fetchone()[0]

    rng = np.random.default_rng(11)
    n = len(INDEX)
    rows: list[tuple] = []

    def add(building, zone, ptype, values, ds, quality=0):
        pid = point(building, zone, ptype, ds)
        rows.extend((pid, t, float(v), quality) for t, v in zip(INDEX, values) if np.isfinite(v))

    # b-unit
    local = INDEX.tz_convert("Europe/Zurich")
    hour = (local.hour + local.minute / 60).to_numpy()
    day = (INDEX - INDEX[0]).days.to_numpy()
    outdoor = 4 + 6 * np.sin(2 * np.pi * (day / 90)) + 4 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.5, n)
    working = (local.day_of_week < 5) & (hour >= 7) & (hour < 19)
    electric = 2.0 + 2.5 * working + 0.4 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 0.25, n)
    heating = np.clip(0.6 * (16 - outdoor), 0, None) + rng.normal(0, 0.2, n).clip(0, None)
    cooling = np.zeros(n)
    electric[_inside(INDEX, STEP_SPIKE)] += 6.0
    cooling[_inside(INDEX, HEAT_COOL)] = 3.0
    add("b-unit", None, "electric_power_total", electric, "nestsyn")
    add("b-unit", None, "heating_power", heating, "nestsyn")
    add("b-unit", None, "cooling_power", cooling, "nestsyn")
    add("b-unit", None, "outdoor_temperature", outdoor, "nestsyn")
    add("b-unit", None, "occupancy_synthetic", 3.0 * working, "nestsyn", quality=2)
    add("b-unit", "z-u1", "zone_air_temperature", 21.5 + rng.normal(0, 0.3, n), "nestsyn")
    add("b-unit", "z-u1", "zone_setpoint", np.full(n, 21.5), "nestsyn")
    add("b-unit", "z-u1", "valve_position", np.clip(heating / 10, 0, 1), "nestsyn")

    # b-rooms
    local = INDEX.tz_convert("Asia/Singapore")
    hour = (local.hour + local.minute / 60).to_numpy()
    add("b-rooms", None, "outdoor_temperature", 28 + 3 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.3, n),
        "robodsyn")
    for zone, size in (("r1", 12), ("r2", 6)):
        busy = (local.day_of_week < 5) & (hour >= 9) & (hour < 18)
        count = rng.poisson(size * busy * rng.uniform(0.4, 1.0, n)).astype(float)
        lights = np.where(count > 0, 0.8, 0.05) + rng.normal(0, 0.02, n)
        plug = 0.1 + 0.05 * count + rng.normal(0, 0.02, n)
        if zone == "r1":
            lights[_inside(INDEX, EMPTY_LIGHTS)] = 0.8
            count[_inside(INDEX, EMPTY_LIGHTS)] = 0.0
        add("b-rooms", zone, "lighting_power", lights, "robodsyn")
        add("b-rooms", zone, "plug_power", plug, "robodsyn")
        add("b-rooms", zone, "occupancy_count", count, "robodsyn")
        add("b-rooms", zone, "zone_air_temperature", 24 + rng.normal(0, 0.3, n), "robodsyn")

    add("b-nometer", "z-n", "zone_air_temperature", np.full(n, 22.0), "robodsyn")
    with admin.cursor() as cur:
        with cur.copy("COPY ts.observation (point_id, ts, value, quality) FROM STDIN") as copy:
            for r in rows:
                copy.write_row(r)


def lbnl_frame(leak: float, seed_: int = 3) -> pd.DataFrame:
    """A small simulated fan-coil unit: the cooling valve opens with zone load; a leak adds flow
    when the valve should be closed."""
    rng = np.random.default_rng(seed_)
    idx = pd.date_range("2018-01-01T00:00:00Z", periods=96 * 70, freq="15min")
    n = len(idx)
    hour = idx.hour + idx.minute / 60
    outdoor = 18 + 8 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.5, n)
    occupied = ((idx.day_of_week < 5) & (hour >= 8) & (hour < 18)).astype(float)
    cool_valve = np.clip((outdoor - 20) / 10, 0, 1) * occupied * 0.5
    heat_valve = np.clip((15 - outdoor) / 10, 0, 1) * occupied * 0.5
    cool_valve = np.clip(cool_valve + leak * (cool_valve < 0.01), 0, 1)
    chw = 0.0002 * cool_valve + rng.normal(0, 2e-6, n).clip(0, None)
    hw = 0.00006 * heat_valve
    zone = 22 + 0.1 * (outdoor - 18) - 3 * leak * (1 - occupied) + rng.normal(0, 0.2, n)
    return pd.DataFrame({
        "zone_air_temperature": zone, "zone_cooling_setpoint": np.where(occupied > 0, 24.0, 29.4),
        "zone_heating_setpoint": np.where(occupied > 0, 20.0, 12.8), "mixed_air_temperature": outdoor * 0.3 + zone * 0.7,
        "supply_air_temperature": zone - 8 * cool_valve + 10 * heat_valve, "return_air_temperature": zone,
        "cooling_valve_position": cool_valve, "heating_valve_position": heat_valve, "damper_position": 0.1 * occupied,
        "chilled_water_flow": chw, "chilled_water_supply_temperature": np.full(n, 7.2),
        "chilled_water_return_temperature": 12 + 3 * cool_valve, "hot_water_flow": hw,
        "hot_water_supply_temperature": np.full(n, 48.9), "hot_water_return_temperature": 35 - 5 * heat_valve,
        "supply_air_flow": 0.05 + 0.2 * occupied, "outdoor_air_flow": 0.01 * occupied, "outdoor_temperature": outdoor,
        "mixed_air_humidity": np.full(n, 50.0), "outdoor_humidity": np.full(n, 60.0), "supply_air_humidity": np.full(n, 55.0),
        "return_air_humidity": np.full(n, 50.0), "equipment_mode": 1 + occupied,
    }, index=pd.DatetimeIndex(idx, name="ts")).astype("float32")


def seed_lbnl(admin, root: Path) -> None:
    directory = root / "lbnl-fdd-fcu" / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    for run_id, label, severity, fault_free in LBNL_RUNS:
        leak = 0.0 if fault_free else float(severity) / 100
        f = lbnl_frame(leak)
        f.reset_index().to_parquet(directory / f"{run_id}.parquet", index=False)
        admin.execute("""INSERT INTO core.dataset_run (dataset_id, run_id, label, severity, fault_free, file_uri, rows,
                                                       time_start, time_end, columns)
                         VALUES ('lbnl-fdd-fcu', %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                      (run_id, label, severity, fault_free, f"lbnl-fdd-fcu/runs/{run_id}.parquet", len(f),
                       f.index[0].to_pydatetime(), f.index[-1].to_pydatetime(), list(f.columns)))


@pytest.fixture(scope="session")
def pg():
    with PostgresContainer("postgres:16.16-alpine", username="postgres", password="postgres", dbname="buildingmind") as c:
        admin = psycopg.connect(host=c.get_container_host_ip(), port=c.get_exposed_port(5432), user="postgres",
                                password="postgres", dbname="buildingmind", autocommit=True)
        admin.execute("CREATE ROLE bm_anomaly LOGIN PASSWORD 'anomaly-test'")
        for m in MIGRATIONS:
            admin.execute(m.read_text())
        seed(admin)
        yield {"host": c.get_container_host_ip(), "port": int(c.get_exposed_port(5432)), "admin": admin}
        admin.close()


def _settings(pg, artefacts) -> dict[str, str]:
    return {"BM_DB_HOST": pg["host"], "BM_DB_PORT": str(pg["port"]), "BM_DB_USER": "bm_anomaly",
            "BM_DB_PASSWORD": "anomaly-test", "BM_AUTH_ENABLED": "false", "BM_ARTEFACT_ROOT": str(artefacts)}


@pytest.fixture(scope="session")
def session_env(pg, tmp_path_factory):
    root = tmp_path_factory.getbasetemp() / "artefacts"
    os.environ.update(_settings(pg, root))
    os.environ.pop("BM_FORECASTING_URL", None)
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    seed_lbnl(pg["admin"], root)
    return pg["admin"]


@pytest.fixture()
def env(session_env, pg, tmp_path_factory, monkeypatch):
    for k, v in _settings(pg, tmp_path_factory.getbasetemp() / "artefacts").items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("BM_FORECASTING_URL", raising=False)
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    yield pg["admin"]
    get_settings.cache_clear()

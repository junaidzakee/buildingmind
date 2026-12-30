"""Real PostgreSQL with all migrations; the service connects as the least-privilege bm_twin login.
Seeded once per session with synthetic data made for these tests (never real building data):

- b-twin (Europe/Zurich): outdoor temperature swinging between heating and cooling weather, solar
  irradiance, a building HVAC meter, and three zones simulated from known models:
  z-1r  1R1C with a mixed valve (heats when Trm < 15 degC, cools above), closed-loop P control;
  z-2r  2R2C (HVAC into the thermal mass) with a mixed valve;
  z-nov no valve (free-floating 1R1C).
  Injected faults in z-1r: air temperatures of 48 degC (implausible), quality-4 readings and a
  setpoint of 45 degC; the loader must drop and count them.
  z-2r has one gap-filled validation day (quality 1) with values 5 K off: never a target.
- b-short: one zone with only three days of data (too few training runs: skipped, not fatal).
- b-novalue: zone temperatures only, no outdoor temperature (capability missing).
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

SPLIT = {"train": {"start": "2022-01-01T00:00:00Z", "end": "2022-03-02T00:00:00Z"},
         "validation": {"start": "2022-03-02T00:00:00Z", "end": "2022-03-23T00:00:00Z"},
         "test": {"start": "2022-03-23T00:00:00Z", "end": "2022-04-13T00:00:00Z"}}
INDEX = pd.date_range("2021-12-29T00:00:00Z", "2022-04-13T00:00:00Z", freq="15min", inclusive="left")
TRUE_1R = {"a": 0.02, "b": 0.4, "c": 0.15, "d": -0.01, "e": 0.01}
TRUE_2R = {"a": 0.006, "f": 0.12, "g": 0.03, "b": 0.3, "c": 0.12, "d": -0.008, "e": 0.004}
TRUE_NOV = {"a": 0.015, "b": 0.5, "e": 0.03}
BAD_T = pd.Timestamp("2022-01-20T10:00:00Z")
QUALITY4_T = pd.Timestamp("2022-01-21T10:00:00Z")
GAP_FILLED = (pd.Timestamp("2022-03-10T00:00:00Z"), pd.Timestamp("2022-03-11T00:00:00Z"))   # validation, z-2r
BAD_SP = pd.Timestamp("2022-01-22T10:00:00Z")


def weather(n: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    day = np.arange(n) / 96
    hour = (np.arange(n) % 96) / 4
    outdoor = 15 + 11 * np.sin(2 * np.pi * day / 50) + 5 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.3, n)
    solar = np.clip(700 * np.sin(np.pi * (hour - 6) / 12), 0, None) * rng.uniform(0.4, 1.0, n)
    trm = pd.Series(outdoor).rolling(96, min_periods=48).mean().bfill().to_numpy()
    return outdoor, solar, trm


def setpoint(n: int) -> np.ndarray:
    hour = (np.arange(n) % 96) / 4
    return np.where((hour >= 6) & (hour < 20), 21.5, 19.5)


def simulate(kind: str, p: dict, outdoor, solar, trm, sp, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """True zone temperature, valve opening (P control, mode from Trm) and HVAC heat per step."""
    n = len(outdoor)
    T = np.empty(n)
    u = np.zeros(n)
    q_all = np.zeros(n)
    t, tm = 20.0, 20.0
    for k in range(n):
        T[k] = t
        if kind != "none":
            heating = trm[k] < 15
            err = (sp[k] - t) if heating else (t - sp[k])
            u[k] = float(np.clip(0.6 * err, 0, 1))
        q = u[k] * (p.get("c", 0) + p.get("d", 0) * trm[k])
        q_all[k] = q
        if kind == "2r2c":
            t_next = t + p["a"] * (outdoor[k] - t) + p["f"] * (tm - t) + p["b"] * solar[k] / 1000 + p["e"]
            tm = tm + p["g"] * (t - tm) + q
            t = t_next + rng.normal(0, 0.005)
        else:
            t = t + p["a"] * (outdoor[k] - t) + p["b"] * solar[k] / 1000 + q + p["e"] + rng.normal(0, 0.005)
    return T, u, q_all


def seed(admin) -> None:
    admin.execute("INSERT INTO core.dataset (id, name, status) VALUES ('twinsyn', 'twinsyn', 'READY')")
    admin.execute("INSERT INTO core.dataset_mapping (dataset_id, adapter, mapping, checksum, valid) "
                  "VALUES ('twinsyn', 'wide_csv', %s, repeat('0', 64), true)", (Jsonb({"split": SPLIT}),))
    admin.execute("INSERT INTO core.building (id, name, timezone) VALUES ('b-twin', 'Twin', 'Europe/Zurich'), "
                  "('b-short', 'Short', 'UTC'), ('b-novalue', 'No outdoor', 'UTC')")
    for zone, building in (("z-1r", "b-twin"), ("z-2r", "b-twin"), ("z-nov", "b-twin"), ("z-s", "b-short"),
                           ("z-o", "b-novalue")):
        admin.execute("INSERT INTO core.zone (id, building_id, code) VALUES (%s, %s, %s)", (zone, building, zone))

    counter = iter(range(10_000))

    def point(building, zone, ptype):
        return admin.execute("""INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                                VALUES (%s, %s, 'twinsyn', %s, 'x', 'sensor', %s) RETURNING id""",
                             (building, zone, ptype, f"{building}-{zone}-{ptype}-{next(counter)}")).fetchone()[0]

    rng = np.random.default_rng(7)
    n = len(INDEX)
    rows: list[tuple] = []

    def add(building, zone, ptype, values, quality=None, index=INDEX):
        pid = point(building, zone, ptype)
        q = quality if quality is not None else np.zeros(len(values), dtype=int)
        rows.extend((pid, t, float(v), int(qq)) for t, v, qq in zip(index, values, q) if np.isfinite(v))

    outdoor, solar, trm = weather(n, rng)
    sp = setpoint(n)
    add("b-twin", None, "outdoor_temperature", outdoor)
    add("b-twin", None, "solar_irradiance", solar)
    heat = np.zeros(n)
    for zone, kind, p in (("z-1r", "1r1c", TRUE_1R), ("z-2r", "2r2c", TRUE_2R), ("z-nov", "none", TRUE_NOV)):
        T, u, q = simulate(kind, p, outdoor, solar, trm, sp, rng)
        heat += q
        observed = T + rng.normal(0, 0.05, n)
        quality = np.zeros(n, dtype=int)
        zsp = sp.copy()
        if zone == "z-1r":
            observed[INDEX.get_loc(BAD_T)] = 48.0
            quality[INDEX.get_loc(QUALITY4_T)] = 4
            zsp = zsp.astype(float)
            zsp[INDEX.get_loc(BAD_SP)] = 45.0
        if zone == "z-2r":
            # a gap-filled day whose values are 5 K off: usable as warm-up input, never as a target
            gap = (INDEX >= GAP_FILLED[0]) & (INDEX < GAP_FILLED[1])
            observed[gap] += 5.0
            quality[gap] = 1
        add("b-twin", zone, "zone_air_temperature", observed, quality)
        add("b-twin", zone, "zone_setpoint", zsp)
        if kind != "none":
            # two valves per zone, as NEST zones have several: averaged only where both report
            add("b-twin", zone, "valve_position", u)
            add("b-twin", zone, "valve_position", u)
    add("b-twin", None, "hvac_power", heat * 20 + rng.normal(0, 0.05, n))

    short = INDEX[(INDEX >= "2022-01-10") & (INDEX < "2022-01-13")]
    add("b-short", None, "outdoor_temperature", np.full(len(short), 5.0), index=short)
    add("b-short", None, "solar_irradiance", np.zeros(len(short)), index=short)
    add("b-short", "z-s", "zone_air_temperature", np.full(len(short), 21.0), index=short)
    add("b-novalue", "z-o", "zone_air_temperature", np.full(200, 21.0), index=INDEX[:200])
    with admin.cursor() as cur:
        with cur.copy("COPY ts.observation (point_id, ts, value, quality) FROM STDIN") as copy:
            for r in rows:
                copy.write_row(r)


NEED_UNSCORED_MODELS = ("test_control.py", "test_digital_twin.py")


def pytest_collection_modifyitems(items):
    """The session's models are test-scored once. These files check them before and during that scoring, so they run
    before every file that needs scored models (fixture `scored`), whatever the files are called."""
    items.sort(key=lambda item: item.path.name not in NEED_UNSCORED_MODELS)          # stable: the rest keeps its order


@pytest.fixture(scope="session")
def pg():
    with PostgresContainer("postgres:16.16-alpine", username="postgres", password="postgres", dbname="buildingmind") as c:
        admin = psycopg.connect(host=c.get_container_host_ip(), port=c.get_exposed_port(5432), user="postgres",
                                password="postgres", dbname="buildingmind", autocommit=True)
        admin.execute("CREATE ROLE bm_twin LOGIN PASSWORD 'twin-test'")
        for m in MIGRATIONS:
            admin.execute(m.read_text())
        seed(admin)
        yield {"host": c.get_container_host_ip(), "port": int(c.get_exposed_port(5432)), "admin": admin}
        admin.close()


def _settings(pg, artefacts) -> dict[str, str]:
    return {"BM_DB_HOST": pg["host"], "BM_DB_PORT": str(pg["port"]), "BM_DB_USER": "bm_twin",
            "BM_DB_PASSWORD": "twin-test", "BM_AUTH_ENABLED": "false", "BM_ARTEFACT_ROOT": str(artefacts)}


@pytest.fixture()
def env(pg, tmp_path_factory, monkeypatch):
    for k, v in _settings(pg, tmp_path_factory.getbasetemp() / "artefacts").items():
        monkeypatch.setenv(k, v)
    from bm_common import registry
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    registry.clear_cache()
    yield pg["admin"]
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def trained(pg, tmp_path_factory):
    """One model of b-twin, trained once for the session (as the bm_twin login)."""
    mp = pytest.MonkeyPatch()
    for k, v in _settings(pg, tmp_path_factory.getbasetemp() / "artefacts").items():
        mp.setenv(k, v)
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    from twin import training
    summary = training.train({"building_id": "b-twin", "algorithm": "rc"})
    mp.undo()
    get_settings.cache_clear()
    os.environ.pop("BM_AUTH_ENABLED", None)
    return summary


@pytest.fixture(scope="session")
def control_trained(pg, trained, tmp_path_factory):
    """One controller/power model of b-twin, fitted against the session's thermal model."""
    mp = pytest.MonkeyPatch()
    for k, v in _settings(pg, tmp_path_factory.getbasetemp() / "artefacts").items():
        mp.setenv(k, v)
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    from twin import training
    summary = training.train({"building_id": "b-twin", "algorithm": "pi",
                              "config": {"thermal_model_id": trained["model_id"], "protocol": "m2"}})
    mp.undo()
    get_settings.cache_clear()
    os.environ.pop("BM_AUTH_ENABLED", None)
    return summary


@pytest.fixture(scope="session")
def control_m21_trained(pg, trained, control_trained, tmp_path_factory):
    """A milestone-2.1 controller/power model of b-twin (default protocol), next to the milestone-2 one."""
    mp = pytest.MonkeyPatch()
    for k, v in _settings(pg, tmp_path_factory.getbasetemp() / "artefacts").items():
        mp.setenv(k, v)
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    from twin import training
    summary = training.train({"building_id": "b-twin", "algorithm": "pi",
                              "config": {"thermal_model_id": trained["model_id"]}})
    mp.undo()
    get_settings.cache_clear()
    os.environ.pop("BM_AUTH_ENABLED", None)
    return summary

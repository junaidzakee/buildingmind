"""Real PostgreSQL with all migrations; the service connects as the least-privilege
bm_forecasting login. A synthetic building is seeded once per session."""

from __future__ import annotations

import warnings
from pathlib import Path

import psycopg
import pytest
from psycopg.types.json import Jsonb

REPO = Path(__file__).resolve().parents[3]
MIGRATIONS = sorted((REPO / "infrastructure" / "database" / "migrations").glob("V*.sql"),
                    key=lambda p: int(p.name[1:].split("__")[0]))
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from testcontainers.postgres import PostgresContainer

SPLIT = {"train": {"start": "2022-01-01T00:00:00Z", "end": "2022-02-10T00:00:00Z"},
         "validation": {"start": "2022-02-10T00:00:00Z", "end": "2022-02-20T00:00:00Z"},
         "test": {"start": "2022-02-20T00:00:00Z", "end": "2022-03-02T00:00:00Z"}}


def seed(admin) -> None:
    """60 days of 15-min data for building b-syn. Power depends on hour of day, outdoor
    temperature and presence (real occupancy matters), plus noise; a synthetic schedule too."""
    admin.execute("INSERT INTO core.dataset (id, name, status) VALUES ('syn', 'synthetic', 'READY')")
    admin.execute("INSERT INTO core.dataset_mapping (dataset_id, adapter, mapping, checksum, valid) "
                  "VALUES ('syn', 'wide_csv', %s, repeat('0', 64), true)", (Jsonb({"split": SPLIT}),))
    admin.execute("INSERT INTO core.building (id, name, timezone) VALUES ('b-syn', 'Synthetic', 'Europe/Zurich')")
    admin.execute("INSERT INTO core.zone (id, building_id, code) VALUES ('z-syn', 'b-syn', 'room')")
    ids = {}
    for ptype, zone in (("electric_power_total", None), ("outdoor_temperature", None), ("solar_irradiance", None),
                        ("occupancy_synthetic", None), ("occupancy_presence", "z-syn")):
        ids[ptype] = admin.execute("""INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                                      VALUES ('b-syn', %s, 'syn', %s, 'x', 'sensor', %s) RETURNING id""",
                                   (zone, ptype, ptype)).fetchone()[0]
    admin.execute("SELECT setseed(0.42)")
    admin.execute(f"""
        WITH t AS (SELECT ts, extract(epoch FROM ts) / 3600.0 AS hrs, extract(dow FROM ts) AS dow
                     FROM generate_series('2021-12-24T00:00Z'::timestamptz, '2022-03-03T00:00Z', '15 minutes') ts),
             w AS (SELECT ts, hrs, dow, 5 + 6 * sin(2 * pi() * (hrs - 9) / 24) AS temp,
                          greatest(0, 600 * sin(2 * pi() * (hrs - 6) / 24)) AS irr,
                          CASE WHEN dow BETWEEN 1 AND 5 AND mod(hrs::int, 24) BETWEEN 7 AND 17 AND abs(hashtext(ts::date::text)) % 4 <> 0
                               THEN 1 ELSE 0 END AS pres FROM t)
        INSERT INTO ts.observation (point_id, ts, value, quality)
        SELECT {ids['electric_power_total']}, ts, 1.0 + 0.08 * (15 - temp) + 1.5 * pres + 0.1 * random(), 0 FROM w
        UNION ALL SELECT {ids['outdoor_temperature']}, ts, temp, 0 FROM w
        UNION ALL SELECT {ids['solar_irradiance']}, ts, irr, 0 FROM w
        UNION ALL SELECT {ids['occupancy_presence']}, ts, pres, 0 FROM w
        UNION ALL SELECT {ids['occupancy_synthetic']}, ts, CASE WHEN dow BETWEEN 1 AND 5 AND mod(hrs::int, 24) BETWEEN 7 AND 17 THEN 3 ELSE 0 END, 2 FROM w""")
    admin.execute("INSERT INTO ctx.holiday (region, day, name) VALUES ('CH-ZH', '2022-01-01', 'Neujahrstag')")


@pytest.fixture(scope="session")
def pg():
    with PostgresContainer("postgres:16.16-alpine", username="postgres", password="postgres", dbname="buildingmind") as c:
        admin = psycopg.connect(host=c.get_container_host_ip(), port=c.get_exposed_port(5432), user="postgres",
                                password="postgres", dbname="buildingmind", autocommit=True)
        admin.execute("CREATE ROLE bm_forecasting LOGIN PASSWORD 'forecasting-test'")
        for m in MIGRATIONS:
            admin.execute(m.read_text())
        seed(admin)
        yield {"host": c.get_container_host_ip(), "port": int(c.get_exposed_port(5432)), "admin": admin}
        admin.close()


@pytest.fixture()
def env(pg, tmp_path_factory, monkeypatch):
    artefacts = tmp_path_factory.getbasetemp() / "artefacts"
    for k, v in {"BM_DB_HOST": pg["host"], "BM_DB_PORT": str(pg["port"]), "BM_DB_USER": "bm_forecasting",
                 "BM_DB_PASSWORD": "forecasting-test", "BM_AUTH_ENABLED": "false",
                 "BM_ARTEFACT_ROOT": str(artefacts)}.items():
        monkeypatch.setenv(k, v)
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    yield pg["admin"]
    get_settings.cache_clear()

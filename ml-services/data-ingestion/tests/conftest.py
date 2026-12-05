"""Test fixtures: a real PostgreSQL 16 with every migration applied, the service connected
as the least-privilege bm_ingestion login, and a temporary repository root for files."""

from __future__ import annotations

import os
import shutil
import warnings
from pathlib import Path

import psycopg
import pytest

REPO = Path(__file__).resolve().parents[3]
MIGRATIONS = sorted((REPO / "infrastructure" / "database" / "migrations").glob("V*.sql"),
                    key=lambda p: int(p.name[1:].split("__")[0]))

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from testcontainers.postgres import PostgresContainer


@pytest.fixture(scope="session")
def pg():
    with PostgresContainer("postgres:16.16-alpine", username="postgres", password="postgres", dbname="buildingmind") as c:
        admin = psycopg.connect(host=c.get_container_host_ip(), port=c.get_exposed_port(5432), user="postgres",
                                password="postgres", dbname="buildingmind", autocommit=True)
        admin.execute("CREATE ROLE bm_ingestion LOGIN PASSWORD 'ingestion-test'")
        for m in MIGRATIONS:
            admin.execute(m.read_text())
        yield {"host": c.get_container_host_ip(), "port": int(c.get_exposed_port(5432)), "admin": admin}
        admin.close()


@pytest.fixture()
def repo(tmp_path: Path, pg, monkeypatch) -> Path:
    """Temporary repository root with the real mapping schema; service settings point at it and the test DB."""
    (tmp_path / "contracts" / "dataset-mappings").mkdir(parents=True)
    shutil.copy(REPO / "contracts" / "dataset-mappings" / "dataset-mapping.schema.json",
                tmp_path / "contracts" / "dataset-mappings")
    (tmp_path / "data").mkdir()
    env = {"BM_REPO_ROOT": str(tmp_path), "BM_ARTEFACT_ROOT": str(tmp_path / "data" / "derived"),
           "BM_DB_HOST": pg["host"], "BM_DB_PORT": str(pg["port"]), "BM_DB_USER": "bm_ingestion",
           "BM_DB_PASSWORD": "ingestion-test", "BM_AUTH_ENABLED": "false"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from bm_common.settings import get_settings
    from ingestion import mapping
    get_settings.cache_clear()
    mapping._schema_validator.cache_clear()
    yield tmp_path
    get_settings.cache_clear()
    mapping._schema_validator.cache_clear()


@pytest.fixture()
def admin(pg):
    """Superuser connection (plays the backend's part: registering datasets and storing mappings)."""
    conn = pg["admin"]
    conn.execute("""TRUNCATE core.dataset, core.building, ops.job, ops.outbox, ctx.holiday, ctx.carbon_intensity,
                    ctx.tariff RESTART IDENTITY CASCADE""")
    return conn


def register(admin, mapping: dict) -> None:
    """What the backend does on POST /datasets + PUT /datasets/{id}/mapping."""
    from psycopg.types.json import Jsonb
    d = mapping["dataset"]
    admin.execute("INSERT INTO core.dataset (id, name, status) VALUES (%s, %s, 'MAPPED')", (d["id"], d["name"]))
    admin.execute("""INSERT INTO core.dataset_mapping (dataset_id, adapter, mapping, checksum, valid)
                     VALUES (%s, %s, %s, repeat('0', 64), true)""", (d["id"], mapping["adapter"]["type"], Jsonb(mapping)))


def update_mapping(admin, mapping: dict) -> None:
    from psycopg.types.json import Jsonb
    admin.execute("UPDATE core.dataset_mapping SET mapping = %s WHERE dataset_id = %s",
                  (Jsonb(mapping), mapping["dataset"]["id"]))

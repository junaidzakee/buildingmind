"""Database access: one short-lived connection per unit of work (laptop-scale services)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

from bm_common.settings import ServiceSettings, get_settings


@contextmanager
def connect(settings: ServiceSettings | None = None, autocommit: bool = False) -> Iterator[psycopg.Connection]:
    """Opens a connection; commits on success, rolls back on error. Rows are dicts. Session time zone is UTC."""
    s = settings or get_settings()
    with psycopg.connect(s.dsn, autocommit=autocommit, row_factory=dict_row) as conn:
        conn.execute("SET TIME ZONE 'UTC'")
        yield conn


def ping(settings: ServiceSettings | None = None) -> bool:
    try:
        with connect(settings, autocommit=True) as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.Error:
        return False

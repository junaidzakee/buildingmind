"""The test period is scored once per model (research doc, section 8). Every scorer calls this
module, so the rule holds for the API, the worker, the command line and direct calls alike."""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from bm_common import registry
from bm_common.problems import ApiError
from occupancy import SERVICE

DEFAULT_SPLIT = "validation"


def check(conn: psycopg.Connection, model_ids: list[str], split: str) -> None:
    """Refuses the whole request if one of the models has test results already."""
    if split != "test":
        return
    used = [m for m in model_ids if any(k.startswith("test_") for k in registry.get(conn, SERVICE, m)["metrics"] or {})]
    if used:
        raise ApiError("CONFLICT", f"already scored on test: {used}; a model is scored on test once")


def store(conn: psycopg.Connection, model_id: str, split: str, metrics: dict[str, Any]) -> None:
    """Adds the metrics to the model. The row is locked, so of two scorings at once only one is stored."""
    conn.execute("SELECT 1 FROM ml.model WHERE id = %s FOR UPDATE", (model_id,))
    check(conn, [model_id], split)
    conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s", (Jsonb(metrics), model_id))

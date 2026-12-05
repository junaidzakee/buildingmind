"""Domain events into ops.outbox (CloudEvents data per contracts/events/*.schema.json).
Insert in the same transaction as the change the event describes."""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
from psycopg.types.json import Jsonb


def emit(conn: psycopg.Connection, event_type: str, source: str, subject: str | None, data: dict[str, Any],
         traceparent: str | None = None) -> str:
    event_id = str(uuid.uuid4())
    conn.execute("""INSERT INTO ops.outbox (event_id, event_type, source, subject, payload, traceparent)
                    VALUES (%s, %s, %s, %s, %s, %s)""",
                 (event_id, event_type, source, subject, Jsonb(data), traceparent))
    return event_id

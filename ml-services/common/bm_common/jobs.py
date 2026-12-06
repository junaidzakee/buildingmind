"""Job queue on ops.job (ARCHITECTURE section 4): claim with FOR UPDATE SKIP LOCKED,
heartbeat and progress while running, then SUCCEEDED or FAILED with result or error.
Failed jobs are retried until max_attempts.
"""

from __future__ import annotations

import json
import logging
import socket
import time
import traceback
import uuid
from collections.abc import Callable
from typing import Any

from psycopg.types.json import Jsonb

from bm_common import db

log = logging.getLogger("bm.jobs")


class JobContext:
    """Handed to a job handler: payload plus progress reporting."""

    def __init__(self, job: dict[str, Any], worker_id: str):
        self.job_id = str(job["id"])
        self.job_type = job["job_type"]
        self.payload: dict[str, Any] = job["payload"] or {}
        self.created_by = job.get("created_by")
        self._worker = worker_id

    def progress(self, fraction: float, message: str | None = None) -> None:
        fraction = max(0.0, min(1.0, fraction))
        with db.connect() as conn:
            conn.execute("UPDATE ops.job SET progress = %s, heartbeat_at = now() WHERE id = %s AND locked_by = %s",
                         (fraction, self.job_id, self._worker))
        if message:
            log.info("job %s %.0f%% %s", self.job_id, fraction * 100, message)


def get_job(job_id: str) -> dict[str, Any] | None:
    try:
        uuid.UUID(job_id)
    except ValueError:
        return None
    with db.connect() as conn:
        row = conn.execute("""SELECT id::text AS job_id, job_type, status, progress, created_at, started_at,
                                     finished_at, result, error FROM ops.job WHERE id = %s""", (job_id,)).fetchone()
    return row


def claim(job_types: list[str], worker_id: str) -> dict[str, Any] | None:
    with db.connect() as conn:
        row = conn.execute("""
            UPDATE ops.job SET status = 'RUNNING', locked_by = %s, started_at = COALESCE(started_at, now()),
                               heartbeat_at = now(), attempts = attempts + 1
             WHERE id = (SELECT id FROM ops.job
                          WHERE status = 'QUEUED' AND job_type = ANY(%s)
                          ORDER BY created_at
                          FOR UPDATE SKIP LOCKED LIMIT 1)
            RETURNING *""", (worker_id, job_types)).fetchone()
    return row


def complete(job_id: str, worker_id: str, result: dict[str, Any]) -> None:
    with db.connect() as conn:
        conn.execute("""UPDATE ops.job SET status = 'SUCCEEDED', progress = 1, result = %s, error = NULL,
                                           finished_at = now(), heartbeat_at = now()
                         WHERE id = %s AND locked_by = %s""", (Jsonb(result), job_id, worker_id))


def fail(job: dict[str, Any], worker_id: str, error: dict[str, Any]) -> bool:
    """Marks the job failed, or re-queues it when attempts remain. Returns True if it will be retried."""
    retry = job["attempts"] < job["max_attempts"] and error.get("retryable", True)
    with db.connect() as conn:
        conn.execute("""UPDATE ops.job SET status = %s, error = %s, locked_by = NULL,
                                           finished_at = CASE WHEN %s THEN NULL ELSE now() END
                         WHERE id = %s AND locked_by = %s""",
                     ("QUEUED" if retry else "FAILED", Jsonb(error), retry, str(job["id"]), worker_id))
    return retry


def run_worker(handlers: dict[str, Callable[[JobContext], dict[str, Any]]], poll_seconds: float = 2.0,
               once: bool = False,
               on_final_failure: Callable[[JobContext, dict[str, Any]], None] | None = None) -> int:
    """Claims and runs jobs of the given types until stopped. With once=True, runs at most one job.
    A handler returns the job result; raising marks the job failed (PermanentJobError: no retry).
    on_final_failure runs when a job fails with no retries left (e.g. to mark a dataset FAILED)."""
    worker_id = f"{socket.gethostname()}:{uuid.uuid4().hex[:8]}"
    log.info("worker %s handling %s", worker_id, sorted(handlers))
    done = 0
    while True:
        job = claim(list(handlers), worker_id)
        if job is None:
            if once:
                return done
            time.sleep(poll_seconds)
            continue
        ctx = JobContext(job, worker_id)
        log.info("job %s (%s) started, attempt %s", ctx.job_id, ctx.job_type, job["attempts"])
        try:
            result = handlers[ctx.job_type](ctx)
            complete(ctx.job_id, worker_id, json.loads(json.dumps(result, default=str)))
            log.info("job %s succeeded", ctx.job_id)
        except Exception as exc:  # noqa: BLE001 - every failure is recorded on the job
            error = {
                "type": "https://buildingmind.ai/problems/internal",
                "title": "Job failed",
                "status": 500,
                "code": getattr(exc, "code", "INTERNAL"),
                "detail": str(exc)[:2000],
                "retryable": not isinstance(exc, PermanentJobError),
            }
            log.error("job %s failed: %s\n%s", ctx.job_id, exc, traceback.format_exc())
            retried = fail(job, worker_id, error)
            if not retried and on_final_failure is not None:
                on_final_failure(ctx, error)
        done += 1
        if once:
            return done


class PermanentJobError(Exception):
    """A failure that retrying will not fix (bad mapping, missing file)."""

    def __init__(self, message: str, code: str = "VALIDATION_FAILED"):
        super().__init__(message)
        self.code = code


def enqueue(conn, job_type: str, payload: dict[str, Any], created_by: str | None = None) -> str:
    """Queues a job in the caller's transaction and returns its id."""
    job_id = str(uuid.uuid4())
    conn.execute("INSERT INTO ops.job (id, job_type, payload, created_by) VALUES (%s, %s, %s, %s)",
                 (job_id, job_type, Jsonb(payload), created_by))
    return job_id

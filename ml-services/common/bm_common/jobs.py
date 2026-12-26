"""Job queue on ops.job (ARCHITECTURE section 4): claim with FOR UPDATE SKIP LOCKED,
heartbeat and progress while running, then SUCCEEDED or FAILED with result or error.
Failed jobs are retried until max_attempts.

Crashed workers: while a handler runs, a background thread refreshes heartbeat_at, so a job is
alive for as long as its process is, whether or not it reports progress (a deep-model fit may run
for hours without). Before claiming, a worker recovers RUNNING jobs of its own types whose
heartbeat is older than the limit (settings job_stale_after_seconds, database clock). A worker that
was only presumed dead (a suspended laptop, say) no longer owns its job: its result is dropped, but
its work was done twice, so handlers must be safe to run again.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from typing import Any

from psycopg.types.json import Jsonb

from bm_common import db
from bm_common.settings import get_settings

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


def recover(job_types: list[str],
            on_final_failure: Callable[[JobContext, dict[str, Any]], None] | None = None) -> list[str]:
    """Takes over jobs of these types whose worker died: re-queued while attempts remain, otherwise
    FAILED after on_final_failure. Returns the ids of the recovered jobs. A job that never had a
    heartbeat is judged by its start. Each job is handled in one transaction with its row locked, so
    two workers never recover it twice. on_final_failure runs before the job is marked: if it (or
    this worker) fails, the job stays as it was and the next recovery tries again."""
    limit = get_settings().job_stale_after_seconds
    recovered: list[str] = []
    seen: list[str] = []
    while True:
        with db.connect() as conn:
            job = conn.execute("""
                SELECT * FROM ops.job
                 WHERE status = 'RUNNING' AND job_type = ANY(%s) AND id <> ALL(%s::uuid[])
                   AND COALESCE(heartbeat_at, started_at, created_at) < now() - make_interval(secs => %s)
                 ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1""", (job_types, seen, limit)).fetchone()
            if job is None:
                return recovered
            job_id, retry = str(job["id"]), job["attempts"] < job["max_attempts"]
            seen.append(job_id)
            error = _error("INTERNAL", f"the worker running this job gave no sign of life for over {limit:g} s "
                                       f"(attempt {job['attempts']} of {job['max_attempts']})", retryable=True)
            if not retry and on_final_failure is not None:
                try:
                    on_final_failure(JobContext(job, job["locked_by"]), error)
                except Exception:  # noqa: BLE001 - one job's handler must not stop the worker
                    log.exception("job %s: final-failure handler failed; will be tried again", job_id)
                    continue
            conn.execute("""UPDATE ops.job SET status = %s, error = %s, locked_by = NULL,
                                               finished_at = CASE WHEN %s THEN NULL ELSE now() END
                             WHERE id = %s""", ("QUEUED" if retry else "FAILED", Jsonb(error), retry, job_id))
        recovered.append(job_id)
        log.warning("job %s (%s) of worker %s %s: %s", job_id, job["job_type"], job["locked_by"],
                    "re-queued" if retry else "failed", error["detail"])


class _Heartbeat:
    """Refreshes a running job's heartbeat from a background thread, each time on its own short
    connection, for as long as the `with` block runs. A failed refresh is logged and tried again."""

    def __init__(self, job_id: str, worker_id: str):
        self._job_id, self._worker = job_id, worker_id
        self._interval = get_settings().job_heartbeat_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"job-heartbeat-{job_id}", daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                with db.connect() as conn:
                    held = conn.execute("UPDATE ops.job SET heartbeat_at = now() WHERE id = %s AND locked_by = %s",
                                        (self._job_id, self._worker)).rowcount
            except Exception as exc:  # noqa: BLE001 - never stops the job
                log.warning("job %s: heartbeat failed, trying again: %s", self._job_id, exc)
                continue
            if not held:
                _lost(self._job_id, self._worker, "it keeps running, but its outcome will be dropped")
                return

    def __enter__(self) -> None:
        self._thread.start()

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=10)   # a refresh stuck on the network must not hold up the worker


def _lost(job_id: str, worker_id: str, consequence: str) -> None:
    log.warning("job %s is no longer held by worker %s (presumed dead and recovered): %s", job_id, worker_id, consequence)


def _error(code: str, detail: str, retryable: bool) -> dict[str, Any]:
    return {"type": "https://buildingmind.ai/problems/internal", "title": "Job failed", "status": 500, "code": code,
            "detail": detail[:2000], "retryable": retryable}


def complete(job_id: str, worker_id: str, result: dict[str, Any]) -> bool:
    """Stores the result. False when the job is no longer this worker's: the result is then dropped."""
    with db.connect() as conn:
        held = conn.execute("""UPDATE ops.job SET status = 'SUCCEEDED', progress = 1, result = %s, error = NULL,
                                           finished_at = now(), heartbeat_at = now()
                         WHERE id = %s AND locked_by = %s""", (Jsonb(result), job_id, worker_id)).rowcount
    if not held:
        _lost(job_id, worker_id, "its result was dropped")
    return bool(held)


def fail(job: dict[str, Any], worker_id: str, error: dict[str, Any]) -> bool:
    """Marks the job failed, or re-queues it when attempts remain. Returns False only when this call
    made the job fail for good; a job this worker no longer holds is not its to fail."""
    retry = job["attempts"] < job["max_attempts"] and error.get("retryable", True)
    with db.connect() as conn:
        held = conn.execute("""UPDATE ops.job SET status = %s, error = %s, locked_by = NULL,
                                                  finished_at = CASE WHEN %s THEN NULL ELSE now() END
                                WHERE id = %s AND locked_by = %s""",
                            ("QUEUED" if retry else "FAILED", Jsonb(error), retry, str(job["id"]), worker_id)).rowcount
    if not held:
        _lost(str(job["id"]), worker_id, "its failure was dropped")
        return True
    return retry


def run_worker(handlers: dict[str, Callable[[JobContext], dict[str, Any]]], poll_seconds: float = 2.0,
               once: bool = False,
               on_final_failure: Callable[[JobContext, dict[str, Any]], None] | None = None) -> int:
    """Claims and runs jobs of the given types until stopped. With once=True, runs at most one job.
    A handler returns the job result; raising marks the job failed (PermanentJobError: no retry).
    on_final_failure runs when a job fails with no retries left (e.g. to mark a dataset FAILED), also
    for a job whose worker died; it may run more than once for a job."""
    worker_id = f"{socket.gethostname()}:{uuid.uuid4().hex[:8]}"
    log.info("worker %s handling %s", worker_id, sorted(handlers))
    done = 0
    while True:
        recover(list(handlers), on_final_failure)
        job = claim(list(handlers), worker_id)
        if job is None:
            if once:
                return done
            time.sleep(poll_seconds)
            continue
        ctx = JobContext(job, worker_id)
        log.info("job %s (%s) started, attempt %s", ctx.job_id, ctx.job_type, job["attempts"])
        try:
            with _Heartbeat(ctx.job_id, worker_id):
                result = handlers[ctx.job_type](ctx)
            if complete(ctx.job_id, worker_id, json.loads(json.dumps(result, default=str))):
                log.info("job %s succeeded", ctx.job_id)
        except Exception as exc:  # noqa: BLE001 - every failure is recorded on the job
            error = _error(getattr(exc, "code", "INTERNAL"), str(exc), retryable=not isinstance(exc, PermanentJobError))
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

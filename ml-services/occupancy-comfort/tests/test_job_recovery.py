"""The shared job worker (bm_common.jobs) against a real PostgreSQL: jobs of crashed workers are
recovered, healthy ones are not. Here because CI installs no Testcontainers for `common`."""

from __future__ import annotations

import logging
import threading
import time

import pytest

from bm_common import db, jobs

TYPE, OTHER = "test.recovery", "test.other"
STALE, FRESH = "interval '16 minutes'", "interval '14 minutes'"   # the limit is 15 minutes


@pytest.fixture()
def queue(env, monkeypatch):
    env.execute("DELETE FROM ops.job WHERE job_type LIKE 'test.%'")
    yield env
    env.execute("DELETE FROM ops.job WHERE job_type LIKE 'test.%'")


def crashed(admin, age: str = STALE, attempts: int = 1, job_type: str = TYPE, heartbeat: bool = True) -> str:
    """A job left RUNNING by a worker that has shown no sign of life for `age`."""
    return str(admin.execute(f"""
        INSERT INTO ops.job (id, job_type, status, attempts, max_attempts, locked_by, created_at, started_at, heartbeat_at)
        VALUES (gen_random_uuid(), %s, 'RUNNING', %s, 3, 'dead:1', now() - {age}, now() - {age},
                CASE WHEN %s THEN now() - {age} END) RETURNING id""", (job_type, attempts, heartbeat)).fetchone()[0])


def job(admin, job_id: str) -> dict:
    row = admin.execute("SELECT status, attempts, locked_by, error, result FROM ops.job WHERE id = %s", (job_id,)).fetchone()
    return dict(zip(("status", "attempts", "locked_by", "error", "result"), row))


def run(handler=lambda ctx: {"ok": True}, **kwargs) -> int:
    return jobs.run_worker({TYPE: handler}, once=True, **kwargs)


def heartbeat_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("job-heartbeat")]


# ---------------------------------------------------------------- which jobs are recovered
@pytest.mark.parametrize("heartbeat", [True, False], ids=["old heartbeat", "no heartbeat, old start"])
def test_a_stale_job_is_requeued_and_run_again(queue, heartbeat):
    job_id = crashed(queue, heartbeat=heartbeat)
    assert run() == 1
    done = job(queue, job_id)
    assert (done["status"], done["attempts"], done["result"], done["error"]) == ("SUCCEEDED", 2, {"ok": True}, None)


def test_requeued_means_queued_and_unlocked(queue):
    job_id = crashed(queue)
    assert jobs.recover([TYPE]) == [job_id]
    now = job(queue, job_id)
    assert (now["status"], now["locked_by"], now["attempts"]) == ("QUEUED", None, 1)
    assert "no sign of life" in now["error"]["detail"]


def test_a_stale_job_on_its_last_attempt_fails_for_good(queue):
    job_id, failed = crashed(queue, attempts=3), []
    assert run(on_final_failure=lambda ctx, error: failed.append((ctx.job_id, ctx.job_type, error))) == 0
    now = job(queue, job_id)
    assert now["status"] == "FAILED" and now["locked_by"] is None and "attempt 3 of 3" in now["error"]["detail"]
    assert failed == [(job_id, TYPE, now["error"])]
    assert queue.execute("SELECT finished_at IS NOT NULL FROM ops.job WHERE id = %s", (job_id,)).fetchone()[0]


def test_a_job_that_always_kills_its_worker_ends_after_max_attempts(queue):
    """Attempts are counted when a job is claimed, so a crash loop stops."""
    job_id = str(queue.execute("INSERT INTO ops.job (id, job_type) VALUES (gen_random_uuid(), %s) RETURNING id",
                               (TYPE,)).fetchone()[0])
    for attempt in (1, 2, 3):
        assert jobs.claim([TYPE], f"doomed:{attempt}")["attempts"] == attempt   # then the worker dies
        queue.execute(f"UPDATE ops.job SET heartbeat_at = now() - {STALE} WHERE id = %s", (job_id,))
        jobs.recover([TYPE])
    assert job(queue, job_id)["status"] == "FAILED" and jobs.claim([TYPE], "next") is None


def test_fresh_jobs_and_other_job_types_are_left_alone(queue):
    fresh, other = crashed(queue, age=FRESH), crashed(queue, job_type=OTHER)
    assert run() == 0 and jobs.recover([TYPE]) == []
    for job_id in (fresh, other):
        assert (job(queue, job_id)["status"], job(queue, job_id)["locked_by"]) == ("RUNNING", "dead:1")


def test_the_limit_is_configurable(queue, monkeypatch):
    from bm_common.settings import ServiceSettings, get_settings
    job_id = crashed(queue, age=FRESH)
    monkeypatch.setenv("BM_JOB_STALE_AFTER_SECONDS", "600")
    get_settings.cache_clear()
    assert jobs.recover([TYPE]) == [job_id]
    monkeypatch.setenv("BM_JOB_HEARTBEAT_SECONDS", "400")   # one late heartbeat would look like a crash
    with pytest.raises(ValueError, match="job_stale_after_seconds"):
        ServiceSettings()


# ---------------------------------------------------------------- two workers at once
def test_two_concurrent_recoveries_requeue_once(queue):
    ids = {crashed(queue) for _ in range(5)}
    barrier, found = threading.Barrier(2), []

    def recover():
        barrier.wait()
        found.extend(jobs.recover([TYPE]))

    threads = [threading.Thread(target=recover) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(found) == sorted(ids)   # each job once, whoever got it


def test_a_second_recovery_during_the_final_failure_does_nothing(queue):
    job_id, calls = crashed(queue, attempts=3), []

    def on_final_failure(ctx, error):
        calls.append(ctx.job_id)
        assert jobs.recover([TYPE], on_final_failure) == []   # another worker, at the worst moment

    assert jobs.recover([TYPE], on_final_failure) == [job_id]
    assert calls == [job_id] and job(queue, job_id)["status"] == "FAILED"


def test_a_broken_final_failure_handler_is_retried_and_blocks_nothing(queue):
    """The job is marked FAILED only after the handler ran, so a crash in between loses nothing."""
    broken, healthy = crashed(queue, attempts=3), crashed(queue, attempts=1)

    def boom(ctx, error):
        raise RuntimeError("database gone")

    assert jobs.recover([TYPE], boom) == [healthy]
    assert job(queue, broken)["status"] == "RUNNING" and job(queue, healthy)["status"] == "QUEUED"
    seen = []
    assert jobs.recover([TYPE], lambda ctx, error: seen.append(ctx.job_id)) == [broken]
    assert seen == [broken] and job(queue, broken)["status"] == "FAILED"


# ---------------------------------------------------------------- healthy long jobs
@pytest.fixture()
def fast_heartbeat(queue, monkeypatch):
    from bm_common.settings import get_settings
    monkeypatch.setenv("BM_JOB_HEARTBEAT_SECONDS", "0.1")
    monkeypatch.setenv("BM_JOB_STALE_AFTER_SECONDS", "1")
    get_settings.cache_clear()
    yield queue
    get_settings.cache_clear()


def enqueue() -> str:
    with db.connect() as conn:
        return jobs.enqueue(conn, TYPE, {})


def test_a_long_job_without_progress_reports_is_never_taken_for_dead(fast_heartbeat):
    """The trap: a deep-model fit may run for hours without reporting progress."""
    job_id, taken = enqueue(), []

    def handler(ctx):   # runs for twice the staleness limit and never calls ctx.progress
        end = time.monotonic() + 2
        while time.monotonic() < end:
            taken.extend(jobs.recover([TYPE]))
            time.sleep(0.1)
        return {}

    assert run(handler) == 1
    assert taken == [] and job(fast_heartbeat, job_id)["status"] == "SUCCEEDED"
    assert job(fast_heartbeat, job_id)["attempts"] == 1


@pytest.mark.parametrize("outcome", ["success", "exception", "interrupt"])
def test_the_heartbeat_stops_with_the_handler(fast_heartbeat, outcome):
    enqueue()
    during = []

    def handler(ctx):
        during.extend(heartbeat_threads())
        if outcome == "exception":
            raise jobs.PermanentJobError("no")
        if outcome == "interrupt":
            raise KeyboardInterrupt
        return {}

    if outcome == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            run(handler)
    else:
        assert run(handler) == 1
    assert len(during) == 1 and heartbeat_threads() == []


def test_a_failed_heartbeat_is_logged_and_does_not_stop_the_job(fast_heartbeat, monkeypatch, caplog):
    job_id, main, real = enqueue(), threading.current_thread(), db.connect

    def connect(*args, **kwargs):
        if threading.current_thread() is not main:
            raise OSError("connection refused")
        return real(*args, **kwargs)

    monkeypatch.setattr(db, "connect", connect)
    with caplog.at_level(logging.WARNING, logger="bm.jobs"):
        assert run(lambda ctx: time.sleep(0.4) or {}) == 1
    assert job(fast_heartbeat, job_id)["status"] == "SUCCEEDED"
    assert caplog.text.count("heartbeat failed") >= 2   # keeps trying


# ---------------------------------------------------------------- a worker wrongly presumed dead
def test_a_late_result_from_the_old_worker_changes_nothing(queue, caplog):
    job_id = crashed(queue)
    jobs.recover([TYPE])
    assert str(jobs.claim([TYPE], "new:2")["id"]) == job_id
    with caplog.at_level(logging.WARNING, logger="bm.jobs"):
        jobs.complete(job_id, "dead:1", {"from": "the old worker"})
    now = job(queue, job_id)
    assert (now["status"], now["locked_by"], now["result"]) == ("RUNNING", "new:2", None)
    assert job_id in caplog.text and "no longer" in caplog.text


def test_a_late_failure_from_the_old_worker_changes_nothing(queue, caplog):
    """The old worker is on its last attempt by its own count. It lost the job, so it must not run
    on_final_failure either: that would mark the dataset of the healthy new attempt FAILED."""
    failed = []

    def handler(ctx):   # meanwhile this worker is presumed dead and another one takes the job
        queue.execute("UPDATE ops.job SET locked_by = 'new:2' WHERE id = %s", (ctx.job_id,))
        raise jobs.PermanentJobError("late failure")

    job_id = enqueue()
    with caplog.at_level(logging.WARNING, logger="bm.jobs"):
        assert run(handler, on_final_failure=lambda ctx, error: failed.append(ctx.job_id)) == 1
    now = job(queue, job_id)
    assert (now["status"], now["locked_by"], now["error"]) == ("RUNNING", "new:2", None)
    assert failed == [] and "no longer" in caplog.text


def test_a_dropped_result_is_not_logged_as_success(queue, caplog):
    """The job was taken over while its handler ran: the first worker must not claim that it succeeded."""
    ids = []

    def handler(ctx):
        ids.append(ctx.job_id)
        queue.execute("UPDATE ops.job SET locked_by = 'other:1' WHERE id = %s", (ctx.job_id,))
        return {"from": "the first worker"}

    queue.execute("INSERT INTO ops.job (id, job_type) VALUES (gen_random_uuid(), %s)", (TYPE,))
    with caplog.at_level(logging.INFO, logger="bm.jobs"):
        assert run(handler) == 1
    text = caplog.text
    assert "its result was dropped" in text and f"job {ids[0]} succeeded" not in text
    assert job(queue, ids[0])["result"] is None
    queue.execute("UPDATE ops.job SET status = 'QUEUED', locked_by = NULL WHERE id = %s", (ids[0],))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bm.jobs"):
        run()
    assert f"job {ids[0]} succeeded" in caplog.text

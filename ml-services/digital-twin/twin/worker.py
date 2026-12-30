"""Job worker for twin.train, twin.evaluate, twin.scenario_batch and twin.validate.

    python -m twin.worker [--once | --drain]
"""

from __future__ import annotations

import argparse
import logging

from bm_common import jobs
from bm_common.jobs import JobContext, PermanentJobError
from bm_common.problems import ApiError
from twin import BATCH_JOB, EVALUATE_JOB, TRAIN_JOB, VALIDATE_JOB, scenario_service, training, validate


def handle_train(ctx: JobContext) -> dict:
    try:
        return training.train(ctx.payload, job_id=ctx.job_id, progress=ctx.progress)
    except ApiError as exc:  # bad request or missing data: retrying will not help
        raise PermanentJobError(exc.detail, exc.code) from exc


def handle_evaluate(ctx: JobContext) -> dict:
    try:
        return training.evaluate(ctx.payload.get("model_ids"), ctx.payload.get("split", "test"), progress=ctx.progress)
    except ApiError as exc:
        raise PermanentJobError(exc.detail, exc.code) from exc


def _refusals(run) -> dict:
    """Retrying helps only when another service or the database was away."""
    try:
        return run()
    except ApiError as exc:
        if exc.code == "DEPENDENCY_UNAVAILABLE":
            raise
        fields = "; ".join(f"{e['field']}: {e['message']}" for e in exc.errors[:5])
        raise PermanentJobError(f"{exc.detail} ({fields})" if fields else exc.detail, exc.code) from exc


def handle_batch(ctx: JobContext) -> dict:
    return _refusals(lambda: scenario_service.run_batch(ctx.payload["request"], ctx.payload.get("requested_by")))


def handle_validate(ctx: JobContext) -> dict:
    return _refusals(lambda: validate.run(ctx.payload, progress=ctx.progress))


HANDLERS = {TRAIN_JOB: handle_train, EVALUATE_JOB: handle_evaluate, BATCH_JOB: handle_batch, VALIDATE_JOB: handle_validate}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--drain", action="store_true")
    args = parser.parse_args()
    if args.drain:
        while jobs.run_worker(HANDLERS, once=True):
            pass
        return
    jobs.run_worker(HANDLERS, once=args.once)


if __name__ == "__main__":
    main()

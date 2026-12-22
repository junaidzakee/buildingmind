"""Job worker for forecasting.train and forecasting.evaluate.

    python -m forecasting.worker [--once | --drain]
"""

from __future__ import annotations

import argparse
import logging

from bm_common import jobs
from bm_common.jobs import JobContext, PermanentJobError
from bm_common.problems import ApiError
from forecasting import EVALUATE_JOB, TRAIN_JOB, deep, training


def handle_train(ctx: JobContext) -> dict:
    try:
        return training.train(ctx.payload, job_id=ctx.job_id, progress=ctx.progress)
    except ApiError as exc:  # bad request or missing data: retrying will not help
        raise PermanentJobError(exc.detail, exc.code) from exc
    except deep.HelperError as exc:  # deep-model failure (error, out of memory, timeout): same on retry
        raise PermanentJobError(str(exc), "INTERNAL") from exc


def handle_evaluate(ctx: JobContext) -> dict:
    try:
        return training.evaluate(ctx.payload["model_ids"], ctx.payload.get("split", "test"), progress=ctx.progress)
    except ApiError as exc:
        raise PermanentJobError(exc.detail, exc.code) from exc
    except deep.HelperError as exc:
        raise PermanentJobError(str(exc), "INTERNAL") from exc


HANDLERS = {TRAIN_JOB: handle_train, EVALUATE_JOB: handle_evaluate}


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

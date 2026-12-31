"""Job worker for optimization.sweep.

    python -m optimization.worker [--drain]
"""

from __future__ import annotations

import argparse
import logging

from bm_common import jobs
from bm_common.jobs import JobContext, PermanentJobError
from bm_common.problems import ApiError
from optimization import SWEEP_JOB, service


def handle_sweep(ctx: JobContext) -> dict:
    try:
        return service.sweep(ctx.payload, ctx.progress)
    except ApiError as exc:
        if exc.code == "DEPENDENCY_UNAVAILABLE":
            raise                   # worth another try
        raise PermanentJobError(exc.detail, exc.code) from exc


HANDLERS = {SWEEP_JOB: handle_sweep}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--drain", action="store_true")
    if parser.parse_args().drain:
        while jobs.run_worker(HANDLERS, once=True):
            pass
    else:
        jobs.run_worker(HANDLERS)


if __name__ == "__main__":
    main()

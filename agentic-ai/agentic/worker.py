"""Job worker for agentic-ai.experiment.

    python -m agentic.worker [--drain]
"""

from __future__ import annotations

import argparse
import logging

from agentic import EXPERIMENT_JOB
from agentic.evaluation.experiment import Experiment
from bm_common import jobs
from bm_common.jobs import JobContext, PermanentJobError
from bm_common.problems import ApiError


def handle_experiment(ctx: JobContext) -> dict:
    """Not retried by itself: a run can hold thousands of calls to a language model, billed or limited."""
    try:
        return Experiment(ctx.payload).run(ctx.progress)
    except ApiError as exc:
        raise PermanentJobError(exc.detail, exc.code) from exc


HANDLERS = {EXPERIMENT_JOB: handle_experiment}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--drain", action="store_true")
    if parser.parse_args().drain:
        while jobs.run_worker(HANDLERS, once=True):
            pass
    else:
        jobs.run_worker(HANDLERS)


if __name__ == "__main__":
    main()

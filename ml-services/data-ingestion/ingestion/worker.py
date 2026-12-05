"""Job worker: claims ingestion.run jobs queued by the backend (POST /api/v1/datasets/{id}/ingest).

    python -m ingestion.worker          # run until stopped
    python -m ingestion.worker --once   # run at most one job (scripts, tests)
"""

from __future__ import annotations

import argparse
import logging

from bm_common import db, jobs
from bm_common.jobs import JobContext, PermanentJobError
from ingestion import INGESTION_JOB, service, store

log = logging.getLogger("bm.ingestion.worker")


def handle(ctx: JobContext) -> dict:
    dataset_id = ctx.payload.get("dataset_id")
    if not dataset_id:
        raise PermanentJobError("payload has no dataset_id")
    return service.ingest(dataset_id, progress=ctx.progress)


def on_final_failure(ctx: JobContext, error: dict) -> None:
    dataset_id = ctx.payload.get("dataset_id")
    if dataset_id:
        with db.connect() as conn:
            store.mark_dataset(conn, dataset_id, "FAILED")
        log.error("dataset %s marked FAILED: %s", dataset_id, error.get("detail"))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="run at most one job")
    parser.add_argument("--drain", action="store_true", help="run jobs until the queue is empty, then exit")
    args = parser.parse_args()
    if args.drain:
        while jobs.run_worker({INGESTION_JOB: handle}, once=True, on_final_failure=on_final_failure):
            pass
        return
    jobs.run_worker({INGESTION_JOB: handle}, once=args.once, on_final_failure=on_final_failure)


if __name__ == "__main__":
    main()

"""Job worker for anomaly.train, anomaly.evaluate and anomaly.detect (windows over 7 days).

    python -m anomaly.worker [--once | --drain]
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter

import pandas as pd

from anomaly import DETECT_JOB, EVALUATE_JOB, TRAIN_JOB, detect, training
from bm_common import jobs
from bm_common.jobs import JobContext, PermanentJobError
from bm_common.problems import ApiError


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


def handle_detect(ctx: JobContext) -> dict:
    """Long windows run in 7-day chunks; the result lists event ids (fetch them with GET /v1/anomalies)."""
    try:
        payload = dict(ctx.payload)
        traceparent = payload.pop("traceparent", None)
        req = detect.check_request(payload)
        start, end = req["window"]["start"], req["window"]["end"]
        step = pd.Timedelta(days=detect.SYNC_DAYS)
        ids, counts, chunk = [], Counter(), start
        total = (end - start) / step
        while chunk < end:
            stop = min(chunk + step, end)
            evs = detect.detect({**req, "window": {"start": chunk, "end": stop}}, traceparent)["events"]
            ids += [e["id"] for e in evs]
            counts.update(e["anomaly_type"] for e in evs)
            chunk = stop
            ctx.progress(min(0.99, ((chunk - start) / step) / total), f"detected up to {detect._iso(chunk)}")
        return {"events": len(ids), "event_ids": ids[:1000], "by_type": dict(counts)}
    except ApiError as exc:
        raise PermanentJobError(exc.detail, exc.code) from exc


HANDLERS = {TRAIN_JOB: handle_train, EVALUATE_JOB: handle_evaluate, DETECT_JOB: handle_detect}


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

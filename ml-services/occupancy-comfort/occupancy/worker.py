"""Job worker for occupancy.train and occupancy.evaluate.

    python -m occupancy.worker [--once | --drain]
"""

from __future__ import annotations

import argparse
import logging

from bm_common import db, jobs, registry
from bm_common.jobs import JobContext, PermanentJobError
from bm_common.problems import ApiError
from occupancy import EVALUATE_JOB, SERVICE, TRAIN_JOB, comfort_forecast, comfort_model, deep, scoring_guard, training


def handle_train(ctx: JobContext) -> dict:
    try:
        return training.train(ctx.payload, job_id=ctx.job_id, progress=ctx.progress)
    except ApiError as exc:  # bad request or missing data: retrying will not help
        raise PermanentJobError(exc.detail, exc.code) from exc
    except deep.HelperError as exc:  # the same request would fail again
        raise PermanentJobError(str(exc), "INTERNAL") from exc


def handle_evaluate(ctx: JobContext) -> dict:
    """Occupancy models are scored on the building's split; comfort-forecast models too;
    comfort-class models on the survey buildings of the same split name."""
    try:
        split = training.check_evaluate(ctx.payload.get("model_ids"), ctx.payload.get("split", scoring_guard.DEFAULT_SPLIT))
        with db.connect() as conn:
            scoring_guard.check(conn, ctx.payload["model_ids"], split)   # before any of them is scored
        occupancy_ids, results = [], []
        for model_id in ctx.payload["model_ids"]:
            with db.connect() as conn:
                kind = (registry.get(conn, SERVICE, model_id)["metrics"] or {}).get("kind")
            if kind == comfort_model.KIND:
                results.append({"model_id": model_id, "split": split, "metrics": comfort_model.evaluate(model_id, split)})
            elif kind == comfort_forecast.KIND:
                results.append({"model_id": model_id, "split": split, "metrics": comfort_forecast.evaluate(model_id, split)})
            else:
                occupancy_ids.append(model_id)
        if occupancy_ids:
            results += training.evaluate(occupancy_ids, split, progress=ctx.progress)["results"]
        return {"results": results}
    except ApiError as exc:
        raise PermanentJobError(exc.detail, exc.code) from exc
    except deep.HelperError as exc:  # the same request would fail again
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

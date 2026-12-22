"""The specification's S1 experiment: does context improve forecasting?

    python -m forecasting.experiments ablation --building b-solace --target electric_power_gross \
        --algorithms linear random_forest xgboost

The deep models are run the same way: --algorithms lstm gru cnn_lstm transformer.

Trains every (algorithm, context set) pair on the train split, scores it on validation and
test, and stores everything in ml.model (metrics prefixed val_ / test_). Prints a one-line
summary per model; full results stay in the database (reports only on request).
"""

from __future__ import annotations

import argparse
import logging

from bm_common import db
from forecasting import CONTEXT_SETS, HORIZONS, registry, training

log = logging.getLogger("bm.forecasting.experiments")


def ablation(building_id: str, target: str, algorithms: list[str], horizons: list[int],
             context_sets: list[str]) -> list[dict]:
    results = []
    for algorithm in algorithms:
        for context in context_sets:
            payload = {"building_id": building_id, "algorithm": algorithm,
                       "config": {"target": target, "context_set": context, "horizons": horizons}}
            model = training.train(payload)
            training.evaluate([model["model_id"]], "test")
            with db.connect() as conn:
                row = registry.summary(registry.get(conn, model["model_id"]))
            results.append(row)
            m = row["metrics"]
            log.info("%-14s %-25s val MAE h15=%.4f h1440=%.4f | test MAE h15=%.4f h1440=%.4f (%ss)",
                     algorithm, context, m.get("val_h15_mae", float("nan")), m.get("val_h1440_mae", float("nan")),
                     m.get("test_h15_mae", float("nan")), m.get("test_h1440_mae", float("nan")), m.get("train_seconds"))
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ablation")
    a.add_argument("--building", required=True)
    a.add_argument("--target", default="electric_power_total")
    a.add_argument("--algorithms", nargs="+", default=["linear", "random_forest", "xgboost"])
    a.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    a.add_argument("--contexts", nargs="+", default=list(CONTEXT_SETS))
    args = parser.parse_args()
    ablation(args.building, args.target, args.algorithms, args.horizons, args.contexts)


if __name__ == "__main__":
    main()

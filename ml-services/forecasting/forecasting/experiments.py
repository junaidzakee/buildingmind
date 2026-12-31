"""The specification's S1 experiment: does context improve forecasting?

    python -m forecasting.experiments ablation --building b-solace --target electric_power_gross \
        --algorithms linear random_forest xgboost

The deep models are run the same way: --algorithms lstm gru cnn_lstm transformer.

Rolling-origin evaluation with several seeds and a significance test (forecasting/backtest.py;
never reads the test year):

    python -m forecasting.experiments backtest --building b-umar --target electric_power_total

Trains every (algorithm, context set) pair on the train split, scores it on validation and
test, and stores everything in ml.model (metrics prefixed val_ / test_). Prints a one-line
summary per model; full results stay in the database (reports only on request).
"""

from __future__ import annotations

import argparse
import logging

from bm_common import db
from forecasting import ABLATION_CONTEXTS, HORIZONS, algorithms, backtest, compare, ensemble, registry, training

log = logging.getLogger("bm.forecasting.experiments")


def ablation(building_id: str, target: str, algorithms: list[str], horizons: list[int],
             context_sets: list[str], test: bool = True) -> list[dict]:
    results = []
    for algorithm in algorithms:
        for context in context_sets:
            payload = {"building_id": building_id, "algorithm": algorithm,
                       "config": {"target": target, "context_set": context, "horizons": horizons}}
            model = training.train(payload)
            if test:
                training.evaluate([model["model_id"]], "test")
            with db.connect() as conn:
                row = registry.summary(registry.get(conn, model["model_id"]))
            results.append(row)
            m = row["metrics"]
            log.info("%-14s %-25s val MAE h15=%.4f h1440=%.4f | test MAE h15=%.4f h1440=%.4f (%ss)",
                     algorithm, context, m.get("val_h15_mae", float("nan")), m.get("val_h1440_mae", float("nan")),
                     m.get("test_h15_mae", float("nan")), m.get("test_h1440_mae", float("nan")), m.get("train_seconds"))
    return results


def flag_nonnegative(building_id: str, target: str) -> bool:
    """Sets metrics.target_nonnegative on the building's existing models for the target, from the
    training split only (models trained since service 0.4.0 record it themselves)."""
    from forecasting.data import LOOKBACK, building_info, load_frame, window
    with db.connect() as conn:
        info = building_info(conn, building_id, target)
        start, end = window(info.split, "train")
        frame = load_frame(conn, building_id, (start - LOOKBACK).to_pydatetime(), end.to_pydatetime())
        flag = training.nonnegative(frame, target, start, end)
        n = conn.execute("""UPDATE ml.model SET metrics = metrics || jsonb_build_object('target_nonnegative', %s::boolean)
                             WHERE module = 'forecasting' AND building_id = %s AND metrics ->> 'target' = %s""",
                         (flag, building_id, target)).rowcount
    log.info("%s %s: target_nonnegative=%s on %d models", building_id, target, flag, n)
    return flag


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ablation")
    a.add_argument("--building", required=True)
    a.add_argument("--target", default="electric_power_total")
    a.add_argument("--algorithms", nargs="+", default=["linear", "random_forest", "xgboost"])
    a.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    a.add_argument("--contexts", nargs="+", default=list(ABLATION_CONTEXTS))
    a.add_argument("--no-test", action="store_true", help="validation only; the test year is not read")
    e = sub.add_parser("ensemble")
    e.add_argument("--building", required=True)
    e.add_argument("--target", default="electric_power_total")
    e.add_argument("--context", default="ENERGY_WEATHER")
    f = sub.add_parser("flag-nonnegative")
    f.add_argument("--building", required=True)
    f.add_argument("--target", default="electric_power_total")
    b = sub.add_parser("backtest")
    b.add_argument("--building", required=True)
    b.add_argument("--target", default="electric_power_total")
    b.add_argument("--context", default="ENERGY_WEATHER")
    b.add_argument("--algorithms", nargs="+", default=list(algorithms.ALGORITHMS))
    b.add_argument("--horizons", nargs="+", type=int, default=list(backtest.HORIZONS))
    b.add_argument("--folds", type=int, default=backtest.FOLDS)
    b.add_argument("--seeds", nargs="+", type=int, default=list(backtest.SEEDS))
    c = sub.add_parser("compare")
    c.add_argument("--building", required=True)
    c.add_argument("--target", default="electric_power_total")
    c.add_argument("--base", default="ENERGY_WEATHER_KNOWN")
    c.add_argument("--context", default="ENERGY_WEATHER_KNOWN_HVAC")
    args = parser.parse_args()
    if args.cmd == "compare":
        compare.run(args.building, args.target, args.base, args.context)
        return
    if args.cmd == "ensemble":
        model = ensemble.build(args.building, args.target, args.context)
        training.evaluate([model["model_id"]], "test")   # scored once on test, after selection on validation
        return
    if args.cmd == "flag-nonnegative":
        flag_nonnegative(args.building, args.target)
        return
    if args.cmd == "backtest":
        backtest.run(args.building, args.target, args.context, args.algorithms, tuple(args.horizons), args.folds,
                     tuple(args.seeds))
        return
    ablation(args.building, args.target, args.algorithms, args.horizons, args.contexts, test=not args.no_test)


if __name__ == "__main__":
    main()

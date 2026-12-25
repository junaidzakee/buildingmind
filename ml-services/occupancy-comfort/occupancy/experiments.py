"""Experiments on real data.

    python -m occupancy.experiments occupancy --building b-robod [--algorithms ...] [--feature-sets ...]
        [--count-methods ...]
    python -m occupancy.experiments comfort [--algorithms ...]
    python -m occupancy.experiments backtest --building b-solace --chosen A:F --classical A:F --deep A:F
    python -m occupancy.experiments days --building b-robod --models MODEL_ID [MODEL_ID ...]
    python -m occupancy.experiments comfort-forecast --building b-solace --occupancy-model ID [--register A:F]
    python -m occupancy.experiments comfort-backtest --building b-solace --occupancy-model ID --chosen A:F
    python -m occupancy.experiments {occupancy|comfort} --final-test MODEL_ID

`occupancy` trains every (algorithm, feature set, count method) combination on the train split and
scores it on validation. `backtest` and `days` ask whether differences between models are larger
than noise (backtest.py; A:F is algorithm:FEATURE_SET). `comfort` trains the learned comfort class on ASHRAE DB II training buildings and
scores it on validation buildings. None of them reads the test period or the test buildings.
Models are chosen on validation only; each finally chosen model is then scored on test once
(docs/research/S2_OCCUPANCY_COMFORT.md, section 8), which needs `--final-test` and that model's
id. This script does not activate.
"""

from __future__ import annotations

import argparse
import logging

from bm_common import db, registry
from bm_common.problems import ApiError
from occupancy import FEATURE_SETS, HOLIDAY_SETS, HORIZONS, SERVICE, TEMPERATURE_SETS, backtest, comfort_experiments, comfort_forecast, comfort_model, scoring_guard, training
from occupancy.algorithms import ALGORITHMS, COUNT_METHODS, count_methods

log = logging.getLogger("bm.occupancy.experiments")


def occupancy(args) -> None:
    for algorithm in args.algorithms:
        for method in args.count_methods or [None]:
            if method is not None and method not in count_methods(algorithm):
                log.info("%s: count method %s skipped, not supported", algorithm, method)
                continue
            for fset in args.feature_sets:
                config = {"feature_set": fset, "horizons": args.horizons} | ({"count_method": method} if method else {})
                try:
                    model = training.train({"building_id": args.building, "algorithm": algorithm, "config": config})
                except ApiError as exc:
                    if exc.code != "CAPABILITY_MISSING":
                        raise
                    log.info("%s %s skipped: %s", algorithm, fset, exc.detail)
                    continue
                _report(model, args.horizons)


def _report(model: dict, horizons: list[int]) -> None:
    m = model["metrics"]
    log.info("%s %s %s (%s s), validation:", model["algorithm"], model["feature_set"], model["model_id"], m.get("train_seconds"))
    for h in horizons:
        def row(kind: str, metric: str, h: int = h) -> str:
            names = {"model": kind, **{b: f"{b}_{kind}" for b in ("persistence", "yesterday", "profile")}}
            return ", ".join(f"{n} {_r(m.get(f'val_h{h}_{k}_{metric}'))}" for n, k in names.items())
        log.info("  h=%s Brier: %s", h, row("presence", "brier"))
        if f"val_h{h}_count_mae" in m:
            log.info("  h=%s count MAE: %s", h, row("count", "mae"))


def comfort(args) -> None:
    for algorithm in args.algorithms:
        model = comfort_model.train(algorithm)
        m = model["metrics"]
        log.info("%-13s val macro-F1 model %s vs PMV %s  %s", algorithm, _r(m.get("val_model_macro_f1")),
                 _r(m.get("val_pmv_macro_f1")), model["model_id"])


def _candidate(text: str) -> tuple[str, str]:
    algorithm, _, fset = text.partition(":")
    if algorithm not in ALGORITHMS or fset not in FEATURE_SETS:
        raise argparse.ArgumentTypeError(f"expected algorithm:FEATURE_SET, got {text}")
    return algorithm, fset


def run_backtest(args) -> None:
    out = backtest.run(args.building, backtest.plan(args.chosen, args.classical, args.deep, tuple(args.new_feature_sets)))
    log.info("origins %s", out["origins"])
    for h, part in out["horizons"].items():
        for model, s in part["models"].items():
            log.info("h=%s %s Brier %.5f (seed sd %.5f)", h, model, s["brier"], s.get("seed_sd", 0.0))
    for c in out["comparisons"]:
        log.info("%s h=%s %s against %s: %+.5f, DM %.2f, p %.4g, Holm %.4g, %s days",
                 *(c[k] for k in ("question", "horizon", "a", "b", "difference", "dm", "p", "p_holm", "days")))
    log.info("%s s, stored in %s", out["seconds"], out["artefact"])


def run_days(args) -> None:
    for r in backtest.compare_days(args.building, args.models):
        log.info("h=%s %s against %s: %+.4f [%+.4f, %+.4f], %s days",
                 *(r[k] for k in ("horizon", "a", "b", "difference", "low", "high", "days")))


def _comfort_candidate(text: str) -> tuple[str, str]:
    algorithm, _, fset = text.partition(":")
    if algorithm not in comfort_forecast.ALGORITHMS or fset not in comfort_forecast.FEATURE_SETS:
        raise argparse.ArgumentTypeError(f"expected algorithm:FEATURE_SET, got {text}")
    return algorithm, fset


def final_test(kind: str, model_id: str) -> None:
    """Scores one registered model on test; refused when it already has test results."""
    with db.connect() as conn:
        if (registry.get(conn, SERVICE, model_id)["metrics"] or {}).get("kind") != kind:
            raise SystemExit(f"model {model_id} is not a model of kind '{kind}'")
        try:
            scoring_guard.check(conn, [model_id], "test")
        except ApiError as exc:
            raise SystemExit(exc.detail) from None
    log.warning("scoring model %s on the TEST data", model_id)
    if kind == comfort_model.KIND:
        comfort_model.evaluate(model_id, "test")
    else:
        training.evaluate([model_id], "test")
    log.info("test metrics stored on model %s", model_id)


def _r(v):
    return None if v is None else round(v, 4)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    o, c = sub.add_parser("occupancy"), sub.add_parser("comfort")
    for p in (o, c):
        p.add_argument("--final-test", metavar="MODEL_ID",
                       help="score this one chosen model on the test data, once; trains nothing, no other option allowed")
    o.add_argument("--building")
    o.add_argument("--algorithms", nargs="+")
    o.add_argument("--feature-sets", nargs="+")
    o.add_argument("--count-methods", nargs="+", choices=COUNT_METHODS)
    o.add_argument("--horizons", nargs="+", type=int)
    c.add_argument("--algorithms", nargs="+")
    b, d = sub.add_parser("backtest"), sub.add_parser("days")
    for p in (b, d):
        p.add_argument("--building", required=True)
    for option in ("--chosen", "--classical", "--deep"):
        b.add_argument(option, type=_candidate, required=True, metavar="ALGORITHM:FEATURE_SET")
    b.add_argument("--new-feature-sets", nargs="+", choices=FEATURE_SETS,
                   default=[f for f in FEATURE_SETS if f in {*HOLIDAY_SETS, *TEMPERATURE_SETS}])
    d.add_argument("--models", nargs="+", required=True, metavar="MODEL_ID")
    g, r = sub.add_parser("comfort-forecast"), sub.add_parser("comfort-backtest")
    for p in (g, r):
        p.add_argument("--building", required=True)
        p.add_argument("--occupancy-model", required=p is r, metavar="MODEL_ID", help="whose presence forecasts are the predicted input")
    r.add_argument("--chosen", type=_comfort_candidate, required=True, metavar="ALGORITHM:FEATURE_SET")
    g.add_argument("--register", type=_comfort_candidate, metavar="ALGORITHM:FEATURE_SET",
                   help="train and register this one model (READY) instead of running the grid")
    args = a.parse_args()
    if args.cmd == "comfort-backtest":
        return comfort_experiments.report_backtest(comfort_experiments.run_backtest(args.building, args.occupancy_model, args.chosen))
    if args.cmd == "comfort-forecast":
        if args.register is None:
            return comfort_experiments.report_grid(comfort_experiments.grid(args.building, args.occupancy_model))
        algorithm, fset = args.register
        config = {"feature_set": fset} | ({"occupancy_model_id": args.occupancy_model} if fset == comfort_forecast.PREDICTED else {})
        model = comfort_forecast.train({"building_id": args.building, "algorithm": algorithm, "config": config})
        return log.info("registered %s: mean PMV error %.5f, persistence %.5f", model["model_id"],
                        model["metrics"]["val_model_mean_pmv_mae"], model["metrics"]["val_persistence_mean_pmv_mae"])
    if args.cmd in ("backtest", "days"):
        return run_backtest(args) if args.cmd == "backtest" else run_days(args)
    if args.final_test is not None:
        if [k for k, v in vars(args).items() if k not in ("cmd", "final_test") and v is not None]:
            a.error("--final-test takes one model id and no other option")
        return final_test("occupancy" if args.cmd == "occupancy" else comfort_model.KIND, args.final_test)
    if args.cmd == "comfort":
        args.algorithms = args.algorithms or list(comfort_model.ALGORITHMS)
        return comfort(args)
    if args.building is None:
        a.error("--building is required")
    args.algorithms = args.algorithms or list(ALGORITHMS)
    args.feature_sets = args.feature_sets or list(FEATURE_SETS)
    args.horizons = args.horizons or list(HORIZONS)
    occupancy(args)


if __name__ == "__main__":
    main()

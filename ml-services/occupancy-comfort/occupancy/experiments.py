"""Experiments on real data.

    python -m occupancy.experiments occupancy --building b-robod [--algorithms ...] [--feature-sets ...]
    python -m occupancy.experiments comfort [--algorithms ...]
    python -m occupancy.experiments {occupancy|comfort} --final-test MODEL_ID

`occupancy` trains every (algorithm, feature set) pair on the train split and scores it on
validation. `comfort` trains the learned comfort class on ASHRAE DB II training buildings and
scores it on validation buildings. Neither reads the test period or the test buildings.
Models are chosen on validation only; each finally chosen model is then scored on test once
(docs/research/S2_OCCUPANCY_COMFORT.md, section 8), which needs `--final-test` and that model's
id. This script does not activate.
"""

from __future__ import annotations

import argparse
import logging

from bm_common import db, registry
from occupancy import FEATURE_SETS, HORIZONS, SERVICE, comfort_model, training
from occupancy.algorithms import ALGORITHMS

log = logging.getLogger("bm.occupancy.experiments")


def occupancy(args) -> None:
    for algorithm in args.algorithms:
        for fset in args.feature_sets:
            model = training.train({"building_id": args.building, "algorithm": algorithm,
                                    "config": {"feature_set": fset, "horizons": args.horizons}})
            m = model["metrics"]
            log.info("%-13s %-13s val Brier h15=%s h60=%s | val count MAE h15=%s | %s s  %s", algorithm, fset,
                     _r(m.get("val_h15_presence_brier")), _r(m.get("val_h60_presence_brier")),
                     _r(m.get("val_h15_count_mae")), m.get("train_seconds"), model["model_id"])


def comfort(args) -> None:
    for algorithm in args.algorithms:
        model = comfort_model.train(algorithm)
        m = model["metrics"]
        log.info("%-13s val macro-F1 model %s vs PMV %s  %s", algorithm, _r(m.get("val_model_macro_f1")),
                 _r(m.get("val_pmv_macro_f1")), model["model_id"])


def final_test(kind: str, model_id: str) -> None:
    """Scores one registered model on test; refused when it already has test results."""
    with db.connect() as conn:
        metrics = registry.get(conn, SERVICE, model_id)["metrics"] or {}
    if metrics.get("kind") != kind:
        raise SystemExit(f"model {model_id} is not a model of kind '{kind}'")
    if any(k.startswith("test_") for k in metrics):
        raise SystemExit(f"model {model_id} was already scored on test; a model is scored on test once")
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
    o.add_argument("--horizons", nargs="+", type=int)
    c.add_argument("--algorithms", nargs="+")
    args = a.parse_args()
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

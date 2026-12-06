"""Experiments on real data.

    python -m occupancy.experiments occupancy --building b-robod [--algorithms ...] [--feature-sets ...]
    python -m occupancy.experiments comfort [--algorithms ...]

`occupancy` trains every (algorithm, feature set) pair on the train split, scores it on
validation, then on test. `comfort` trains the learned comfort class on ASHRAE DB II training
buildings, scores it on validation buildings, then on test buildings. Model choice is made on
validation only (see docs/research/S2_OCCUPANCY_COMFORT.md); this script does not activate.
"""

from __future__ import annotations

import argparse
import logging

from occupancy import FEATURE_SETS, HORIZONS, comfort_model, training
from occupancy.algorithms import ALGORITHMS

log = logging.getLogger("bm.occupancy.experiments")


def occupancy(args) -> None:
    for algorithm in args.algorithms:
        for fset in args.feature_sets:
            model = training.train({"building_id": args.building, "algorithm": algorithm,
                                    "config": {"feature_set": fset, "horizons": args.horizons}})
            training.evaluate([model["model_id"]], "test")
            m = model["metrics"]
            log.info("%-13s %-13s val Brier h15=%s h60=%s | val count MAE h15=%s | %s s  %s", algorithm, fset,
                     _r(m.get("val_h15_presence_brier")), _r(m.get("val_h60_presence_brier")),
                     _r(m.get("val_h15_count_mae")), m.get("train_seconds"), model["model_id"])


def comfort(args) -> None:
    for algorithm in args.algorithms:
        model = comfort_model.train(algorithm)
        test = comfort_model.evaluate(model["model_id"], "test")
        m = model["metrics"]
        log.info("%-13s val macro-F1 model %s vs PMV %s | test model %s vs PMV %s  %s", algorithm,
                 _r(m.get("val_model_macro_f1")), _r(m.get("val_pmv_macro_f1")), _r(test.get("test_model_macro_f1")),
                 _r(test.get("test_pmv_macro_f1")), model["model_id"])


def _r(v):
    return None if v is None else round(v, 4)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("occupancy")
    o.add_argument("--building", required=True)
    o.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS))
    o.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS))
    o.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    c = sub.add_parser("comfort")
    c.add_argument("--algorithms", nargs="+", default=list(comfort_model.ALGORITHMS))
    args = a.parse_args()
    occupancy(args) if args.cmd == "occupancy" else comfort(args)


if __name__ == "__main__":
    main()

"""Experiments on real data.

    python -m anomaly.experiments building --building b-dfab [--algorithms ...] [--feature-sets context energy]
    python -m anomaly.experiments agreement --building b-dfab
    python -m anomaly.experiments context --building b-robod
    python -m anomaly.experiments lbnl [--algorithms ...]
    python -m anomaly.experiments figures

`building` trains every (detector, feature set) pair on the building's train split, sets its
threshold on validation and then scores test once. The buildings have no anomaly labels: the
metrics are alarm rates, events, waste estimates and baseline error, never precision or recall.
`agreement` measures how often detectors flag the same test steps (Jaccard), using the newest
model of each pair. `context` measures on validation what weather and occupancy add to the expected load
(baseline error with and without each) and how the expected load moves with the number of people; it is
stored with the newest context-aware autoencoder. `lbnl` runs the labelled benchmark (anomaly.benchmark): fit on fault-free
weeks, select on validation weeks, then score test weeks once. `figures` draws from stored
metrics only. Nothing here activates a model.
"""

from __future__ import annotations

import argparse
import itertools
import logging
from typing import Any

import numpy as np
from psycopg.types.json import Jsonb

from anomaly import DETECTORS, SERVICE, benchmark, training
from anomaly.data import LOOKBACK, building_info, layout, load_scopes, window
from anomaly.features import OCCUPANCY, SCHEDULE, WEATHER, calendar, fit_baseline
from bm_common import db, registry

log = logging.getLogger("bm.anomaly.experiments")
FEATURE_SETS = {"context": True, "energy": False}


def _r(v):
    return None if v is None else round(v, 4)


def building(args) -> None:
    for algorithm in args.algorithms:
        for name in args.feature_sets:
            model = training.train({"building_id": args.building, "algorithm": algorithm,
                                    "config": {"context_aware": FEATURE_SETS[name]}})
            test = training.evaluate([model["model_id"]], "test")["results"][0]["metrics"]
            m = model["metrics"]
            log.info("%-17s %-8s val alarms %s | test alarms %s events %s waste %s kWh | baseline val MAE %s | %s s  %s",
                     algorithm, name, _r(m.get("val_alarm_rate")), _r(test.get("test_alarm_rate")),
                     test.get("test_events"), _r(test.get("test_wasted_kwh")),
                     _r(m.get("building_baseline_val_mae_kw")), m.get("train_seconds"), model["model_id"])


def newest(conn, building_id: str | None, kind: str) -> list[dict[str, Any]]:
    """Newest READY or ACTIVE model per (algorithm, feature set)."""
    rows = conn.execute(f"""SELECT DISTINCT ON (algorithm, feature_set) {registry.COLUMNS} FROM ml.model
                            WHERE module = %s AND building_id IS NOT DISTINCT FROM %s AND metrics ->> 'kind' = %s
                              AND status IN ('READY', 'ACTIVE')
                            ORDER BY algorithm, feature_set, trained_at DESC""", (SERVICE, building_id, kind)).fetchall()
    return list(rows)


def agreement(args) -> None:
    with db.connect() as conn:
        models = newest(conn, args.building, training.KIND)
        info = building_info(conn, args.building)
        start, end = window(info.split, "test")
    flags: dict[str, np.ndarray] = {}
    for row in models:
        bundle = registry.load(row)
        with db.connect() as conn:
            scopes = {s.scope_id: s for s in load_scopes(conn, info, start - LOOKBACK, end, fixed=layout(bundle))}
        parts = []
        for scope_id in sorted(bundle["scopes"]):
            if scope_id not in scopes:
                continue
            scope = scopes[scope_id]
            result = training.run_scope(bundle["scopes"][scope_id], scope, bundle["spec"]["algorithm"])
            inside = training.mask(scope.frame.index, start, end)
            parts.append(result["flags"][inside] & np.isfinite(result["scores"][inside]))
        flags[row["model_id"]] = np.concatenate(parts) if parts else np.zeros(0, bool)
    label = {r["model_id"]: f"{r['algorithm']}/{r['feature_set']}" for r in models}
    pairs: dict[str, dict[str, float | None]] = {m: {} for m in flags}
    for a, b in itertools.combinations(flags, 2):
        if len(flags[a]) != len(flags[b]):
            continue
        union = int((flags[a] | flags[b]).sum())
        j = float((flags[a] & flags[b]).sum() / union) if union else None
        pairs[a][label[b]] = j
        pairs[b][label[a]] = j
        log.info("%-40s %-40s Jaccard %s", label[a], label[b], _r(j))
    with db.connect() as conn:
        for m, others in pairs.items():
            vals = [v for v in others.values() if v is not None]
            conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s",
                         (Jsonb({"test_agreement": others, "test_agreement_mean_jaccard": float(np.mean(vals)) if vals else None}), m))


def context(args) -> None:
    with db.connect() as conn:
        info = building_info(conn, args.building)
        tr, va = window(info.split, "train"), window(info.split, "validation")
        scopes = load_scopes(conn, info, tr[0] - LOOKBACK, va[1])
        model = next((m for m in newest(conn, args.building, training.KIND)
                      if m["algorithm"] == "autoencoder" and m["feature_set"] == "CONTEXT"), None)
    if model is None:
        raise SystemExit("train the context-aware autoencoder first")
    out: dict[str, Any] = {}
    for scope in scopes:
        f = scope.frame
        known = f["load"].notna().to_numpy()
        train, val = training.mask(f.index, *tr) & known, training.mask(f.index, *va) & known
        cal = calendar(f.index, info.timezone)
        groups = {n: [c for c in g if c in f and f.loc[train, c].notna().any()]
                  for n, g in (("weather", WEATHER), ("occupancy", OCCUPANCY), ("schedule", SCHEDULE))}
        result: dict[str, Any] = {"occupancy_source": scope.occupancy_source}
        for name, used in (("time", ()), ("time_weather", ("weather",)), ("time_occupancy", ("occupancy",)),
                           ("all", ("weather", "occupancy", "schedule"))):
            B = f[[c for g in used for c in groups[g]]].join(cal)
            fitted = fit_baseline(B[train], "load", f.loc[train, "load"])
            result[f"mae_kw_{name}"] = float(np.abs(fitted.predict(B[val].to_numpy(dtype=float)) - f.loc[val, "load"]).mean())
        if scope.occupancy_source == "MEASURED_COUNT":   # expected load for 0 .. many people, else as observed
            people = f.loc[train, "occupancy_count"]
            result["expected_kw_by_people"] = {}
            for n in [0, *sorted({int(v) for v in np.nanquantile(people[people > 0], [0.25, 0.5, 0.9])})]:
                changed = B[val].assign(occupancy_count=float(n))
                if "occupied" in changed:
                    changed["occupied"] = float(n > 0)
                result["expected_kw_by_people"][str(n)] = float(fitted.predict(changed.to_numpy(dtype=float)).mean())
        out[scope.scope_id] = result
        log.info("%s %s", scope.scope_id, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in result.items()})
    with db.connect() as conn:
        conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s",
                     (Jsonb({"val_context_ablation": out}), model["model_id"]))


def lbnl(args) -> None:
    saved = benchmark.train_all(args.algorithms)
    ranked = sorted(saved, key=lambda m: -(m["metrics"].get("val_mean_run_auc") or 0))
    for m in ranked:
        log.info("%-17s %-16s val mean run AUC %s  false alarms %s  %s", m["algorithm"], m["feature_set"],
                 _r(m["metrics"].get("val_mean_run_auc")), _r(m["metrics"].get("val_false_alarm_rate")), m["model_id"])
    best = next(m for m in ranked if m["feature_set"] in benchmark.SERVED)   # ablation arms are never candidates
    with db.connect() as conn:   # recorded before test is scored
        conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s",
                     (Jsonb({"selected_on_validation": True}), best["model_id"]))
    log.info("selected on validation: %s %s", best["algorithm"], best["feature_set"])
    for r in benchmark.test([m["model_id"] for m in saved]):
        log.info("%-17s %-16s TEST mean run AUC %s  false alarms %s  day detection %s", r["algorithm"],
                 r["feature_set"], _r(r["metrics"].get("test_mean_run_auc")), _r(r["metrics"].get("test_false_alarm_rate")),
                 _r(r["metrics"].get("test_mean_day_detection_rate")))


def figures(args) -> None:
    from anomaly import figures as fig
    for path in fig.draw_all(args.out):
        log.info("wrote %s", path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("building")
    b.add_argument("--building", required=True)
    b.add_argument("--algorithms", nargs="+", default=list(DETECTORS), choices=DETECTORS)
    b.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS), choices=list(FEATURE_SETS))
    g = sub.add_parser("agreement")
    g.add_argument("--building", required=True)
    c = sub.add_parser("context")
    c.add_argument("--building", required=True)
    lb = sub.add_parser("lbnl")
    lb.add_argument("--algorithms", nargs="+", default=list(DETECTORS), choices=DETECTORS)
    f = sub.add_parser("figures")
    f.add_argument("--out", default="docs/research/figures/s3")
    args = a.parse_args()
    {"building": building, "agreement": agreement, "context": context, "lbnl": lbnl, "figures": figures}[args.cmd](args)


if __name__ == "__main__":
    main()

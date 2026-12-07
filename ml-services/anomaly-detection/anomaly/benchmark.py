"""Labelled benchmark on the LBNL fan-coil-unit fault dataset (lbnl-fdd-fcu).

This is the only labelled anomaly data available. It is a simulation (EnergyPlus/Modelica, one
fan-coil unit, weather year 2018, 15-min): one fault-free run and 48 runs, each with one
injected fault for the whole year. Labels are per run: every row of a fault run is "faulty",
although many faults have no visible effect at many times (a heating-valve leak in summer).
Results here measure detection of HVAC faults in a simulated unit; they are not evidence of
accuracy on the real NEST or ROBOD buildings, which have no labels.

Protocol
- Split by ISO week number mod 5 (weeks 0-2 train, 3 validation, 4 test), with a 4-h purge at
  every fold change so lag and rolling features do not leak across folds. All runs share the
  same simulated calendar and weather, so the same weeks are used for every run.
- Fitted on fault-free training weeks only (one-class setting, no fault labels in training).
- Alarm threshold: (1 - alarm_rate) quantile of fault-free validation scores.
- Model selection: mean per-run ROC AUC on validation weeks (each fault run against the
  fault-free run). Test weeks are scored once, after selection, for every candidate.

Signals (canonical names): load = heating + cooling thermal power of the coil, computed from water
flow and temperatures (kW = flow m3/s x 1000 kg/m3 x 4.186 kJ/kgK x dT K); weather (outdoor
temperature, humidity); schedule (setpoints, equipment mode); HVAC state (zone, supply and mixed
air temperatures, valves, damper, air flows). No electricity, fan power or occupancy is given.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb
from sklearn.metrics import average_precision_score, roc_auc_score

from anomaly import DETECTORS, SERVICE, training
from anomaly.data import SETPOINT_BAND, Scope, not_recovering
from anomaly.features import FeatureBuilder
from anomaly import rules
from bm_common import db, registry
from bm_common.settings import get_settings
from bm_common.problems import ApiError

log = logging.getLogger("bm.anomaly.benchmark")
DATASET = "lbnl-fdd-fcu"
KIND = "lbnl_benchmark"
FOLDS = {"train": (0, 1, 2), "validation": (3,), "test": (4,)}
PURGE_STEPS = 16      # 4 h
DAY_MIN_STEPS = 4     # a day counts as detected with >= 1 h of alarms
RHO_W = 1000.0 * 4.186   # kJ / (m3 K)
RULE_NAMES = ("simultaneous_heat_cool", "setpoint_unmet", "season_mismatch", "negative_or_implausible", "flatline")


def runs(conn) -> list[dict[str, Any]]:
    rows = conn.execute("""SELECT run_id, label, severity, fault_free, file_uri FROM core.dataset_run
                           WHERE dataset_id = %s ORDER BY fault_free DESC, run_id""", (DATASET,)).fetchall()
    if not rows or not rows[0]["fault_free"]:
        raise ApiError("CAPABILITY_MISSING", f"{DATASET}: no fault-free run registered (ingest the dataset first)")
    return rows


def frame(file_uri: str) -> pd.DataFrame:
    """One run as a canonical scope frame."""
    raw = pd.read_parquet(get_settings().artefact_root / file_uri)
    if "ts" in raw.columns:
        raw = raw.set_index("ts")
    raw.index = pd.DatetimeIndex(raw.index).tz_convert("UTC") if raw.index.tz else pd.DatetimeIndex(raw.index).tz_localize("UTC")
    r = raw.astype(float)
    cooling = (r["chilled_water_flow"] * RHO_W * (r["chilled_water_return_temperature"] - r["chilled_water_supply_temperature"])).clip(lower=0)
    heating = (r["hot_water_flow"] * RHO_W * (r["hot_water_supply_temperature"] - r["hot_water_return_temperature"])).clip(lower=0)
    t, hsp, csp = r["zone_air_temperature"], r["zone_heating_setpoint"], r["zone_cooling_setpoint"]
    outside = np.maximum(t - csp, 0) + np.maximum(hsp - t, 0)   # distance outside the deadband, K
    f = pd.DataFrame({
        "load": heating + cooling, "heating_power": heating, "cooling_power": cooling,
        "outdoor_temperature": r["outdoor_temperature"], "outdoor_humidity": r["outdoor_humidity"],
        "zone_heating_setpoint": hsp, "zone_cooling_setpoint": csp, "equipment_mode": r["equipment_mode"],
        "zone_temperature": t, "heating_valve": r["heating_valve_position"], "cooling_valve": r["cooling_valve_position"],
        "supply_air_temperature": r["supply_air_temperature"], "mixed_air_temperature": r["mixed_air_temperature"],
        "damper_position": r["damper_position"], "supply_air_flow": r["supply_air_flow"],
        "outdoor_air_flow": r["outdoor_air_flow"],
        # the FCU has a heating/cooling deadband, not one setpoint: "unmet" = outside it by the band
        "setpoint_error": np.maximum(t - csp, 0) - np.maximum(hsp - t, 0),
        "setpoint_unmet_zones": ((outside > SETPOINT_BAND) & not_recovering(outside, [hsp, csp])).astype(float),
    }, index=r.index)
    return f


def _aligned(frames: dict[str, pd.DataFrame], clean_id: str) -> pd.DatetimeIndex:
    """All runs share the fault-free run's calendar; rows are compared by position, so check it."""
    index = frames[clean_id].index
    for run_id, f in frames.items():
        if not f.index.equals(index):
            raise ApiError("VALIDATION_FAILED", f"{DATASET}: run {run_id} has different timestamps from the fault-free "
                                                f"run ({len(f)} vs {len(index)} rows); re-ingest the dataset")
    return index


def folds(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    fold = (index.isocalendar().week.to_numpy() % 5)
    change = np.r_[False, fold[1:] != fold[:-1]]
    near = np.convolve(change.astype(int), np.ones(2 * PURGE_STEPS + 1, dtype=int), mode="same") > 0
    return {name: np.isin(fold, weeks) & ~near for name, weeks in FOLDS.items()}


def scope(f: pd.DataFrame) -> Scope:
    return Scope("fcu", None, "coil_thermal_power", ["load", "heating_power", "cooling_power"], None, f)


def _auc(pos: np.ndarray, neg: np.ndarray) -> tuple[float | None, float | None]:
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return None, None
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def _days_detected(index: pd.DatetimeIndex, flags: np.ndarray, rows: np.ndarray) -> tuple[int, int]:
    day = pd.Series(flags[rows].astype(int), index=index[rows]).groupby(index[rows].floor("D")).sum()
    return int((day >= DAY_MIN_STEPS).sum()), int(len(day))


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def severity_order(label: str, severity: str | None) -> float | None:
    """Numeric fault magnitude where the dataset gives one (for the severity-detection correlation)."""
    if severity is None:
        return None
    s = severity.lower().replace("pct", "").replace("c", "").replace("minus", "-").replace("plus", "")
    named = {"minor": 1, "moderate": 2, "severe": 3}
    if s in named:
        return float(named[s])
    try:
        v = abs(float(s))
    except ValueError:
        return None
    if label.startswith(("vlvstuck", "oadmprstuck")):
        return None   # a stuck position is not a magnitude (0 % and 100 % are both extreme)
    return v


def fit(f: pd.DataFrame, split: dict[str, np.ndarray], algorithm: str, context_aware: bool, alarm_rate: float,
        hyper: dict[str, Any], inputs: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    return training.fit_scope(scope(f), algorithm, context_aware, alarm_rate, hyper, "UTC", split["train"],
                              split["validation"], inputs)


def score_run(part: dict[str, Any], f: pd.DataFrame, algorithm: str) -> dict[str, Any]:
    result = training.run_scope(part, scope(f), algorithm)
    rule_any = np.zeros(len(f), bool)
    per_rule = {}
    for name in RULE_NAMES:
        m = result["rule_masks"].get(name)
        if m is not None:
            per_rule[name] = _min_duration(m, rules.RULES[name]["min_steps"])
            rule_any |= per_rule[name]
    return {"scores": result["scores"], "flags": result["flags"], "rules": rule_any, "per_rule": per_rule}


def _min_duration(mask: np.ndarray, steps: int) -> np.ndarray:
    out = np.zeros(len(mask), bool)
    from anomaly.events import runs as spans
    for a, b in spans(mask, gap=1, min_steps=steps):   # grouped as events.build groups rule runs
        out[a:b + 1] = True
    return out


def metrics_on(split_name: str, rows: np.ndarray, index: pd.DatetimeIndex, clean: dict[str, Any],
               faults: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """Labelled metrics on one fold: each fault run against the fault-free run, same weeks."""
    p = split_name
    neg = clean["scores"][rows]
    fa_days, n_days = _days_detected(index, clean["flags"], rows)
    out: dict[str, Any] = {f"{p}_false_alarm_rate": float(np.mean(clean["flags"][rows])),
                           f"{p}_false_alarm_days": fa_days, f"{p}_days": n_days,
                           f"{p}_rule_false_alarm_rate": float(np.mean(clean["rules"][rows]))}
    for name, m in clean["per_rule"].items():   # per rule: false alarms on fault-free steps, recall on faulty steps
        out[f"{p}_rule_false_alarm_rate_{name}"] = float(np.mean(m[rows]))
        out[f"{p}_rule_row_recall_{name}"] = float(np.mean([s["per_rule"][name][rows].mean() for _, s in faults])) \
            if faults else None
    aucs, aps, recalls, day_rates, rule_recalls = [], [], [], [], []
    per_run: dict[str, dict[str, Any]] = {}
    sev_x: dict[str, list[float]] = {}
    sev_y: dict[str, list[float]] = {}
    for run, s in faults:
        auc, ap = _auc(s["scores"][rows], neg)
        recall = float(np.mean(s["flags"][rows]))
        hit, _ = _days_detected(index, s["flags"], rows)
        rule_recall = float(np.mean(s["rules"][rows]))
        per_run[run["run_id"]] = {"label": run["label"], "severity": run["severity"], "auc": auc, "ap": ap,
                                  "row_recall": recall, "day_detection_rate": hit / n_days if n_days else None,
                                  "rule_row_recall": rule_recall}
        if auc is not None:
            aucs.append(auc)
            aps.append(ap)
        recalls.append(recall)
        rule_recalls.append(rule_recall)
        if n_days:
            day_rates.append(hit / n_days)
        mag = severity_order(run["label"], run["severity"])
        if mag is not None:
            sev_x.setdefault(run["label"], []).append(mag)
            sev_y.setdefault(run["label"], []).append(recall)
    out.update({f"{p}_mean_run_auc": float(np.mean(aucs)) if aucs else None,
                f"{p}_median_run_auc": float(np.median(aucs)) if aucs else None,
                f"{p}_mean_run_ap": float(np.mean(aps)) if aps else None,
                f"{p}_mean_row_recall": float(np.mean(recalls)) if recalls else None,
                f"{p}_mean_day_detection_rate": float(np.mean(day_rates)) if day_rates else None,
                f"{p}_runs_detected_auc_0_7": int(sum(a >= 0.7 for a in aucs)),
                f"{p}_mean_rule_row_recall": float(np.mean(rule_recalls)) if rule_recalls else None,
                f"{p}_fault_runs": len(faults)})
    rhos = {label: _spearman(sev_x[label], sev_y[label]) for label in sev_x}
    rhos = {k: v for k, v in rhos.items() if v is not None}
    out[f"{p}_severity_spearman_mean"] = float(np.mean(list(rhos.values()))) if rhos else None
    out[f"{p}_severity_families"] = len(rhos)
    out[f"{p}_per_run"] = per_run
    out[f"{p}_severity_spearman"] = rhos
    return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


SERVED = ("CONTEXT", "ENERGY_ONLY")                 # the two feature sets the API serves: selection candidates
ABLATION = ("CONTEXT_NO_HVAC", "HVAC_NO_CONTEXT")   # separate context from extra HVAC channels; never selected


def train_all(algorithms: list[str] | None = None, input_sets: tuple[str, ...] = SERVED + ABLATION,
              alarm_rate: float = 0.01, progress=None) -> list[dict[str, Any]]:
    """Fits every candidate on fault-free training weeks; stores validation metrics only. Ablation
    input sets are marked `ablation` and are not selection candidates."""
    report = progress or (lambda f, m: log.info(m))
    with db.connect() as conn:
        all_runs = runs(conn)
    clean_run, fault_runs = all_runs[0], all_runs[1:]
    frames = {r["run_id"]: frame(r["file_uri"]) for r in all_runs}
    index = _aligned(frames, clean_run["run_id"])
    split = folds(index)
    saved = []
    candidates = [(a, s) for a in (algorithms or list(DETECTORS)) for s in input_sets]
    for i, (algorithm, inputs) in enumerate(candidates, 1):
        started = time.time()
        context_aware = inputs != "ENERGY_ONLY" and inputs != "HVAC_NO_CONTEXT"
        part, info = fit(frames[clean_run["run_id"]], split, algorithm, context_aware, alarm_rate, {}, inputs)
        clean = score_run(part, frames[clean_run["run_id"]], algorithm)
        faults = [(r, score_run(part, frames[r["run_id"]], algorithm)) for r in fault_runs]
        val = metrics_on("val", split["validation"], index, clean, faults)
        version = f"{algorithm}-{inputs.lower()}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
        metrics = {"kind": KIND, "labelled": True, "context_aware": context_aware, "inputs": inputs,
                   "ablation": inputs in ABLATION, "alarm_rate_nominal": alarm_rate,
                   **{f"fcu_{k}": v for k, v in info.items() if v is not None}, **val,
                   "train_seconds": round(time.time() - started, 1)}
        bundle = {"kind": KIND, "spec": {"algorithm": algorithm, "context_aware": context_aware, "inputs": inputs,
                                         "alarm_rate": alarm_rate, "hyper": {}},
                  "timezone": "UTC", "version": version, "scopes": {"fcu": part}}
        with db.connect() as conn:
            row = registry.save(conn, SERVICE, bundle, building_id=None, dataset_id=DATASET, algorithm=algorithm,
                                name=f"{DATASET}-{algorithm}", version=version,
                                feature_set=inputs, metrics=_jsonable(metrics),
                                config={"context_aware": context_aware, "inputs": inputs, "alarm_rate": alarm_rate},
                                split="validation",
                                job_id=None)
        saved.append(registry.summary(row))
        report(i / len(candidates), f"{algorithm} {inputs}: "
                                    f"val mean run AUC {val['val_mean_run_auc']}")
    return saved


def test(model_ids: list[str], progress=None) -> list[dict[str, Any]]:
    """Scores the test weeks once per model and merges test metrics into ml.model.metrics."""
    report = progress or (lambda f, m: log.info(m))
    with db.connect() as conn:
        all_runs = runs(conn)
        rows = [registry.get(conn, SERVICE, m) for m in model_ids]
    for r in rows:
        if (r["metrics"] or {}).get("kind") != KIND:
            raise ApiError("VALIDATION_FAILED", f"model {r['model_id']} is not an LBNL benchmark model")
    clean_run, fault_runs = all_runs[0], all_runs[1:]
    frames = {r["run_id"]: frame(r["file_uri"]) for r in all_runs}
    index = _aligned(frames, clean_run["run_id"])
    split = folds(index)
    out = []
    for i, row in enumerate(rows, 1):
        bundle = registry.load(row)
        algorithm, part = bundle["spec"]["algorithm"], bundle["scopes"]["fcu"]
        clean = score_run(part, frames[clean_run["run_id"]], algorithm)
        faults = [(r, score_run(part, frames[r["run_id"]], algorithm)) for r in fault_runs]
        metrics = _jsonable(metrics_on("test", split["test"], index, clean, faults))
        with db.connect() as conn:
            conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s", (Jsonb(metrics), row["model_id"]))
        out.append({"model_id": row["model_id"], "algorithm": algorithm, "feature_set": row["feature_set"],
                    "metrics": metrics})
        report(i / len(rows), f"tested {algorithm} {row['feature_set']}")
    return out

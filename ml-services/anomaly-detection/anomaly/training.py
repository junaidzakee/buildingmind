"""Training, scoring and unlabelled evaluation of building anomaly models.

Protocol (as S1 and S2):
- the context baseline, the feature scaling and the detector are fitted on training rows only;
- the alarm threshold is the (1 - alarm_rate) quantile of the detector's scores on validation
  rows, so validation alarms equal alarm_rate by construction (default 1 %);
- test is read only by `evaluate`.

The building datasets (NEST, ROBOD) carry no anomaly labels. Their evaluation reports what can
be measured without labels: alarm rate against the nominal rate, events by type and severity,
estimated waste, context-baseline accuracy, and agreement between detectors (experiments). No
precision or recall is reported for them. Labelled evaluation is in `benchmark` (LBNL FCU).
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb

from anomaly import DETECTORS, SERVICE, detectors, events, rules
from anomaly.data import LOOKBACK, Scope, building_info, layout, load_scopes, window
from anomaly.features import FeatureBuilder
from bm_common import db, registry, validation
from bm_common.problems import ApiError

log = logging.getLogger("bm.anomaly")
Progress = Callable[[float, str], None]
SPLITS = {"default": "validation", "validation": "validation", "test": "test"}
KIND = "anomaly"
MIN_TRAIN_ROWS, MIN_VALIDATION_ROWS = 500, 100


def spec(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ApiError("VALIDATION_FAILED", "Training request must be a JSON object")
    errors: validation.Errors = []
    config = payload.get("config")
    if config is None:
        config = {}
    elif not isinstance(config, dict):
        errors.append({"field": "config", "message": "must be an object"})
        config = {}
    config = dict(config)
    building_id, algorithm = payload.get("building_id"), payload.get("algorithm")
    if not isinstance(building_id, str) or not building_id:
        errors.append({"field": "building_id", "message": "required string"})
    if not isinstance(algorithm, str) or algorithm not in DETECTORS:
        errors.append({"field": "algorithm", "message": f"one of {list(DETECTORS)}"})
        algorithm = None
    context_aware = config.pop("context_aware", True)
    if not isinstance(context_aware, bool):
        errors.append({"field": "config.context_aware", "message": "boolean"})
    alarm_rate = config.pop("alarm_rate", 0.01)
    validation.number(alarm_rate, "config.alarm_rate", errors, low=0.0001, high=0.2)
    if algorithm:
        allowed = detectors.HYPERPARAMETERS[algorithm]
        for key, value in config.items():
            if key not in allowed:
                errors.append({"field": f"config.{key}", "message": f"unknown for {algorithm}; allowed: {sorted(allowed)}"})
            else:
                integer, low, high = allowed[key]
                validation.number(value, f"config.{key}", errors, integer=integer, low=low, high=high)
    validation.raise_if(errors, "Invalid training request")
    return {"building_id": building_id, "algorithm": algorithm, "context_aware": context_aware,
            "alarm_rate": float(alarm_rate), "hyper": config}


def check_evaluate(model_ids: Any, split: Any) -> str:
    errors: validation.Errors = []
    validation.str_list(model_ids, "model_ids", errors, max_items=100)
    if not isinstance(split, str) or split not in SPLITS:
        errors.append({"field": "split", "message": f"one of {list(SPLITS)}"})
    validation.raise_if(errors)
    return SPLITS[split]


def feature_set(context_aware: bool) -> str:
    return "CONTEXT" if context_aware else "ENERGY_ONLY"


def mask(index: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    return ((index >= start) & (index < end))


def fit_scope(scope: Scope, algorithm: str, context_aware: bool, alarm_rate: float, hyper: dict[str, Any], tz: str,
              train: np.ndarray, val: np.ndarray, inputs: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fits baseline, scaling and detector on training rows; threshold on validation rows."""
    frame = scope.frame
    # a secondary meter with too little training data (e.g. installed later) is left out, not fatal
    targets = ["load"] + [t for t in scope.targets[1:] if (train & frame[t].notna().to_numpy()).sum() >= MIN_TRAIN_ROWS]
    try:
        builder = FeatureBuilder(targets, context_aware, tz, inputs).fit(frame, train)
    except ValueError as exc:
        raise ApiError("VALIDATION_FAILED", f"scope {scope.scope_id}: {exc}") from None
    prep = builder.transform(frame)
    tr_rows, va_rows = train & prep.valid, val & prep.valid
    if tr_rows.sum() < MIN_TRAIN_ROWS or va_rows.sum() < MIN_VALIDATION_ROWS:
        raise ApiError("VALIDATION_FAILED", f"scope {scope.scope_id}: too few rows with energy data "
                                            f"({int(tr_rows.sum())} train, {int(va_rows.sum())} validation)")
    det = detectors.make(algorithm, builder.threshold_columns(), hyper)
    try:
        if algorithm == "lstm_autoencoder":
            det.fit(prep.X, tr_rows)
        else:
            det.fit(prep.X[tr_rows])
    except ValueError as exc:
        raise ApiError("VALIDATION_FAILED", f"scope {scope.scope_id}: {exc}") from None
    scores = score(det, algorithm, prep.X, prep.valid)
    val_scores = scores[va_rows]
    val_scores = val_scores[np.isfinite(val_scores)]
    if len(val_scores) < MIN_VALIDATION_ROWS:
        raise ApiError("VALIDATION_FAILED", f"scope {scope.scope_id}: too few scorable validation rows ({len(val_scores)})")
    threshold = float(np.quantile(val_scores, 1 - alarm_rate))
    stats = rules.training_stats(frame, targets, train)
    part = {"zone_id": scope.zone_id, "primary": scope.primary, "targets": targets,
            "occupancy_source": scope.occupancy_source, "builder": builder, "detector": det, "threshold": threshold,
            "stats": stats}
    load, exp = frame["load"].to_numpy(), prep.expected["load"].to_numpy()
    ok = va_rows & ~np.isnan(load)
    info = {"train_rows": int(tr_rows.sum()), "validation_rows": int(va_rows.sum()), "threshold": threshold,
            "baseline_val_mae_kw": float(np.mean(np.abs(load[ok] - exp[ok]))) if ok.any() else None,
            "baseline_val_mean_kw": float(np.mean(load[ok])) if ok.any() else None}
    if hasattr(det, "losses") and det.losses:
        info["final_train_loss"] = float(det.losses[-1])
    return part, info


def score(det, algorithm: str, X: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full(len(X), np.nan)
    if algorithm == "lstm_autoencoder":
        s = det.score(X, valid)
        out[valid] = s[valid]
    elif valid.any():
        out[valid] = det.score(X[valid])
    return out


def run_scope(part: dict[str, Any], scope: Scope, algorithm: str) -> dict[str, Any]:
    """Scores one scope with a fitted part; returns everything events need."""
    builder: FeatureBuilder = part["builder"]
    prep = builder.transform(scope.frame)
    s = score(part["detector"], algorithm, prep.X, prep.valid)
    flags = np.nan_to_num(s, nan=-np.inf) > part["threshold"]
    contrib = np.zeros_like(prep.X)
    if flags.any():
        rows = np.flatnonzero(flags)
        if algorithm == "lstm_autoencoder":
            contrib = part["detector"].contributions(prep.X, prep.valid)
        else:
            contrib[rows] = part["detector"].contributions(prep.X[rows])
    return {"prep": prep, "scores": s, "flags": flags, "contributions": contrib,
            "rule_masks": rules.masks(scope.frame, part["targets"], part["stats"], part["primary"])}


def scope_events(part: dict[str, Any], scope: Scope, algorithm: str, result: dict[str, Any], start: pd.Timestamp,
                 expected_from: dict[str, Any], expected: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    prep = result["prep"]
    return events.build(scope=scope, frame=scope.frame, expected=expected if expected is not None else prep.expected,
                        rule_masks=result["rule_masks"], stats=part["stats"], flags=result["flags"],
                        scores=result["scores"], threshold=part["threshold"], contributions=result["contributions"],
                        scaled=prep.X, columns=part["builder"].columns, raw=prep.raw, detector=algorithm,
                        expected_from=expected_from, window_start=start)


def summarise(prefix: str, scored: list[tuple[np.ndarray, np.ndarray]], evs: list[dict[str, Any]]) -> dict[str, float]:
    """Alarm rate and event statistics on a split (no labels: no precision or recall)."""
    flagged = sum(int(f[m].sum()) for f, m in scored)
    n = sum(int(m.sum()) for _, m in scored)
    out: dict[str, float] = {f"{prefix}_alarm_rate": flagged / n if n else float("nan"), f"{prefix}_scored_rows": float(n),
                             f"{prefix}_events": float(len(evs))}
    by_type = Counter(e["anomaly_type"] for e in evs)
    by_sev = Counter(e["severity"] for e in evs)
    for k, v in by_type.items():
        out[f"{prefix}_events_{k.lower()}"] = float(v)
    for k, v in by_sev.items():
        out[f"{prefix}_events_{k.lower()}"] = float(v)
    out[f"{prefix}_detector_events"] = float(sum(1 for e in evs if e["source"] == "detector"))
    out[f"{prefix}_rule_events"] = float(sum(1 for e in evs if e["source"] != "detector"))
    for rule, n in Counter(e["source"][5:] for e in evs if e["source"].startswith("rule:")).items():
        out[f"{prefix}_rule_events_{rule}"] = float(n)
    out[f"{prefix}_wasted_kwh"] = float(sum(e["wasted_kwh"] or 0 for e in evs))
    return out


def own_baseline(version: str) -> dict[str, Any]:
    return {"module": SERVICE, "model_version": f"context-baseline:{version}"}


def train(payload: dict[str, Any], job_id: str | None = None, progress: Progress | None = None) -> dict[str, Any]:
    s = spec(payload)
    report = progress or (lambda f, m: None)
    started = time.time()
    with db.connect() as conn:
        info = building_info(conn, s["building_id"])
        tr_start, tr_end = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        scopes = load_scopes(conn, info, tr_start - LOOKBACK, va_end)
    report(0.1, f"loaded {len(scopes)} scopes")
    version = f"{s['algorithm']}-{'ctx' if s['context_aware'] else 'energy'}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
    bundle: dict[str, Any] = {"kind": KIND, "spec": s, "timezone": info.timezone, "version": version, "scopes": {}}
    metrics: dict[str, Any] = {"kind": KIND, "context_aware": s["context_aware"], "alarm_rate_nominal": s["alarm_rate"],
                               "scopes": float(len(scopes))}
    scored, val_events = [], []
    for i, scope in enumerate(scopes, 1):
        idx = scope.frame.index
        train_rows, val_rows = mask(idx, tr_start, tr_end), mask(idx, va_start, va_end)
        part, fit_info = fit_scope(scope, s["algorithm"], s["context_aware"], s["alarm_rate"], s["hyper"],
                                   info.timezone, train_rows, val_rows)
        bundle["scopes"][scope.scope_id] = part
        metrics.update({f"{scope.scope_id}_{k}": v for k, v in fit_info.items() if v is not None})
        result = run_scope(part, scope, s["algorithm"])
        scored.append((result["flags"], val_rows & np.isfinite(result["scores"])))
        evs = scope_events(part, scope, s["algorithm"], result, va_start, own_baseline(version))
        val_events += [e for e in evs if e["started_at"] < va_end]
        report(0.1 + 0.8 * i / len(scopes), f"scope {scope.scope_id} fitted")
    metrics.update(summarise("val", scored, val_events))
    metrics["train_seconds"] = round(time.time() - started, 1)
    with db.connect() as conn:
        row = registry.save(conn, SERVICE, bundle, building_id=s["building_id"], dataset_id=info.dataset_id,
                            algorithm=s["algorithm"], name=f"{s['building_id']}-anomaly-{s['algorithm']}",
                            version=version, feature_set=feature_set(s["context_aware"]), metrics=metrics,
                            config={k: v for k, v in s.items() if k != "building_id"}, split="validation", job_id=job_id)
    return registry.summary(row)


def evaluate(model_ids: Any, split: Any = "test", progress: Progress | None = None) -> dict[str, Any]:
    name = check_evaluate(model_ids, split)
    report = progress or (lambda f, m: None)
    results = []
    for i, model_id in enumerate(model_ids, 1):
        with db.connect() as conn:
            row = registry.get(conn, SERVICE, model_id)
            if (row["metrics"] or {}).get("kind") != KIND:
                raise ApiError("VALIDATION_FAILED", f"model {model_id} is not a building anomaly model")
            bundle = registry.load(row)
            info = building_info(conn, row["building_id"])
            start, end = window(info.split, name)
            scopes = load_scopes(conn, info, start - LOOKBACK, end, fixed=layout(bundle))
        algorithm = bundle["spec"]["algorithm"]
        scored, evs = [], []
        for scope in scopes:
            part = bundle["scopes"].get(scope.scope_id)
            if part is None:
                continue
            result = run_scope(part, scope, algorithm)
            scored.append((result["flags"], mask(scope.frame.index, start, end) & np.isfinite(result["scores"])))
            evs += [e for e in scope_events(part, scope, algorithm, result, start, own_baseline(bundle["version"]))
                    if e["started_at"] < end]
        out = summarise(name, scored, evs)
        out = {k: (None if isinstance(v, float) and v != v else v) for k, v in out.items()}
        with db.connect() as conn:
            conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s", (Jsonb(out), model_id))
        results.append({"model_id": model_id, "split": name, "metrics": out})
        report(i / len(model_ids), f"evaluated {model_id}")
    return {"results": results}

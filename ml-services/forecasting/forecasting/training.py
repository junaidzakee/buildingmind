"""Training and evaluation of direct multi-horizon models on the dataset's own split."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb

from bm_common import db
from bm_common.metrics import regression_report
from bm_common.problems import ApiError
from forecasting import CONTEXT_SETS, HORIZONS, HVAC_CONTEXTS, TARGETS, algorithms, features, intervals, registry, validation
from forecasting.data import LOOKAHEAD, LOOKBACK, building_info, load_frame, target_quality, window

log = logging.getLogger("bm.forecasting")
Progress = Callable[[float, str], None]


SPLITS = {"default": "validation", "validation": "validation", "test": "test"}


def _spec(payload: Any) -> dict[str, Any]:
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
    if not isinstance(algorithm, str) or algorithm not in algorithms.ALGORITHMS:
        errors.append({"field": "algorithm", "message": f"one of {list(algorithms.ALGORITHMS)}"})
        algorithm = None
    target = config.pop("target", "electric_power_total")
    if not isinstance(target, str) or target not in TARGETS:
        errors.append({"field": "config.target", "message": f"one of {list(TARGETS)}"})
    context_set = config.pop("context_set", "ENERGY_WEATHER_OCCUPANCY")
    if not isinstance(context_set, str) or context_set not in CONTEXT_SETS:
        errors.append({"field": "config.context_set", "message": f"one of {list(CONTEXT_SETS)}"})
    horizons = validation.int_list(config.pop("horizons", list(HORIZONS)), "config.horizons", HORIZONS, errors)
    if algorithm:
        allowed = algorithms.HYPERPARAMETERS[algorithm]
        for key, value in config.items():
            if key not in allowed:
                errors.append({"field": f"config.{key}", "message": f"unknown for {algorithm}; allowed: {sorted(allowed)}"})
            else:
                integer, low, high = allowed[key]
                validation.number(value, f"config.{key}", errors, integer=integer, low=low, high=high)
        if not errors:
            errors.extend(algorithms.config_errors(algorithm, config))
    validation.raise_if(errors, "Invalid training request")
    return {"building_id": building_id, "algorithm": algorithm, "target": target, "context_set": context_set,
            "horizons": horizons, "hyper": config}


# Point types that cannot be negative by definition. Negative readings of these are measurement
# artefacts (SolAce gross: 133 of 66k training readings, down to -1.0 kW). electric_power_total
# is not listed: it can be a net load with PV (DFAB), so it is judged on its data.
PHYSICALLY_NONNEGATIVE = frozenset({"electric_power_gross", "heating_power", "cooling_power"})


def nonnegative(frame: pd.DataFrame, target: str, start: pd.Timestamp, end: pd.Timestamp) -> bool:
    """True for a target that cannot be negative: by definition (PHYSICALLY_NONNEGATIVE), or
    because it never went below zero in [start, end) (the training split). Such a target gets
    forecasts and interval bounds clipped at 0; a target that can be negative (net load with PV,
    signed HVAC power) is never clipped."""
    if target in PHYSICALLY_NONNEGATIVE:
        return True
    values = frame.loc[(frame.index >= start) & (frame.index < end), target].dropna() if target in frame else []
    return bool(len(values)) and bool((values >= 0).all())


def clip(row: dict[str, Any], values):
    """Clips predictions or bounds at 0 when the model's target is non-negative (metrics flag)."""
    return np.maximum(values, 0.0) if (row.get("metrics") or {}).get("target_nonnegative") is True else values


def _rows(fs: features.FeatureSet, start: pd.Timestamp, end: pd.Timestamp, horizon_min: int):
    """Rows whose issue time AND label time (issue + horizon) both fall inside [start, end):
    no label crosses into the next split (purge at split boundaries)."""
    mask = ((fs.X.index >= start) & (fs.X.index + pd.Timedelta(minutes=horizon_min) < end)
            & fs.y.notna().to_numpy())
    return fs.X[mask], fs.y[mask], fs.naive[mask]


def train(payload: dict[str, Any], job_id: str | None = None, progress: Progress | None = None) -> dict[str, Any]:
    """Fits on the training split only; the validation split scores the model (model selection)
    and calibrates the static interval. The test split is not read here."""
    spec = _spec(payload)
    report = progress or (lambda f, m: None)
    started = time.time()
    with db.connect() as conn:
        info = building_info(conn, spec["building_id"], spec["target"])
        tr_start, tr_end = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        frame = load_frame(conn, spec["building_id"], (tr_start - LOOKBACK).to_pydatetime(), va_end.to_pydatetime(),
                           hvac=spec["context_set"] in HVAC_CONTEXTS)
    report(0.1, f"loaded {len(frame)} rows x {frame.shape[1]} series")

    bundle: dict[str, Any] = {"spec": spec, "models": {}, "columns": {}, "residual_q": {}, "residual_std": {},
                              "timezone": info.timezone, "fit_end": tr_end,
                              "sequence_steps": algorithms.sequence_steps(spec["algorithm"], spec["hyper"]),
                              "interval": {"method": "rolling", "days": intervals.ROLLING_DAYS, "level": intervals.LEVEL}}
    metrics: dict[str, Any] = {"target": spec["target"],
                               "target_nonnegative": nonnegative(frame, spec["target"], tr_start, tr_end)}
    source, assumptions = None, []
    for i, h in enumerate(spec["horizons"], 1):
        fs = features.build(frame, spec["target"], h, spec["context_set"], info.timezone, info.holidays,
                            bundle["sequence_steps"])
        source, assumptions = fs.occupancy_source, fs.assumptions
        X, y, _ = _rows(fs, tr_start, tr_end, h)
        Xv, yv, nv = _rows(fs, va_start, va_end, h)
        if len(X) < 1000 or len(Xv) < 100:
            raise ApiError("VALIDATION_FAILED", f"too little data for horizon {h} min: {len(X)} train, {len(Xv)} validation rows")
        model, fit_info = algorithms.fit(spec["algorithm"], X, y, spec["hyper"], h)
        pred = model.predict(Xv)
        resid = yv.to_numpy() - pred
        bundle["models"][h] = model
        bundle["columns"][h] = list(X.columns)
        bundle["residual_q"][h] = (float(np.quantile(resid, intervals.Q_LOW)), float(np.quantile(resid, intervals.Q_HIGH)))
        bundle["residual_std"][h] = float(np.std(resid))
        for k, v in regression_report(yv, pred, nv).items():
            if isinstance(v, (int, float)):
                metrics[f"val_h{h}_{k}"] = v
        for k, v in fit_info.items():
            metrics[f"fit_h{h}_{k}"] = v
        report(0.1 + 0.8 * i / len(spec["horizons"]), f"h={h} min val MAE {metrics.get(f'val_h{h}_mae')}")

    metrics["train_seconds"] = round(time.time() - started, 1)
    metrics["occupancy_source"] = source
    bundle["occupancy_source"], bundle["assumptions"] = source, assumptions
    version = f"{spec['algorithm']}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
    with db.connect() as conn:
        row = registry.save(conn, bundle, building_id=spec["building_id"], dataset_id=info.target_dataset,
                            algorithm=spec["algorithm"], name=f"{spec['building_id']}-{spec['target']}-{spec['context_set'].lower()}",
                            version=version, feature_set=spec["context_set"], metrics=metrics,
                            config={k: v for k, v in spec.items() if k != "building_id"}, split="validation",
                            job_id=job_id)
    return registry.summary(row)


def check_evaluate(model_ids: Any, split: Any) -> str:
    errors: validation.Errors = []
    if not isinstance(model_ids, list) or not model_ids or not all(isinstance(m, str) and m for m in model_ids):
        errors.append({"field": "model_ids", "message": "non-empty list of model ids"})
    if not isinstance(split, str) or split not in SPLITS:
        errors.append({"field": "split", "message": f"one of {list(SPLITS)}"})
    validation.raise_if(errors)
    return SPLITS[split]


def _interval_scores(name: str, h: int, model, columns: list[str], fs: features.FeatureSet, bundle: dict[str, Any],
                     start: pd.Timestamp, end: pd.Timestamp, quality: pd.Series, row: dict[str, Any]) -> dict[str, float]:
    """Coverage of the served interval (rolling, static fallback) and of the static one, on the
    split's purged rows. Bounds are the served ones: prediction + residual quantiles, clipped at 0
    for a non-negative target. Reported on every row: gap-filled targets are included, and also
    scored separately; nothing is dropped to raise coverage."""
    have = fs.y.notna().to_numpy()
    pred = pd.Series(model.predict(fs.X.loc[have, columns]), index=fs.X.index[have])
    resid = (fs.y[have] - pred).reindex(fs.X.index)
    lo, hi = intervals.rolling(resid, h, bundle["fit_end"])
    lo, hi, is_rolling = intervals.with_fallback(lo, hi, bundle["residual_q"][h])
    rows = (fs.X.index >= start) & (fs.X.index + pd.Timedelta(minutes=h) < end) & have
    y, p, lo, hi, is_rolling = fs.y[rows], pred.reindex(fs.X.index)[rows], lo[rows], hi[rows], is_rolling[rows]
    s_lo, s_hi = bundle["residual_q"][h]
    if (row.get("metrics") or {}).get("target_nonnegative") is True:   # served bounds are clipped at 0
        low, high = clip(row, (p + lo).to_numpy()), clip(row, (p + hi).to_numpy())
        s_low, s_high = clip(row, (p + s_lo).to_numpy()), clip(row, (p + s_hi).to_numpy())
        yv = y.to_numpy()
        inside, inside_static = (yv >= low) & (yv <= high), (yv >= s_low) & (yv <= s_high)
        width, width_static = float((high - low).mean()), float((s_high - s_low).mean())
    else:                                                             # unclipped: exactly the pre-0.4.0 arithmetic
        r = (y - p).to_numpy()
        inside, inside_static = (r >= lo.to_numpy()) & (r <= hi.to_numpy()), (r >= s_lo) & (r <= s_hi)
        width, width_static = float((hi - lo).mean()), float(s_hi - s_lo)
    measured = (quality.reindex(y.index + pd.Timedelta(minutes=h)).to_numpy() == 0)
    pre = f"{name}_h{h}_"
    return {pre + "coverage": float(inside.mean()), pre + "coverage_measured": float(inside[measured].mean()),
            pre + "coverage_static": float(inside_static.mean()),
            pre + "coverage_static_measured": float(inside_static[measured].mean()),
            pre + "interval_width": width, pre + "interval_width_static": width_static,
            pre + "rolling_share": float(is_rolling.mean()), pre + "gap_filled_share": float(1 - measured.mean())}


def evaluate(model_ids: list[str], split: str = "test", progress: Progress | None = None) -> dict[str, Any]:
    """Scores existing models on a split and stores the metrics on the model (prefix '<split>_').
    On the test split also interval coverage; on validation it would be in-sample for the static
    interval, so it is not reported there."""
    name = check_evaluate(model_ids, split)
    report = progress or (lambda f, m: None)
    results = []
    for i, model_id in enumerate(model_ids, 1):
        with db.connect() as conn:
            row = registry.get(conn, model_id)
            bundle = registry.load(row)
            spec = bundle["spec"]
            info = building_info(conn, spec["building_id"], spec["target"])
            start, end = window(info.split, name)
            first = start - intervals.history_days(max(bundle["models"])) - LOOKBACK
            frame = load_frame(conn, spec["building_id"], first.to_pydatetime(), end.to_pydatetime(),
                               hvac=spec["context_set"] in HVAC_CONTEXTS)
            quality = target_quality(conn, spec["building_id"], spec["target"], start.to_pydatetime(),
                                     (end + LOOKAHEAD).to_pydatetime())
        scores: dict[str, Any] = {}
        for h, model in bundle["models"].items():
            fs = features.build(frame, spec["target"], h, spec["context_set"], info.timezone, info.holidays,
                                bundle.get("sequence_steps", 0))
            X, y, naive = _rows(fs, start, end, h)
            pred = clip(row, model.predict(X[bundle["columns"][h]]))   # what is served
            for k, v in regression_report(y, pred, naive).items():
                if isinstance(v, (int, float)):
                    scores[f"{name}_h{h}_{k}"] = v
            measured = quality.reindex(X.index + pd.Timedelta(minutes=h)).to_numpy() == 0
            if measured.any():   # gap-filled targets (quality 1) are scored above; here they are left out
                scores[f"{name}_h{h}_mae_measured"] = float(np.mean(np.abs(y.to_numpy()[measured] - np.asarray(pred)[measured])))
            if name == "test" and "fit_end" in bundle:
                scores.update(_interval_scores(name, h, model, bundle["columns"][h], fs, bundle, start, end, quality, row))
        with db.connect() as conn:
            conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s", (Jsonb(scores), model_id))
        results.append({"model_id": model_id, "split": name, "metrics": scores})
        report(i / len(model_ids), f"evaluated {model_id}")
    return {"results": results}

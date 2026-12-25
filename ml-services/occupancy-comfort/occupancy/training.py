"""Training and evaluation of zone occupancy models on the dataset's own split.

Protocol (same as S1 after its review):
- fit on train rows only;
- validation scores the model (model selection) and calibrates the count interval;
- test is read only by `evaluate`, on request and once per model (scoring_guard).
A row belongs to a split only if its issue time AND its target time lie inside it.

Every score is reported next to three baselines on the same rows: persistence (occupancy now),
same time yesterday, and the training-period profile (mean by zone, weekday/weekend and time
of day of the target). The model and persistence (known on every row) are scored on all rows.
A baseline with gaps (no 'yesterday' after a weekend or data gap, no profile for a slot) is
scored on the rows where it is known, and the model is scored again on exactly those rows
('<model metric>_on_<baseline>_rows'), so every comparison is on the same rows; each
candidate's row count is its `_n`.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from bm_common import db, registry, validation
from bm_common.metrics import classification_report, mae, rmse
from bm_common.problems import ApiError
from occupancy import FEATURE_SETS, HORIZONS, SERVICE, algorithms, deep, features, scoring_guard, uncertainty
from occupancy.data import LOOKBACK, building_info, load_holidays, load_zones, window
from occupancy.scoring_guard import DEFAULT_SPLIT

log = logging.getLogger("bm.occupancy")
Progress = Callable[[float, str], None]
SPLITS = {"default": "validation", "validation": "validation", "test": "test"}
INTERVAL = (0.05, 0.95)
MIN_TRAIN_ROWS, MIN_VALIDATION_ROWS = 500, 50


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
    if not isinstance(algorithm, str) or algorithm not in algorithms.ALGORITHMS:
        errors.append({"field": "algorithm", "message": f"one of {list(algorithms.ALGORITHMS)}"})
        algorithm = None
    feature_set = config.pop("feature_set", "CALENDAR_LAGS")
    if not isinstance(feature_set, str) or feature_set not in FEATURE_SETS:
        errors.append({"field": "config.feature_set", "message": f"one of {list(FEATURE_SETS)}"})
    count_algorithm = config.pop("count_algorithm", algorithm)
    if algorithm and (not isinstance(count_algorithm, str) or count_algorithm not in algorithms.ALGORITHMS):
        errors.append({"field": "config.count_algorithm", "message": f"one of {list(algorithms.ALGORITHMS)}"})
        count_algorithm = algorithm
    methods = algorithms.count_methods(count_algorithm)
    count_method = config.pop("count_method", methods[0])
    if not isinstance(count_method, str) or count_method not in methods:
        errors.append({"field": "config.count_method", "message": f"one of {list(methods)} for {count_algorithm}"})
    horizons = validation.int_list(config.pop("horizons", list(HORIZONS)), "config.horizons", HORIZONS, errors)
    if algorithm:
        allowed = algorithms.HYPERPARAMETERS[algorithm]
        for key, value in config.items():
            if key not in allowed:
                errors.append({"field": f"config.{key}", "message": f"unknown for {algorithm}; allowed: {sorted(allowed)}"})
            else:
                integer, low, high = allowed[key]
                validation.number(value, f"config.{key}", errors, integer=integer, low=low, high=high)
    validation.raise_if(errors, "Invalid training request")
    return {"building_id": building_id, "algorithm": algorithm, "feature_set": feature_set, "horizons": horizons,
            "count_method": count_method, "count_algorithm": count_algorithm, "hyper": config}


def check_evaluate(model_ids: Any, split: Any) -> str:
    errors: validation.Errors = []
    validation.str_list(model_ids, "model_ids", errors, max_items=100)
    if not isinstance(split, str) or split not in SPLITS:
        errors.append({"field": "split", "message": f"one of {list(SPLITS)}"})
    validation.raise_if(errors)
    return SPLITS[split]


def rows(fs: features.FeatureSet, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    return ((fs.meta["issue"] >= start) & (fs.meta["target_time"] < end)).to_numpy()


def _slot(meta: pd.DataFrame, tz: str) -> pd.DataFrame:
    local = pd.DatetimeIndex(meta["target_time"]).tz_convert(tz)
    return pd.DataFrame({"zone": meta["zone"].to_numpy(), "weekend": (local.day_of_week >= 5),
                         "slot": local.hour * 4 + local.minute // 15})


def profile_table(fs: features.FeatureSet, mask: np.ndarray, tz: str) -> dict[str, Any]:
    """Training-period mean presence and count by zone, weekday/weekend and time of day. Kept as
    plain Python dicts: the model bundle must load wherever the service runs, and pandas objects
    can pickle optional backends (pyarrow strings) the service image does not have."""
    keys = _slot(fs.meta[mask], tz)
    table = keys.assign(presence=fs.presence[mask].to_numpy(), count=fs.count[mask].to_numpy())

    def plain(df: pd.DataFrame) -> dict[Any, tuple[float, float]]:
        return {(tuple(_py(v) for v in k) if isinstance(k, tuple) else _py(k)): (float(r[0]), float(r[1]))
                for k, r in zip(df.index, df[["presence", "count"]].to_numpy(dtype=float))}

    return {"by_slot": plain(table.groupby(["zone", "weekend", "slot"])[["presence", "count"]].mean()),
            "by_zone": plain(table.groupby("zone")[["presence", "count"]].mean())}


def _py(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else (str(v) if isinstance(v, str) else v)


def profile_predict(profile: dict[str, Any], meta: pd.DataFrame, tz: str) -> pd.DataFrame:
    keys = _slot(meta, tz)
    nan = (np.nan, np.nan)
    rows = [profile["by_slot"].get((z, bool(w), int(s))) or profile["by_zone"].get(z, nan)
            for z, w, s in zip(keys["zone"], keys["weekend"], keys["slot"])]
    return pd.DataFrame(rows, columns=["presence", "count"], dtype=float)


def scores(bundle: dict[str, Any], h: int, fs: features.FeatureSet, mask: np.ndarray, prefix: str,
           with_coverage: bool) -> dict[str, float]:
    """Model and baseline metrics on the masked rows (presence and, where measured, count)."""
    part = bundle["models"][h]
    X = fs.X[mask].reindex(columns=part["columns"])
    meta, naive = fs.meta[mask], fs.persistence[mask]
    prof = profile_predict(bundle["profile"][h], meta, bundle["timezone"])
    out: dict[str, float] = {}
    pre = f"{prefix}_h{h}"
    yp = fs.presence[mask].to_numpy()
    has_p = ~np.isnan(yp)
    if has_p.sum():
        prob, y = algorithms.presence_prob(part["presence"], X[has_p]), yp[has_p]
        for k, v in classification_report(y, prob).items():
            out[f"{pre}_presence_{k}"] = v
        for name, col in (("persistence_presence", naive["presence_now"]), ("yesterday_presence", naive["presence_yesterday"]),
                          ("profile_presence", prof["presence"])):
            b = col.to_numpy(dtype=float)[has_p]
            known = ~np.isnan(b)
            for k, v in classification_report(y[known], b[known]).items():
                out[f"{pre}_{name}_{k}"] = v
            if not known.all():  # the model on the baseline's rows
                for k in ("brier", "f1", "n"):
                    out[f"{pre}_presence_{k}_on_{name}_rows"] = classification_report(y[known], prob[known])[k]
    yc = fs.count[mask].to_numpy()
    has_c = ~np.isnan(yc)
    if part.get("count") is not None and has_c.sum():
        pred = algorithms.count_pred(part["count"], X[has_c])
        has_c[has_c] = ~np.isnan(pred)   # rows the count method can predict
        pred, y = pred[~np.isnan(pred)], yc[has_c]
        out[f"{pre}_count_mae"], out[f"{pre}_count_rmse"], out[f"{pre}_count_n"] = mae(y, pred), rmse(y, pred), float(len(y))
        for name, col in (("persistence_count", naive["count_now"]), ("yesterday_count", naive["count_yesterday"]),
                          ("profile_count", prof["count"])):
            b = col.to_numpy(dtype=float)[has_c]
            known = ~np.isnan(b)
            out[f"{pre}_{name}_mae"], out[f"{pre}_{name}_rmse"] = mae(y[known], b[known]), rmse(y[known], b[known])
            out[f"{pre}_{name}_n"] = float(known.sum())
            if not known.all():
                out[f"{pre}_count_mae_on_{name}_rows"] = mae(y[known], pred[known])
                out[f"{pre}_count_rmse_on_{name}_rows"] = rmse(y[known], pred[known])
        if with_coverage:
            lo, hi = part["count_q"]
            lower, upper = np.clip(pred + lo, 0, None), pred + hi
            out[f"{pre}_count_coverage"] = float(np.mean((y >= lower) & (y <= upper)))
            out[f"{pre}_count_interval_width"] = float(np.mean(upper - lower))
            if part.get("persistence_q"):
                now = naive["count_now"].to_numpy(dtype=float)[has_c]
                known, (lo, hi) = ~np.isnan(now), part["persistence_q"]
                lower, upper = np.clip(now + lo, 0, None), now + hi
                out[f"{pre}_persistence_count_coverage"] = float(np.mean(((y >= lower) & (y <= upper))[known]))
                out[f"{pre}_persistence_count_interval_width"] = float(np.mean((upper - lower)[known]))
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in out.items()}


def _quantiles(resid: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(resid, INTERVAL[0])), float(np.quantile(resid, INTERVAL[1]))


def _coverage_other_days(y: np.ndarray, pred: np.ndarray, day: np.ndarray) -> dict[str, float]:
    """Coverage and width of the validation interval, each day scored with the residuals of the
    other days only (the served interval uses all days, so its own coverage would be in-sample)."""
    inside, width = np.zeros(len(y)), np.zeros(len(y))
    for d in np.unique(day):
        at = day == d
        if at.all():
            return {}
        lo, hi = _quantiles((y - pred)[~at])
        lower, upper = np.clip(pred[at] + lo, 0, None), pred[at] + hi
        inside[at], width[at] = (y[at] >= lower) & (y[at] <= upper), upper - lower
    return {"coverage_other_days": float(inside.mean()), "interval_width_other_days": float(width.mean())}


def _count_errors(part: dict[str, Any], fs: features.FeatureSet, mask: np.ndarray, tz: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Validation errors of the count model and of persistence on the rows where both exist, by
    local day, and the coverage of both intervals."""
    y, now = fs.count[mask].to_numpy(), fs.persistence["count_now"][mask].to_numpy(dtype=float)
    pred = algorithms.count_pred(part["count"], fs.X[mask])
    day = pd.DatetimeIndex(fs.meta["issue"][mask]).tz_convert(tz).strftime("%Y-%m-%d").to_numpy()
    both = ~np.isnan(pred) & ~np.isnan(now)
    y, now, pred, day = y[both], now[both], pred[both], day[both]
    part["persistence_q"] = _quantiles(y - now) if len(y) else None
    extra = {f"count_{k}": v for k, v in _coverage_other_days(y, pred, day).items()}
    extra |= {f"persistence_count_{k}": v for k, v in _coverage_other_days(y, now, day).items()}
    return pd.DataFrame({"model": np.abs(y - pred), "persistence": np.abs(y - now)}, index=day), extra


def _count_serving(errors: dict[int, pd.DataFrame]) -> dict[str, Any]:
    """The protocol's rule: the model is served only if its MAE, averaged over the horizons, is
    lower than that of persistence. The interval of the difference resamples whole days."""
    model, persistence = (float(np.mean([e[c].mean() for e in errors.values()])) for c in ("model", "persistence"))
    mean, low, high = uncertainty.day_bootstrap({h: e["model"] - e["persistence"] for h, e in errors.items()})
    return {"count_served": "MODEL" if model < persistence else "PERSISTENCE", "val_count_mean_mae": model,
            "val_persistence_count_mean_mae": persistence, "val_count_minus_persistence": mean,
            "val_count_minus_persistence_low": low, "val_count_minus_persistence_high": high,
            "val_count_days": len(set().union(*(e.index for e in errors.values())))}


def train(payload: dict[str, Any], job_id: str | None = None, progress: Progress | None = None) -> dict[str, Any]:
    s = spec(payload)
    report = progress or (lambda f, m: None)
    started = time.time()
    with db.connect() as conn:
        info = building_info(conn, s["building_id"])
        tr_start, tr_end = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        frames = load_zones(conn, s["building_id"], info.zones, tr_start - LOOKBACK, va_end)
        holidays = load_holidays(conn, info.timezone)
    report(0.1, f"loaded {len(frames)} zones")
    train_frames = {z: f[f.index < tr_end] for z, f in frames.items()}
    sensors = features.available_sensors(train_frames, info.sensors, s["feature_set"])
    in_training = {z: f[f.index >= tr_start] for z, f in train_frames.items()}
    inputs, left_out = features.calendar_inputs(s["feature_set"], in_training, holidays, info.timezone)
    temperatures, no_temperature = features.available_temperatures(s["feature_set"], in_training)
    inputs, left_out = {**inputs, "temperatures": temperatures,
                        "sequence": bool({s["algorithm"], s["count_algorithm"]} & set(deep.KINDS))}, {**left_out, **no_temperature}
    bundle: dict[str, Any] = {"spec": s, "zones": info.zones, "timezone": info.timezone, "has_count": info.has_count,
                              "sensors": sensors, "inputs": inputs, "models": {}, "profile": {}}
    metrics: dict[str, Any] = {"kind": "occupancy", "has_count": info.has_count, "zones": len(info.zones)}
    if left_out:
        metrics["left_out"] = left_out
    count_errors: dict[int, pd.DataFrame] = {}
    for i, h in enumerate(s["horizons"], 1):
        fs = features.for_model(bundle, frames, h, holidays)
        tr, va = rows(fs, tr_start, tr_end), rows(fs, va_start, va_end)
        tr_p, va_p = tr & fs.presence.notna().to_numpy(), va & fs.presence.notna().to_numpy()
        if tr_p.sum() < MIN_TRAIN_ROWS or va_p.sum() < MIN_VALIDATION_ROWS:
            raise ApiError("VALIDATION_FAILED", f"too little measured occupancy for horizon {h} min: "
                                                f"{tr_p.sum()} train, {va_p.sum()} validation rows")
        issue = fs.meta["issue"]
        presence, fit_info = algorithms.fit_presence(s["algorithm"], fs.X[tr_p], fs.presence[tr_p].to_numpy(),
                                                     issue[tr_p].reset_index(drop=True), h, s["hyper"])
        part = {"presence": presence, "count": None, "count_q": None, "columns": list(fs.X.columns)}
        tr_c, va_c = tr & fs.count.notna().to_numpy(), va & fs.count.notna().to_numpy()
        if info.has_count and (tr_c.sum() < MIN_TRAIN_ROWS or va_c.sum() < MIN_VALIDATION_ROWS):
            # presence is still modelled; the count model and its interval are not
            log.warning("h=%s: count model skipped (%s train, %s validation count rows)", h, tr_c.sum(), va_c.sum())
            fit_info["count_skipped"] = 1
        elif info.has_count:
            same = s["count_algorithm"] == s["algorithm"]
            first = presence   # two_stage: both stages use count_algorithm
            if s["count_method"] == "two_stage" and not same:
                first, _ = algorithms.fit_presence(s["count_algorithm"], fs.X[tr_p], fs.presence[tr_p].to_numpy(),
                                                   issue[tr_p].reset_index(drop=True), h, {})
            count, count_info = algorithms.fit_count(
                s["count_algorithm"], fs.X[tr_c], fs.count[tr_c].to_numpy(), issue[tr_c].reset_index(drop=True), h,
                s["hyper"] if same else {}, method=s["count_method"], presence=first)
            resid = fs.count[va_c].to_numpy() - algorithms.count_pred(count, fs.X[va_c])
            part.update(count=count, count_q=_quantiles(resid[~np.isnan(resid)]))
            count_errors[h], coverage = _count_errors(part, fs, va_c, info.timezone)
            metrics.update({f"val_h{h}_{k}": v for k, v in coverage.items()})
            fit_info.update(count_info)
        bundle["models"][h] = part
        bundle["profile"][h] = profile_table(fs, tr, info.timezone)
        metrics.update(scores(bundle, h, fs, va, "val", with_coverage=False))
        metrics.update({f"fit_h{h}_{k}": v for k, v in fit_info.items()})
        metrics[f"train_h{h}_rows"] = int(tr_p.sum())
        report(0.1 + 0.8 * i / len(s["horizons"]), f"h={h} val Brier {metrics.get(f'val_h{h}_presence_brier')}")
    if count_errors:
        metrics.update(_count_serving(count_errors), count_method=s["count_method"], count_algorithm=s["count_algorithm"])
        bundle["count_served"] = metrics["count_served"]
    metrics["train_seconds"] = round(time.time() - started, 1)
    version = f"{s['algorithm']}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:8]}"
    with db.connect() as conn:
        row = registry.save(conn, SERVICE, bundle, building_id=s["building_id"], dataset_id=info.dataset_id,
                            algorithm=s["algorithm"], name=f"{s['building_id']}-occupancy-{s['feature_set'].lower()}",
                            version=version, feature_set=s["feature_set"], metrics=metrics,
                            config={k: v for k, v in s.items() if k != "building_id"}, split="validation", job_id=job_id)
    return registry.summary(row)


def evaluate(model_ids: Any, split: Any = DEFAULT_SPLIT, progress: Progress | None = None) -> dict[str, Any]:
    """Scores models on a split and stores the metrics on the model (prefix '<split>_'). Count
    interval coverage only on test: on validation it is in-sample by construction (training stores a
    validation coverage in which each day is scored with the other days' residuals)."""
    name = check_evaluate(model_ids, split)
    with db.connect() as conn:
        scoring_guard.check(conn, model_ids, name)
    report = progress or (lambda f, m: None)
    results = []
    for i, model_id in enumerate(model_ids, 1):
        with db.connect() as conn:
            row = registry.get(conn, SERVICE, model_id)
            if (row["metrics"] or {}).get("kind") != "occupancy":
                raise ApiError("VALIDATION_FAILED", f"model {model_id} is not an occupancy model")
            bundle = registry.load(row)
            s = bundle["spec"]
            info = building_info(conn, s["building_id"])
            start, end = window(info.split, name)
            frames = load_zones(conn, s["building_id"], bundle["zones"], start - LOOKBACK, end)
            holidays = load_holidays(conn, bundle["timezone"])
        out: dict[str, Any] = {}
        for h in bundle["models"]:
            fs = features.for_model(bundle, frames, h, holidays)
            out.update(scores(bundle, h, fs, rows(fs, start, end), name, with_coverage=name == "test"))
        with db.connect() as conn:
            scoring_guard.store(conn, model_id, name, out)
        results.append({"model_id": model_id, "split": name, "metrics": out})
        report(i / len(model_ids), f"evaluated {model_id}")
    return {"results": results}

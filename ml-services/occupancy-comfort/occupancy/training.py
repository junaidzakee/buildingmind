"""Training and evaluation of zone occupancy models on the dataset's own split.

Protocol (same as S1 after its review):
- fit on train rows only;
- validation scores the model (model selection) and calibrates the count interval;
- test is read only by `evaluate`.
A row belongs to a split only if its issue time AND its target time lie inside it.

Every score is reported next to three baselines on the same rows: persistence (occupancy now),
same time yesterday, and the training-period profile (mean by zone, weekday/weekend and time
of day of the target).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb

from bm_common import db, registry, validation
from bm_common.metrics import classification_report, mae, rmse
from bm_common.problems import ApiError
from occupancy import FEATURE_SETS, HORIZONS, SERVICE, algorithms, features
from occupancy.data import LOOKBACK, building_info, load_zones, window

log = logging.getLogger("bm.occupancy")
Progress = Callable[[float, str], None]
SPLITS = {"default": "validation", "validation": "validation", "test": "test"}
INTERVAL = (0.05, 0.95)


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
            "hyper": config}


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
    """Training-period mean presence and count by zone, weekday/weekend and time of day."""
    keys = _slot(fs.meta[mask], tz)
    table = keys.assign(presence=fs.presence[mask].to_numpy(), count=fs.count[mask].to_numpy())
    return {"by_slot": table.groupby(["zone", "weekend", "slot"])[["presence", "count"]].mean(),
            "by_zone": table.groupby("zone")[["presence", "count"]].mean()}


def profile_predict(profile: dict[str, Any], meta: pd.DataFrame, tz: str) -> pd.DataFrame:
    keys = _slot(meta, tz)
    idx = pd.MultiIndex.from_frame(keys)
    out = profile["by_slot"].reindex(idx).reset_index(drop=True)
    fallback = profile["by_zone"].reindex(keys["zone"]).reset_index(drop=True)
    return out.fillna(fallback)


def scores(bundle: dict[str, Any], h: int, fs: features.FeatureSet, mask: np.ndarray, prefix: str,
           with_coverage: bool) -> dict[str, float]:
    """Model and baseline metrics on the masked rows (presence and, where measured, count)."""
    part = bundle["models"][h]
    X = fs.X[mask].reindex(columns=part["columns"])
    meta, naive = fs.meta[mask], fs.persistence[mask]
    prof = profile_predict(bundle["profile"][h], meta, bundle["timezone"])
    out: dict[str, float] = {}
    yp = fs.presence[mask].to_numpy()
    has_p = ~np.isnan(yp)
    if has_p.sum():
        prob = algorithms.presence_prob(part["presence"], X[has_p])
        candidates = {"presence": prob, "persistence_presence": naive["presence_now"].to_numpy()[has_p],
                      "yesterday_presence": naive["presence_yesterday"].to_numpy()[has_p],
                      "profile_presence": prof["presence"].to_numpy()[has_p]}
        for name, p in candidates.items():
            for k, v in classification_report(yp[has_p], p).items():
                out[f"{prefix}_h{h}_{name}_{k}"] = v
    yc = fs.count[mask].to_numpy()
    has_c = ~np.isnan(yc)
    if part.get("count") is not None and has_c.sum():
        pred = algorithms.count_pred(part["count"], X[has_c])
        for name, p in {"count": pred, "persistence_count": naive["count_now"].to_numpy()[has_c],
                        "yesterday_count": naive["count_yesterday"].to_numpy()[has_c],
                        "profile_count": prof["count"].to_numpy()[has_c]}.items():
            out[f"{prefix}_h{h}_{name}_mae"] = mae(yc[has_c], p)
            out[f"{prefix}_h{h}_{name}_rmse"] = rmse(yc[has_c], p)
        out[f"{prefix}_h{h}_count_n"] = float(has_c.sum())
        if with_coverage:
            lo, hi = part["count_q"]
            lower, upper = np.clip(pred + lo, 0, None), pred + hi
            out[f"{prefix}_h{h}_count_coverage"] = float(np.mean((yc[has_c] >= lower) & (yc[has_c] <= upper)))
            out[f"{prefix}_h{h}_count_interval_width"] = float(np.mean(upper - lower))
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in out.items()}


def train(payload: dict[str, Any], job_id: str | None = None, progress: Progress | None = None) -> dict[str, Any]:
    s = spec(payload)
    report = progress or (lambda f, m: None)
    started = time.time()
    with db.connect() as conn:
        info = building_info(conn, s["building_id"])
        tr_start, tr_end = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        frames = load_zones(conn, s["building_id"], info.zones, tr_start - LOOKBACK, va_end)
    report(0.1, f"loaded {len(frames)} zones")
    bundle: dict[str, Any] = {"spec": s, "zones": info.zones, "timezone": info.timezone, "has_count": info.has_count,
                              "sensors": info.sensors, "models": {}, "profile": {}}
    metrics: dict[str, Any] = {"kind": "occupancy", "has_count": info.has_count, "zones": len(info.zones)}
    for i, h in enumerate(s["horizons"], 1):
        fs = features.build(frames, info.zones, h, s["feature_set"], info.timezone, info.has_count, info.sensors)
        tr, va = rows(fs, tr_start, tr_end), rows(fs, va_start, va_end)
        tr_p, va_p = tr & fs.presence.notna().to_numpy(), va & fs.presence.notna().to_numpy()
        if tr_p.sum() < 500 or va_p.sum() < 50:
            raise ApiError("VALIDATION_FAILED", f"too little measured occupancy for horizon {h} min: "
                                                f"{tr_p.sum()} train, {va_p.sum()} validation rows")
        issue = fs.meta["issue"]
        presence, fit_info = algorithms.fit_presence(s["algorithm"], fs.X[tr_p], fs.presence[tr_p].to_numpy(),
                                                     issue[tr_p].reset_index(drop=True), h, s["hyper"])
        part = {"presence": presence, "count": None, "count_q": None, "columns": list(fs.X.columns)}
        if info.has_count:
            tr_c, va_c = tr & fs.count.notna().to_numpy(), va & fs.count.notna().to_numpy()
            count, count_info = algorithms.fit_count(s["algorithm"], fs.X[tr_c], fs.count[tr_c].to_numpy(),
                                                     issue[tr_c].reset_index(drop=True), h, s["hyper"])
            resid = fs.count[va_c].to_numpy() - algorithms.count_pred(count, fs.X[va_c])
            part.update(count=count, count_q=(float(np.quantile(resid, INTERVAL[0])), float(np.quantile(resid, INTERVAL[1]))))
            fit_info.update(count_info)
        bundle["models"][h] = part
        bundle["profile"][h] = profile_table(fs, tr, info.timezone)
        metrics.update(scores(bundle, h, fs, va, "val", with_coverage=False))
        metrics.update({f"fit_h{h}_{k}": v for k, v in fit_info.items()})
        metrics[f"train_h{h}_rows"] = int(tr_p.sum())
        report(0.1 + 0.8 * i / len(s["horizons"]), f"h={h} val Brier {metrics.get(f'val_h{h}_presence_brier')}")
    metrics["train_seconds"] = round(time.time() - started, 1)
    version = f"{s['algorithm']}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
    with db.connect() as conn:
        row = registry.save(conn, SERVICE, bundle, building_id=s["building_id"], dataset_id=info.dataset_id,
                            algorithm=s["algorithm"], name=f"{s['building_id']}-occupancy-{s['feature_set'].lower()}",
                            version=version, feature_set=s["feature_set"], metrics=metrics,
                            config={k: v for k, v in s.items() if k != "building_id"}, split="validation", job_id=job_id)
    return registry.summary(row)


def evaluate(model_ids: Any, split: Any = "test", progress: Progress | None = None) -> dict[str, Any]:
    """Scores models on a split and stores the metrics on the model (prefix '<split>_'). Count
    interval coverage only on test: on validation it is in-sample by construction."""
    name = check_evaluate(model_ids, split)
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
        out: dict[str, Any] = {}
        for h in bundle["models"]:
            fs = features.build(frames, bundle["zones"], h, s["feature_set"], bundle["timezone"], bundle["has_count"],
                                bundle["sensors"])
            out.update(scores(bundle, h, fs, rows(fs, start, end), name, with_coverage=name == "test"))
        with db.connect() as conn:
            conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s", (Jsonb(out), model_id))
        results.append({"model_id": model_id, "split": name, "metrics": out})
        report(i / len(model_ids), f"evaluated {model_id}")
    return {"results": results}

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
from forecasting import CONTEXT_SETS, HORIZONS, TARGETS, algorithms, features, registry
from forecasting.data import LOOKAHEAD, LOOKBACK, building_info, load_frame, window

log = logging.getLogger("bm.forecasting")
Progress = Callable[[float, str], None]


def _spec(payload: dict[str, Any]) -> dict[str, Any]:
    config = dict(payload.get("config") or {})
    spec = {
        "building_id": payload.get("building_id"),
        "algorithm": payload.get("algorithm"),
        "target": config.pop("target", "electric_power_total"),
        "context_set": config.pop("context_set", "ENERGY_WEATHER_OCCUPANCY"),
        "horizons": [int(h) for h in config.pop("horizons", HORIZONS)],
        "hyper": config,
    }
    errors = []
    if not spec["building_id"]:
        errors.append({"field": "building_id", "message": "required"})
    if spec["algorithm"] not in algorithms.ALGORITHMS:
        errors.append({"field": "algorithm", "message": f"one of {list(algorithms.ALGORITHMS)}"})
    if spec["target"] not in TARGETS:
        errors.append({"field": "config.target", "message": f"one of {list(TARGETS)}"})
    if spec["context_set"] not in CONTEXT_SETS:
        errors.append({"field": "config.context_set", "message": f"one of {list(CONTEXT_SETS)}"})
    if not spec["horizons"] or any(h not in HORIZONS for h in spec["horizons"]):
        errors.append({"field": "config.horizons", "message": f"subset of {list(HORIZONS)}"})
    if errors:
        raise ApiError("VALIDATION_FAILED", "Invalid training request", errors=errors)
    return spec


def _rows(fs: features.FeatureSet, start: pd.Timestamp, end: pd.Timestamp, require_y: bool = True):
    mask = (fs.X.index >= start) & (fs.X.index < end)
    if require_y:
        mask &= fs.y.notna().to_numpy()
    return fs.X[mask], fs.y[mask], fs.naive[mask]


def train(payload: dict[str, Any], job_id: str | None = None, progress: Progress | None = None) -> dict[str, Any]:
    spec = _spec(payload)
    report = progress or (lambda f, m: None)
    started = time.time()
    with db.connect() as conn:
        info = building_info(conn, spec["building_id"], spec["target"])
        tr_start, tr_end = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        frame = load_frame(conn, spec["building_id"], (tr_start - LOOKBACK).to_pydatetime(),
                           (va_end + LOOKAHEAD).to_pydatetime())
    report(0.1, f"loaded {len(frame)} rows x {frame.shape[1]} series")

    bundle: dict[str, Any] = {"spec": spec, "models": {}, "columns": {}, "residual_q": {}, "residual_std": {},
                              "timezone": info.timezone}
    metrics: dict[str, Any] = {"target": spec["target"]}
    source, assumptions = None, []
    for i, h in enumerate(spec["horizons"], 1):
        fs = features.build(frame, spec["target"], h, spec["context_set"], info.timezone, info.holidays)
        source, assumptions = fs.occupancy_source, fs.assumptions
        X, y, _ = _rows(fs, tr_start, tr_end)
        Xv, yv, nv = _rows(fs, va_start, va_end)
        if len(X) < 1000 or len(Xv) < 100:
            raise ApiError("VALIDATION_FAILED", f"too little data for horizon {h} min: {len(X)} train, {len(Xv)} validation rows")
        model = algorithms.fit(spec["algorithm"], X, y, Xv, yv, spec["hyper"])
        pred = model.predict(Xv)
        resid = yv.to_numpy() - pred
        bundle["models"][h] = model
        bundle["columns"][h] = list(X.columns)
        bundle["residual_q"][h] = (float(np.quantile(resid, 0.05)), float(np.quantile(resid, 0.95)))
        bundle["residual_std"][h] = float(np.std(resid))
        for k, v in regression_report(yv, pred, nv).items():
            if isinstance(v, (int, float)):
                metrics[f"val_h{h}_{k}"] = v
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


def evaluate(model_ids: list[str], split: str = "test", progress: Progress | None = None) -> dict[str, Any]:
    """Scores existing models on a split and stores the metrics on the model (prefix '<split>_')."""
    report = progress or (lambda f, m: None)
    results = []
    for i, model_id in enumerate(model_ids, 1):
        with db.connect() as conn:
            row = registry.get(conn, model_id)
            bundle = registry.load(row)
            spec = bundle["spec"]
            info = building_info(conn, spec["building_id"], spec["target"])
            name = "validation" if split in ("default", "validation") else split
            start, end = window(info.split, name)
            frame = load_frame(conn, spec["building_id"], (start - LOOKBACK).to_pydatetime(), (end + LOOKAHEAD).to_pydatetime())
        scores: dict[str, Any] = {}
        for h, model in bundle["models"].items():
            fs = features.build(frame, spec["target"], h, spec["context_set"], info.timezone, info.holidays)
            X, y, naive = _rows(fs, start, end)
            pred = model.predict(X[bundle["columns"][h]])
            for k, v in regression_report(y, pred, naive).items():
                if isinstance(v, (int, float)):
                    scores[f"{name}_h{h}_{k}"] = v
        with db.connect() as conn:
            conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s", (Jsonb(scores), model_id))
        results.append({"model_id": model_id, "split": name, "metrics": scores})
        report(i / len(model_ids), f"evaluated {model_id}")
    return {"results": results}

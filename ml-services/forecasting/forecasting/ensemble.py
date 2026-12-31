"""Validation-selected ensemble (S1 phase C: day-ahead improvement chosen on validation only).

    python -m forecasting.experiments ensemble --building b-umar --target electric_power_total \
        --context ENERGY_WEATHER

For each horizon, the registered models of one building, target and context set are ranked by
their validation MAE, and the average of the best k (k in 1..5) is scored on the validation
year. The k with the lowest validation MAE is kept (the smaller k on a tie; k = 1 means no
ensemble helps). The ensemble is registered as an ordinary model (algorithm `ensemble`) with
its members' fitted models inside its artefact, so serving, intervals and evaluation work
unchanged; it is then scored once on the test year like every other model.

Nothing is refitted and the test year is never read here. The ranking and k are both chosen on
the validation year, so its validation MAE is slightly optimistic; the test year is the honest
check. One candidate per algorithm: the ACTIVE one, else the oldest READY one.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from bm_common import db
from bm_common.metrics import regression_report
from forecasting import HVAC_CONTEXTS, HORIZONS, features, intervals, registry
from forecasting.data import LOOKBACK, building_info, load_frame, window
from forecasting.training import _rows, clip

log = logging.getLogger("bm.forecasting.ensemble")

K_CHOICES = (1, 2, 3, 4, 5)
ALGORITHM = "ensemble"


class AveragingRegressor:
    """Mean of member predictions; each member reads its own columns of a shared feature row."""

    def __init__(self, members: list[tuple[Any, list[str]]]):
        self.members = members

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([np.asarray(m.predict(X[cols]), dtype=float) for m, cols in self.members], axis=0)


def candidates(conn, building_id: str, target: str, context_set: str) -> list[dict[str, Any]]:
    return conn.execute(f"""SELECT DISTINCT ON (algorithm) {registry.SUMMARY_COLUMNS}, artefact_uri, artefact_sha256
                              FROM ml.model
                             WHERE module = %s AND building_id = %s AND feature_set = %s AND algorithm <> %s
                               AND status IN ('READY', 'ACTIVE') AND metrics ->> 'target' = %s
                             ORDER BY algorithm, (status = 'ACTIVE') DESC, created_at""",
                        (registry.SERVICE, building_id, context_set, ALGORITHM, target)).fetchall()


def build(building_id: str, target: str, context_set: str, horizons: tuple[int, ...] = tuple(HORIZONS),
          k_choices: tuple[int, ...] = K_CHOICES) -> dict[str, Any]:
    started = time.time()
    with db.connect() as conn:
        info = building_info(conn, building_id, target)
        rows = candidates(conn, building_id, target, context_set)
        tr_start, tr_end = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        frame = load_frame(conn, building_id, (va_start - LOOKBACK).to_pydatetime(), va_end.to_pydatetime(),
                           hvac=context_set in HVAC_CONTEXTS)
    if len(rows) < 2:
        raise ValueError(f"need at least two candidate models, found {len(rows)}")
    bundles = {r["model_id"]: registry.load(r) for r in rows}
    by_id = {r["model_id"]: r for r in rows}
    steps = max(b.get("sequence_steps", 0) for b in bundles.values())
    first = by_id[rows[0]["model_id"]]
    out: dict[str, Any] = {"spec": {"building_id": building_id, "algorithm": ALGORITHM, "target": target,
                                    "context_set": context_set, "horizons": list(horizons), "hyper": {}},
                           "models": {}, "columns": {}, "residual_q": {}, "residual_std": {}, "timezone": info.timezone,
                           "fit_end": tr_end, "sequence_steps": steps,
                           "interval": {"method": "rolling", "days": intervals.ROLLING_DAYS, "level": intervals.LEVEL}}
    metrics: dict[str, Any] = {"target": target, "target_nonnegative": (first["metrics"] or {}).get("target_nonnegative")}
    members_by_h: dict[str, list[str]] = {}
    for h in horizons:
        usable = [m for m in by_id if h in bundles[m]["models"]]
        if len(usable) < 2:
            raise ValueError(f"an ensemble at h={h} needs at least two candidate models with that horizon, "
                             f"found {len(usable)}")
        fs = features.build(frame, target, h, context_set, info.timezone, info.holidays, steps)
        Xv, yv, nv = _rows(fs, va_start, va_end, h)
        assert (Xv.index + pd.Timedelta(minutes=h)).max() < va_end, "ensemble selection reached the test year"
        preds = {m: np.asarray(bundles[m]["models"][h].predict(Xv[bundles[m]["columns"][h]]), dtype=float) for m in usable}
        y = yv.to_numpy()
        ranked = sorted(usable, key=lambda m: float(np.mean(np.abs(y - clip(by_id[m], preds[m])))))
        scores = {}
        for k in k_choices:
            if k <= len(ranked):
                scores[k] = float(np.mean(np.abs(y - clip(first, np.mean([preds[m] for m in ranked[:k]], axis=0)))))
        k_best = min(scores, key=lambda k: (scores[k], k))
        chosen = ranked[:k_best]
        model = AveragingRegressor([(bundles[m]["models"][h], bundles[m]["columns"][h]) for m in chosen])
        cols = list(dict.fromkeys(c for m in chosen for c in bundles[m]["columns"][h]))
        pred = model.predict(Xv[cols])
        resid = y - pred
        out["models"][h], out["columns"][h] = model, cols
        out["residual_q"][h] = (float(np.quantile(resid, intervals.Q_LOW)), float(np.quantile(resid, intervals.Q_HIGH)))
        out["residual_std"][h] = float(np.std(resid))
        for k, v in regression_report(yv, clip(first, pred), nv).items():
            if isinstance(v, (int, float)):
                metrics[f"val_h{h}_{k}"] = v
        metrics[f"ens_h{h}_k"] = k_best
        for k, v in scores.items():
            metrics[f"ens_h{h}_val_mae_k{k}"] = v
        members_by_h[str(h)] = [f"{by_id[m]['algorithm']}:{m}" for m in chosen]
        log.info("%s %s h=%s: k=%d (%s) val MAE %.4f; single best %.4f", building_id, context_set, h, k_best,
                 ", ".join(by_id[m]["algorithm"] for m in chosen), scores[k_best], scores[1])
    metrics["train_seconds"] = round(time.time() - started, 1)
    metrics["occupancy_source"] = (first["metrics"] or {}).get("occupancy_source")
    out["members"] = members_by_h
    version = f"{ALGORITHM}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
    with db.connect() as conn:
        row = registry.save(conn, out, building_id=building_id, dataset_id=first["dataset_id"], algorithm=ALGORITHM,
                            name=f"{building_id}-{target}-{context_set.lower()}", version=version, feature_set=context_set,
                            metrics=metrics, config={"members": members_by_h, "k_choices": list(k_choices)},
                            split="validation", job_id=None)
    return registry.summary(row) | {"members": members_by_h}

"""Does a context set improve on another one? Registered models compared on validation (research doc section 15).

    python -m forecasting.experiments compare --building b-solace --target electric_power_gross \\
        --base ENERGY_WEATHER_KNOWN --context ENERGY_WEATHER_KNOWN_HVAC

Every algorithm registered with both sets is compared with itself on identical rows, and the best model of the
new set (lowest validation MAE at 15 min, ensembles excluded) with the ACTIVE model. The test year is never loaded.
Results are stored on the new set's models (metrics prefix cmp_).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb

from bm_common import db
from forecasting import HORIZONS, HVAC_CONTEXTS, features, registry
from forecasting.backtest import _daily, diebold_mariano, holm
from forecasting.data import LOOKBACK, building_info, load_frame, window
from forecasting.ensemble import candidates
from forecasting.training import _rows, clip

log = logging.getLogger("bm.forecasting.compare")


def _errors(row: dict[str, Any], frame: pd.DataFrame, info, start: pd.Timestamp, end: pd.Timestamp) -> dict[int, pd.Series]:
    bundle = registry.load(row)
    out = {}
    for h, model in bundle["models"].items():
        fs = features.build(frame, bundle["spec"]["target"], h, bundle["spec"]["context_set"], info.timezone, info.holidays,
                            bundle.get("sequence_steps", 0))
        X, y, _ = _rows(fs, start, end, h)
        out[h] = pd.Series(np.abs(y.to_numpy() - clip(row, model.predict(X[bundle["columns"][h]]))), index=X.index)
    return out


def _against(new: dict[int, pd.Series], old: dict[int, pd.Series]) -> dict[int, dict[str, float]]:
    out = {}
    for h in (h for h in HORIZONS if h in new and h in old):
        if not new[h].index.equals(old[h].index):
            raise RuntimeError(f"the two models were not scored on the same rows at h={h}")
        out[h] = {"mae": float(new[h].mean()), "base_mae": float(old[h].mean()),
                  "change_pct": float(100 * (new[h].mean() / old[h].mean() - 1)),
                  "dm_p": diebold_mariano(_daily(new[h] - old[h]).to_numpy())[1]}
    return out


def run(building_id: str, target: str, base: str, context_set: str) -> dict[str, Any]:
    with db.connect() as conn:
        info = building_info(conn, building_id, target)
        start, end = window(info.split, "validation")
        frame = load_frame(conn, building_id, (start - LOOKBACK).to_pydatetime(), end.to_pydatetime(),
                           hvac=bool(HVAC_CONTEXTS & {base, context_set}))
        old = {r["algorithm"]: r for r in candidates(conn, building_id, target, base)}
        new = {r["algorithm"]: r for r in candidates(conn, building_id, target, context_set)}
        active = registry.find(conn, building_id, target, None)
    both = [a for a in new if a in old]
    if not both:
        raise ValueError(f"no algorithm is registered with both {base} and {context_set}")
    errors = {a: _errors(new[a], frame, info, start, end) for a in both}
    result = {a: _against(errors[a], _errors(old[a], frame, info, start, end)) for a in both}
    for h in HORIZONS:
        named = [a for a in both if h in result[a]]
        for a, p in zip(named, holm([result[a][h]["dm_p"] for a in named])):
            result[a][h]["dm_p_holm"] = p
    best = min(both, key=lambda a: errors[a][min(errors[a])].mean())
    against_active = _against(errors[best], _errors(active, frame, info, start, end))
    with db.connect() as conn:
        for a in both:
            m = {f"cmp_h{h}_{k}": v for h, r in result[a].items() for k, v in r.items() if np.isfinite(v)}
            if a == best:
                m |= {f"cmp_active_h{h}_{k}": v for h, r in against_active.items() for k, v in r.items() if np.isfinite(v)}
            conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s",
                         (Jsonb(m | {"cmp_base": base}), new[a]["model_id"]))
    for a in sorted(both):
        for h, r in result[a].items():
            log.info("%-9s %-13s h%-4d MAE %.4f against %.4f (%+.1f%%, p %.3f, Holm %.3f)", building_id, a, h, r["mae"],
                     r["base_mae"], r["change_pct"], r["dm_p"], r["dm_p_holm"])
    for h, r in against_active.items():
        log.info("%-9s best new (%s) against ACTIVE (%s) h%-4d MAE %.4f against %.4f (%+.1f%%, p %.3f)", building_id, best,
                 active["algorithm"], h, r["mae"], r["base_mae"], r["change_pct"], r["dm_p"])
    return {"algorithms": result, "best": best, "active": active["algorithm"], "against_active": against_active}

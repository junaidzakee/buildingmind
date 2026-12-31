"""Rolling-origin evaluation with several seeds and a significance test (S1 phase C).

    python -m forecasting.experiments backtest --building b-umar --target electric_power_total

The registered models are fitted once on the training split and scored once on validation, so
small differences between them could be luck: of one split, or of one random seed. This
module refits every algorithm from several forecast origins and with several seeds, and tests
whether the differences are larger than that noise.

Protocol (fixed before any backtest was run; the scope bullet was added 20 minutes after the
ENERGY_WEATHER runs started and before any run finished):
- Origins split the validation year into `folds` equal blocks (whole days). Fold k fits on all
  training-split rows plus the validation rows before origin k, and scores the block that
  follows. Labels never cross an origin (the same purge as between splits). Fold 0 is the
  registered models' own setting: fit on the training split, score the first block.
- **The test year is never loaded:** data end at the validation split's end.
- Every algorithm uses its default hyperparameters, as the registered models do. Seeds
  42, 43, 44 for the stochastic algorithms (random forest, XGBoost, deep models); ridge
  regression is deterministic and fitted once.
- Loss: absolute error per row, averaged over seeds (the algorithm's expected error under
  seed randomness). CV MAE pools all folds.
- Scope (fixed 2026-12-22 21:23 UTC, before any backtest finished, approved by the project owner to save
  laptop time): the deep models (lstm, gru, cnn_lstm, transformer) are backtested on
  ENERGY_WEATHER only, on all three buildings; the classical models (linear, random forest,
  XGBoost) on all three specification context sets. Reason: in the phase A/B ablation the
  context set barely changed deep-model accuracy, and ENERGY_WEATHER is the set the unchanged
  selection rule picked for the deep models on all three buildings. The best-deep vs
  best-classical comparison is therefore made on ENERGY_WEATHER; the deep models are not
  cross-validated on ENERGY_ONLY or ENERGY_WEATHER_OCCUPANCY.
- Significance: Diebold-Mariano test on daily mean loss differences against the algorithm with
  the lowest CV MAE, with Newey-West variance (lag = floor(days^(1/3))), the Harvey et al.
  small-sample correction and Student-t p-values (two-sided); Holm correction over the
  comparisons of one building and horizon. One planned comparison more (unadjusted): the best
  deep model against the best classical one. The HLN horizon is set to the Newey-West lag,
  which is slightly conservative for daily losses. The tests are conditional on the seeds used
  (seed-averaged losses), so seed-to-seed variance is not in the p-values; per-seed pooled MAE
  is stored (`seed_mae`) to judge it. The best is chosen on the same data it is tested
  against, so p-values against it are optimistic; days weigh equally in the test.

Results go into the metrics of the matching registered models (prefix `cv_`; READY or ACTIVE
models with the same building, target, algorithm and context set) and, with the daily loss
series, into a JSON file under the artefact root (forecasting/backtests/).
"""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb
from scipy import stats

from bm_common import db
from bm_common.settings import get_settings
from forecasting import HVAC_CONTEXTS, SERVICE, algorithms, deep, features
from forecasting.data import LOOKBACK, building_info, load_frame, window
from forecasting.training import _rows

log = logging.getLogger("bm.forecasting.backtest")

FOLDS = 4
SEEDS = (42, 43, 44)
HORIZONS = (15, 1440)
DETERMINISTIC = {"linear"}
CLASSICAL = ("linear", "random_forest", "xgboost")
PROTOCOL = "rolling-origin-v1"
SCOPE = ("deep models on ENERGY_WEATHER only; classical models on ENERGY_ONLY, ENERGY_WEATHER and "
         "ENERGY_WEATHER_OCCUPANCY (decided before results, to save laptop time)")


def origins(start: pd.Timestamp, end: pd.Timestamp, folds: int) -> list[pd.Timestamp]:
    """folds + 1 boundaries from start to end, on whole UTC days."""
    if folds < 1:
        raise ValueError("folds must be at least 1")
    step = (end - start) / folds
    cuts = [start] + [(start + k * step).floor("D") for k in range(1, folds)] + [end]
    if any(b <= a for a, b in zip(cuts, cuts[1:])):
        raise ValueError("validation split too short for this many folds")
    return cuts


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (NaN stays NaN)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    order = ok[np.argsort(p[ok])]
    running, m = 0.0, len(order)
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[j]))
        out[j] = running
    return out.tolist()


def diebold_mariano(daily_diff: np.ndarray) -> tuple[float, float]:
    """Two-sided DM test that the mean loss difference is zero. daily_diff = loss(A) - loss(B)
    per day; positive means A is worse. Newey-West long-run variance, Harvey-Leybourne-Newbold
    correction, Student-t with n - 1 degrees of freedom."""
    d = np.asarray(daily_diff, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 10:
        return float("nan"), float("nan")
    lag = int(math.floor(n ** (1 / 3)))
    dc = d - d.mean()
    lrv = float(np.dot(dc, dc) / n)
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * float(np.dot(dc[k:], dc[:-k]) / n)
    if lrv <= 0:
        return (0.0, 1.0) if abs(d.mean()) < 1e-15 else (float("inf") * np.sign(d.mean()), 0.0)
    dm = d.mean() / math.sqrt(lrv / n)
    dm *= math.sqrt((n + 1 - 2 * lag + lag * (lag - 1) / n) / n)
    return float(dm), float(2 * stats.t.sf(abs(dm), df=n - 1))


def _daily(loss: pd.Series) -> pd.Series:
    return loss.groupby(loss.index.floor("D")).mean()


def run(building_id: str, target: str, context_set: str, algorithm_names: list[str],
        horizons: tuple[int, ...] = HORIZONS, folds: int = FOLDS, seeds: tuple[int, ...] = SEEDS,
        configs: dict[str, dict[str, Any]] | None = None, store: bool = True) -> dict[str, Any]:
    configs = configs or {}
    started = time.time()
    with db.connect() as conn:
        info = building_info(conn, building_id, target)
        tr_start, _ = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        # never the test year: data stop at the end of validation
        frame = load_frame(conn, building_id, (tr_start - LOOKBACK).to_pydatetime(), va_end.to_pydatetime(),
                           hvac=context_set in HVAC_CONTEXTS)
    if frame.index.max() >= va_end:
        frame = frame[frame.index < va_end]
    cuts = origins(va_start, va_end, folds)

    results: dict[str, Any] = {"protocol": PROTOCOL, "scope": SCOPE, "building_id": building_id, "target": target,
                               "context_set": context_set, "folds": folds, "seeds": list(seeds),
                               "origins": [c.isoformat() for c in cuts], "algorithms": list(algorithm_names),
                               "configs": configs, "horizons": {}}
    for h in horizons:
        built: dict[int, features.FeatureSet] = {}
        loss: dict[str, list[pd.Series]] = {a: [] for a in algorithm_names}
        seed_mae: dict[str, dict[int, list[pd.Series]]] = {a: {} for a in algorithm_names}
        naive_loss: list[pd.Series] = []
        fold_mae: dict[str, list[float]] = {a: [] for a in algorithm_names}
        for k in range(folds):
            origin, stop = cuts[k], cuts[k + 1]
            for name in algorithm_names:
                config = configs.get(name, {})
                steps = algorithms.sequence_steps(name, config)
                if steps not in built:
                    built[steps] = features.build(frame, target, h, context_set, info.timezone, info.holidays, steps)
                fs = built[steps]
                X, y, _ = _rows(fs, tr_start, origin, h)
                Xe, ye, ne = _rows(fs, origin, stop, h)
                if (Xe.index + pd.Timedelta(minutes=h)).max() >= va_end:
                    raise RuntimeError("backtest label reached the test year")
                if name == algorithm_names[0]:
                    naive_loss.append((ye - ne).abs())
                per_seed = []
                for seed in ((seeds[0],) if name in DETERMINISTIC else seeds):
                    model, _ = algorithms.fit(name, X, y, config, h, seed=seed)
                    err = pd.Series(np.abs(ye.to_numpy() - model.predict(Xe)), index=Xe.index)
                    per_seed.append(err)
                    seed_mae[name].setdefault(seed, []).append(err)
                mean_err = pd.concat(per_seed, axis=1).mean(axis=1)
                loss[name].append(mean_err)
                fold_mae[name].append(float(mean_err.mean()))
                log.info("%s h=%s fold %d/%d %-13s MAE %.4f (%d seeds, %.0fs)", building_id, h, k + 1, folds,
                         name, fold_mae[name][-1], len(per_seed), time.time() - started)

        pooled = {a: pd.concat(v) for a, v in loss.items()}
        naive = pd.concat(naive_loss)
        cv_mae = {a: float(s.mean()) for a, s in pooled.items()}
        best = min(cv_mae, key=cv_mae.get)
        out: dict[str, Any] = {"best": best, "models": {}}
        others = [a for a in algorithm_names if a != best]
        raw = []
        for a in others:
            idx = pooled[a].index.intersection(pooled[best].index)
            diff = _daily(pooled[a].loc[idx] - pooled[best].loc[idx])
            raw.append(diebold_mariano(diff.to_numpy()))
        adjusted = holm([p for _, p in raw])
        for a in algorithm_names:
            seeds_pooled = [float(pd.concat(v).mean()) for v in seed_mae[a].values()]
            m = {"mae": cv_mae[a], "mase": cv_mae[a] / float(naive.loc[pooled[a].index].mean()),
                 "seed_mae": {str(s): float(pd.concat(v).mean()) for s, v in seed_mae[a].items()},
                 "mae_seed_sd": float(np.std(seeds_pooled, ddof=1)) if len(seeds_pooled) > 1 else 0.0,
                 "seeds": len(seeds_pooled), "fold_mae": fold_mae[a], "n": int(len(pooled[a])),
                 "rank": int(sorted(cv_mae.values()).index(cv_mae[a]) + 1)}
            if a != best:
                i = others.index(a)
                m.update(dm_stat_vs_best=raw[i][0], dm_p_vs_best=raw[i][1], dm_p_holm_vs_best=adjusted[i])
            out["models"][a] = m
        deep_names = [a for a in algorithm_names if a in deep.KINDS]
        classical = [a for a in algorithm_names if a in CLASSICAL]
        if deep_names and classical:
            bd = min(deep_names, key=cv_mae.get)
            bc = min(classical, key=cv_mae.get)
            idx = pooled[bd].index.intersection(pooled[bc].index)
            stat, p = diebold_mariano(_daily(pooled[bd].loc[idx] - pooled[bc].loc[idx]).to_numpy())
            out["deep_vs_classical"] = {"deep": bd, "classical": bc, "mae_deep": cv_mae[bd], "mae_classical": cv_mae[bc],
                                        "dm_stat": stat, "dm_p": p}
        out["daily_loss"] = {a: {d.strftime("%Y-%m-%d"): round(float(v), 6) for d, v in _daily(s).items()}
                             for a, s in pooled.items()}
        results["horizons"][str(h)] = out
    results["seconds"] = round(time.time() - started, 1)
    results["finished_at"] = datetime.now(timezone.utc).isoformat()
    if store:
        _store(results)
    return results


def _metrics_for(results: dict[str, Any], name: str) -> dict[str, Any]:
    m: dict[str, Any] = {"cv_protocol": results["protocol"], "cv_scope": results.get("scope", SCOPE),
                         "cv_folds": results["folds"],
                         "cv_finished_at": results["finished_at"]}
    for h, out in results["horizons"].items():
        p = f"cv_h{h}_"
        for k, v in out["models"][name].items():
            if k not in ("fold_mae", "seed_mae"):
                m[p + k] = v
        for i, v in enumerate(out["models"][name]["fold_mae"]):
            m[f"{p}fold{i}_mae"] = v
        m[p + "best"] = out["best"]
        if "deep_vs_classical" in out:
            m[p + "deep_vs_classical_p"] = out["deep_vs_classical"]["dm_p"]
    return m


def _store(results: dict[str, Any]) -> None:
    root = get_settings().artefact_root / SERVICE / "backtests"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    path = root / f"{results['building_id']}-{results['target']}-{results['context_set'].lower()}-{stamp}.json"
    path.write_text(json.dumps(results, indent=1, default=float))
    results["artefact"] = str(path.relative_to(get_settings().artefact_root))
    with db.connect() as conn:
        for name in results["algorithms"]:
            m = _metrics_for(results, name)
            m["cv_artefact"] = results["artefact"]
            m = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in m.items()}
            # replace, never merge, earlier cv_ keys: a re-run must not leave stale results behind
            conn.execute("""UPDATE ml.model
                               SET metrics = (SELECT coalesce(jsonb_object_agg(k, v), '{}'::jsonb)
                                                FROM jsonb_each(metrics) e(k, v) WHERE k NOT LIKE 'cv\\_%%') || %s
                             WHERE module = %s AND building_id = %s AND algorithm = %s AND feature_set = %s
                               AND status IN ('READY', 'ACTIVE') AND metrics ->> 'target' = %s""",
                         (Jsonb(m), SERVICE, results["building_id"], name, results["context_set"], results["target"]))

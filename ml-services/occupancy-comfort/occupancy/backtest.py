"""Are differences between presence models larger than noise? (research doc, section 8)

    python -m occupancy.experiments backtest --building b-solace --chosen A:F --classical A:F --deep A:F
    python -m occupancy.experiments days --building b-robod --models ID [ID ...]

`backtest`, for buildings with a long validation period (SolAce). Fixed before the first run:
- 4 rolling origins split the validation period into blocks of whole days. Fold k fits on all
  training rows plus the validation rows before origin k and scores the block after it. A row is
  used for fitting only if its target lies before the origin. The test period is never loaded.
- Default hyperparameters; seeds 42, 43 and 44 (linear is deterministic, fitted once). The loss of
  a row is its Brier loss averaged over the seeds.
- Horizons 15 min, 60 min and 1 day, to save time.
- Planned comparisons: H3, best deep against best classical model; H4, CALENDAR_LAGS against each
  new feature set, for the best classical algorithm; the chosen model against persistence.
- Diebold-Mariano test on daily mean loss differences (UTC days, all zones of a day combined), with
  Newey-West variance (lag = floor(days^(1/3))), the Harvey-Leybourne-Newbold correction and
  Student-t p-values, two-sided. Holm correction over all planned tests of a run together
  (comparisons x horizons).
The models compared were chosen on the same validation period, so p-values are somewhat optimistic.
The tests use seed-averaged losses; seed-to-seed spread is reported next to them.

`days`, for ROBOD, whose data are too short for rolling origins: registered models are compared on
their validation rows, and whole days are resampled. This evidence is weak.

The method follows S1's backtest; the code is S2's own.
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

from bm_common import db, registry
from bm_common.settings import get_settings
from occupancy import HORIZONS, SERVICE, algorithms, features, uncertainty
from occupancy.data import LOOKBACK, building_info, load_holidays, load_zones, window
from occupancy.training import rows

log = logging.getLogger("bm.occupancy.backtest")
FOLDS = 4
SEEDS = (42, 43, 44)
BACKTEST_HORIZONS = (15, 60, 1440)
DETERMINISTIC = {"linear"}
PERSISTENCE = "persistence"
PROTOCOL = "s2-rolling-origin-v1"
Candidate = tuple[str, str]   # algorithm, feature set


def name(c: Candidate) -> str:
    return ":".join(c)


def origins(start: pd.Timestamp, end: pd.Timestamp, folds: int) -> list[pd.Timestamp]:
    """folds + 1 boundaries from start to end, on whole UTC days."""
    step = (end - start) / folds
    cuts = [start, *((start + k * step).floor("D") for k in range(1, folds)), end]
    if any(b <= a for a, b in zip(cuts, cuts[1:])):
        raise ValueError("period too short for this many folds")
    return cuts


def holm(pvalues: list[float]) -> list[float]:
    """Holm's step-down adjusted p-values, in the given order."""
    order = np.argsort(pvalues)
    out, running = np.empty(len(pvalues)), 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - i) * pvalues[j]))
        out[j] = running
    return out.tolist()


def diebold_mariano(daily_difference: np.ndarray) -> tuple[float, float]:
    """Statistic and two-sided p-value for a mean daily loss difference of zero (positive: the first
    model is worse). Newey-West variance, Harvey-Leybourne-Newbold correction, Student-t(n - 1)."""
    d = np.asarray(daily_difference, dtype=float)
    n = len(d)
    if n < 10:
        raise ValueError(f"{n} days are too few for this test")
    lag = math.floor(round(n ** (1 / 3), 9))
    c = d - d.mean()
    variance = float(c @ c) / n + sum(2 * (1 - k / (lag + 1)) * float(c[k:] @ c[:-k]) / n for k in range(1, lag + 1))
    if variance <= 0:
        return (0.0, 1.0) if d.mean() == 0 else (math.copysign(math.inf, d.mean()), 0.0)
    statistic = d.mean() / math.sqrt(variance / n) * math.sqrt((n + 1 - 2 * lag + lag * (lag - 1) / n) / n)
    return float(statistic), float(2 * stats.t.sf(abs(statistic), df=n - 1))


def daily(loss: pd.Series) -> pd.Series:
    """Mean loss per UTC day, all zones together. loss is indexed by issue time."""
    return loss.groupby(loss.index.floor("D")).mean()


def plan(chosen: Candidate, classical: Candidate, best_deep: Candidate, new_sets: tuple[str, ...]) -> list[dict[str, Any]]:
    """The comparisons; a is compared with b, a negative difference favours a."""
    base = (classical[0], "CALENDAR_LAGS")
    return ([{"question": "H3", "a": best_deep, "b": classical}]
            + [{"question": "H4", "a": (classical[0], s), "b": base} for s in new_sets]
            + [{"question": "chosen against persistence", "a": chosen, "b": PERSISTENCE}])


def run(building_id: str, comparisons: list[dict[str, Any]], horizons: tuple[int, ...] = BACKTEST_HORIZONS,
        folds: int = FOLDS, seeds: tuple[int, ...] = SEEDS, configs: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    started = time.time()
    with db.connect() as conn:
        info = building_info(conn, building_id)
        tr_start, tr_end = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        frames = load_zones(conn, building_id, info.zones, tr_start - LOOKBACK, va_end)   # never the test period
        holidays = load_holidays(conn, info.timezone)
    cuts = origins(va_start, va_end, folds)
    in_training = {z: f[(f.index >= tr_start) & (f.index < tr_end)] for z, f in frames.items()}
    candidates = list(dict.fromkeys(c[k] for c in comparisons for k in ("a", "b") if c[k] != PERSISTENCE))
    inputs = {}
    for _, fset in candidates:
        inputs[fset] = {**features.calendar_inputs(fset, in_training, holidays, info.timezone)[0],
                        "temperatures": features.available_temperatures(fset, in_training)[0], "sequence": True}
    out: dict[str, Any] = {"protocol": PROTOCOL, "building_id": building_id, "folds": folds, "seeds": list(seeds),
                           "origins": [c.isoformat() for c in cuts], "horizons": {}, "comparisons": []}
    predictions: dict[str, np.ndarray] = {}
    losses: dict[tuple[int, str], pd.Series] = {}
    for h in horizons:
        built = {fset: features.build(frames, info.zones, h, fset, info.timezone, info.has_count, [], inputs[fset], holidays)
                 for fset in inputs}
        any_set = next(iter(built.values()))
        target = any_set.presence.to_numpy()
        now = any_set.persistence["presence_now"].to_numpy(dtype=float)
        scored = np.concatenate([np.flatnonzero(rows(any_set, cuts[k], cuts[k + 1]) & ~np.isnan(target)) for k in range(folds)])
        index = pd.DatetimeIndex(any_set.meta["issue"].iloc[scored])
        if any_set.meta["target_time"].iloc[scored].max() >= va_end:
            raise RuntimeError("a scored target lies in the test period")
        prob = {c: np.full((len(target), len(seeds)), np.nan) for c in candidates}
        for k in range(folds):
            for c in candidates:
                fs = built[c[1]]
                fit = rows(fs, tr_start, cuts[k]) & ~np.isnan(target)
                score = rows(fs, cuts[k], cuts[k + 1]) & ~np.isnan(target)
                issue = fs.meta["issue"][fit].reset_index(drop=True)
                for i, seed in enumerate(seeds):
                    if i and c[0] in DETERMINISTIC:
                        prob[c][score, i] = prob[c][score, 0]
                        continue
                    model, _ = algorithms.fit_presence(c[0], fs.X[fit], target[fit], issue, h, (configs or {}).get(c[0], {}), seed=seed)
                    prob[c][score, i] = algorithms.presence_prob(model, fs.X[score])
                log.info("%s h=%s fold %d/%d %s Brier %.5f (%.0f s)", building_id, h, k + 1, folds, name(c),
                         np.mean((prob[c][score] - target[score, None]) ** 2), time.time() - started)
        table = {}
        y = target[scored]
        for c in candidates:
            by_seed = (prob[c][scored] - y[:, None]) ** 2
            losses[h, name(c)] = pd.Series(by_seed.mean(axis=1), index=index)
            table[name(c)] = {"brier": float(by_seed.mean()), "seed_brier": by_seed.mean(axis=0).tolist(),
                              "seed_sd": float(by_seed.mean(axis=0).std(ddof=1)) if len(seeds) > 1 else 0.0}
            predictions[f"h{h}|{name(c)}"] = prob[c][scored]
        losses[h, PERSISTENCE] = pd.Series((now[scored] - y) ** 2, index=index)
        table[PERSISTENCE] = {"brier": float(losses[h, PERSISTENCE].mean())}
        predictions |= {f"h{h}|issue": index.tz_localize(None).to_numpy(), f"h{h}|target": y,
                        f"h{h}|zone": any_set.meta["zone"].iloc[scored].to_numpy(dtype=str)}
        out["horizons"][str(h)] = {"rows": len(scored), "models": table}
    for c in comparisons:
        for h in horizons:
            a, b = (x if x == PERSISTENCE else name(x) for x in (c["a"], c["b"]))
            difference = daily(losses[h, a] - losses[h, b])
            statistic, p = diebold_mariano(difference.to_numpy())
            out["comparisons"].append({"question": c["question"], "horizon": h, "a": a, "b": b, "days": len(difference),
                                       "brier_a": float(losses[h, a].mean()), "brier_b": float(losses[h, b].mean()),
                                       "difference": float((losses[h, a] - losses[h, b]).mean()), "dm": statistic, "p": p})
    for c, adjusted in zip(out["comparisons"], holm([c["p"] for c in out["comparisons"]])):
        c["p_holm"] = adjusted
    out["seconds"] = round(time.time() - started, 1)
    out["finished_at"] = datetime.now(timezone.utc).isoformat()
    _store(out, predictions)
    return out


def _store(out: dict[str, Any], predictions: dict[str, np.ndarray]) -> None:
    """The full result and every scored prediction as files; the scores also on the newest READY
    model of each algorithm and feature set (metrics cv_*)."""
    folder = get_settings().artefact_root / SERVICE / "backtests"
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{out['building_id']}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
    np.savez_compressed(stem.with_suffix(".npz"), **predictions)
    out["artefact"] = str(stem.with_suffix(".json").relative_to(get_settings().artefact_root))
    stem.with_suffix(".json").write_text(json.dumps(out, indent=1))
    models: dict[str, dict[str, Any]] = {}
    for h, part in out["horizons"].items():
        for model, scores in part["models"].items():
            if model != PERSISTENCE:
                models.setdefault(model, {"cv_protocol": out["protocol"], "cv_artefact": out["artefact"]}).update(
                    {f"cv_h{h}_presence_brier": scores["brier"], f"cv_h{h}_presence_brier_seed_sd": scores["seed_sd"],
                     f"cv_h{h}_persistence_presence_brier": part["models"][PERSISTENCE]["brier"]})
    with db.connect() as conn:
        for model, metrics in models.items():
            algorithm, fset = model.split(":")
            conn.execute("""UPDATE ml.model SET metrics = metrics || %s WHERE id = (
                              SELECT id FROM ml.model WHERE module = %s AND building_id = %s AND algorithm = %s
                                 AND feature_set = %s AND status = 'READY' ORDER BY created_at DESC LIMIT 1)""",
                         (Jsonb(metrics), SERVICE, out["building_id"], algorithm, fset))


def compare_days(building_id: str, model_ids: list[str]) -> list[dict[str, Any]]:
    """The first model against persistence and against each other model, on the validation rows:
    Brier difference (negative favours the first), with a 95% interval over resampled whole days."""
    with db.connect() as conn:
        info = building_info(conn, building_id)
        start, end = window(info.split, "validation")
        frames = load_zones(conn, building_id, info.zones, start - LOOKBACK, end)
        holidays = load_holidays(conn, info.timezone)
        registered = [registry.get(conn, SERVICE, m) for m in model_ids]
    loss: dict[str, dict[int, pd.Series]] = {PERSISTENCE: {}}
    for row in registered:
        bundle = registry.load(row)
        loss[row["model_id"]] = {}
        for h in HORIZONS:
            fs = features.for_model(bundle, frames, h, holidays)
            use = rows(fs, start, end) & fs.presence.notna().to_numpy()
            y, day = fs.presence[use].to_numpy(), pd.DatetimeIndex(fs.meta["issue"][use]).tz_convert(info.timezone).strftime("%Y-%m-%d")
            part = bundle["models"][h]
            prob = algorithms.presence_prob(part["presence"], fs.X[use].reindex(columns=part["columns"]))
            loss[row["model_id"]][h] = pd.Series((prob - y) ** 2, index=day)
            loss[PERSISTENCE][h] = pd.Series((fs.persistence["presence_now"][use].to_numpy(dtype=float) - y) ** 2, index=day)
    names = {r["model_id"]: f"{r['algorithm']}:{r['feature_set']}" for r in registered} | {PERSISTENCE: PERSISTENCE}
    first, out = registered[0]["model_id"], []
    for other in [PERSISTENCE, *(r["model_id"] for r in registered[1:])]:
        for hs in (*((h,) for h in HORIZONS), HORIZONS):
            mean, low, high = uncertainty.day_bootstrap({h: loss[first][h] - loss[other][h] for h in hs})
            out.append({"a": names[first], "b": names[other], "horizon": hs[0] if len(hs) == 1 else "mean",
                        "difference": mean, "low": low, "high": high, "days": loss[first][hs[0]].index.nunique()})
    return out

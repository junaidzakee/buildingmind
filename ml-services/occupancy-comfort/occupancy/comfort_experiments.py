"""Experiments for the comfort forecast (research doc, section 8, addition of 2026-12-26).

    python -m occupancy.experiments comfort-forecast --building b-solace --occupancy-model ID
    python -m occupancy.experiments comfort-backtest --building b-solace --occupancy-model ID --chosen A:F

`comfort-forecast` fits every algorithm and input group on the training period and scores them on
validation, next to persistence and the upper bound, on the same rows. It registers nothing: the
result is a file. It names the choice by the rule, and compares by resampling whole local days
- H6: the chosen model against persistence,
- H7: HISTORY_HVAC against HISTORY, with the chosen model's algorithm,
- H8: the predicted-occupancy group against HISTORY_HVAC_OCCUPANCY; where that group cannot be
  built, the upper bound takes its place and is labelled so.

`comfort-backtest` tests the same three with rolling origins (as backtest.py: 4 origins inside the
validation period, seeds 42 to 44 where the algorithm is random, Diebold-Mariano tests on daily mean
PMV error over occupied steps, Holm correction over all tests). The test period is never loaded.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from bm_common import db
from bm_common.problems import ApiError
from bm_common.settings import get_settings
from occupancy import HORIZONS, SERVICE, comfort_forecast as cf, uncertainty
from occupancy.backtest import DETERMINISTIC, FOLDS, PERSISTENCE, SEEDS, Candidate, daily, diebold_mariano, holm, name, origins
from occupancy.data import window
from occupancy.training import rows

log = logging.getLogger("bm.occupancy.comfort_experiments")
PROTOCOL = "s2-comfort-forecast-v1"


def plan(chosen: Candidate, predicted: str = cf.PREDICTED) -> list[dict[str, Any]]:
    """a is compared with b; a negative difference favours a."""
    algorithm = chosen[0]
    return [{"question": "H6", "a": chosen, "b": PERSISTENCE},
            {"question": "H7", "a": (algorithm, "HISTORY_HVAC"), "b": (algorithm, "HISTORY")},
            {"question": "H8" if predicted == cf.PREDICTED else "H8 upper bound (true future occupancy)",
             "a": (algorithm, predicted), "b": (algorithm, "HISTORY_HVAC_OCCUPANCY")}]


def label(c: Candidate | str) -> str:
    return c if isinstance(c, str) else name(c)


def _save(out: dict[str, Any], what: str) -> None:
    folder = get_settings().artefact_root / SERVICE / "comfort-forecast"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{out['building_id']}-{what}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}.json"
    out["artefact"] = str(path.relative_to(get_settings().artefact_root))
    path.write_text(json.dumps(out, indent=1))


def grid(building_id: str, occupancy_model_id: str | None, algorithms: tuple[str, ...] = cf.ALGORITHMS,
         horizons: tuple[int, ...] = HORIZONS) -> dict[str, Any]:
    started = time.time()
    data = cf.load(building_id)
    occupancy = None
    if occupancy_model_id:
        with db.connect() as conn:
            occupancy = cf.occupancy_inputs(conn, occupancy_model_id, building_id)
    forward: dict[int, pd.Series] = {}
    out: dict[str, Any] = {"protocol": PROTOCOL, "building_id": building_id, "occupancy_model_id": occupancy_model_id,
                           "signals": [s.name for s in data.signals], "models": {}, "skipped": {}}
    pmv: dict[tuple[str, int], pd.Series] = {}
    for feature_set in (*cf.FEATURE_SETS, cf.TRUE_FUTURE):
        for algorithm in algorithms:
            s = {"building_id": building_id, "algorithm": algorithm, "feature_set": feature_set, "horizons": list(horizons)}
            try:
                if feature_set == cf.PREDICTED and occupancy is None:
                    raise ApiError("CAPABILITY_MISSING", "no occupancy model was named")
                _, metrics, by_row = cf.fit_and_score(data, s, occupancy, forward)
            except ApiError as exc:
                if exc.code != "CAPABILITY_MISSING":
                    raise
                out["skipped"][feature_set] = exc.detail
                log.info("%s skipped: %s", feature_set, exc.detail)
                break
            key = name((algorithm, feature_set))
            out["models"][key] = metrics
            for h, e in by_row.items():
                local = e["model"].index.tz_convert(data.info.timezone).strftime("%Y-%m-%d")
                pmv[key, h] = pd.Series(e["model"]["pmv"].to_numpy(), index=local)
                pmv[PERSISTENCE, h] = pd.Series(e["persistence"]["pmv"].to_numpy(), index=local)
            log.info("%s %s mean PMV error %.5f, persistence %.5f (%.0f s)", building_id, key, metrics["val_model_mean_pmv_mae"],
                     metrics["val_persistence_mean_pmv_mae"], time.time() - started)
    candidates = {k: m["val_model_mean_pmv_mae"] for k, m in out["models"].items() if not k.endswith(cf.TRUE_FUTURE)}
    best = min(candidates, key=candidates.get)
    persistence = out["models"][best]["val_persistence_mean_pmv_mae"]
    out |= {"chosen": best, "served": "MODEL" if candidates[best] < persistence else "PERSISTENCE", "days": []}
    algorithm, _, feature_set = best.partition(":")
    for c in plan((algorithm, feature_set), cf.TRUE_FUTURE if cf.PREDICTED in out["skipped"] else cf.PREDICTED):
        a, b = label(c["a"]), label(c["b"])
        for hs in (*((h,) for h in horizons), horizons):
            mean, low, high = uncertainty.day_bootstrap({h: pmv[a, h] - pmv[b, h] for h in hs})
            out["days"].append({"question": c["question"], "a": a, "b": b, "horizon": hs[0] if len(hs) == 1 else "mean",
                                "difference": mean, "low": low, "high": high, "days": pmv[a, hs[0]].index.nunique()})
    out["seconds"] = round(time.time() - started, 1)
    _save(out, "grid")
    return out


def run_backtest(building_id: str, occupancy_model_id: str, chosen: Candidate, horizons: tuple[int, ...] = HORIZONS,
                 folds: int = FOLDS, seeds: tuple[int, ...] = SEEDS) -> dict[str, Any]:
    started = time.time()
    data = cf.load(building_id)
    with db.connect() as conn:
        occupancy = cf.occupancy_inputs(conn, occupancy_model_id, building_id)
    tr_start = window(data.info.split, "train")[0]
    va_start, va_end = window(data.info.split, "validation")
    cuts = origins(va_start, va_end, folds)
    comparisons = plan(chosen)
    candidates = list(dict.fromkeys(c[k] for c in comparisons for k in ("a", "b") if c[k] != PERSISTENCE))
    out: dict[str, Any] = {"protocol": PROTOCOL, "building_id": building_id, "occupancy_model_id": occupancy_model_id, "folds": folds,
                           "seeds": list(seeds), "origins": [c.isoformat() for c in cuts], "horizons": {}, "comparisons": []}
    loss: dict[tuple[int, str], pd.Series] = {}
    for h in horizons:
        # one forward chain: the blocks of the training period, then one block per origin
        forward = cf.forward_presence(data.frames, data.info, data.holidays, *occupancy,
                                      sorted({*cf.forward_cuts(data.info), *cuts[:-1]}), va_end, h)
        log.info("%s h=%s presence forecasts ready (%.0f s)", building_id, h, time.time() - started)
        table: dict[str, dict[str, Any]] = {}
        for c in (*candidates, PERSISTENCE):
            fr = cf.for_model(data.shape(c[1] if c != PERSISTENCE else "HISTORY"), data.frames, h, forward)
            ok = cf.scorable(fr, data.has_humidity)
            occupied = ok & (fr.target["presence"] == 1).to_numpy()
            by_seed = []
            for seed in seeds if c != PERSISTENCE and c[0] not in DETERMINISTIC else seeds[:1]:
                parts = []
                for a, b in zip(cuts, cuts[1:]):
                    score = rows(fr, a, b) & occupied
                    part = {} if c == PERSISTENCE else cf.fit(data, c[0], fr, rows(fr, tr_start, a) & ok, h, seed)
                    parts.append(cf.errors(cf.predict(part, fr, score), fr, score))
                by_seed.append(pd.concat(parts))
            mean = sum(e.to_numpy(dtype=float) for e in by_seed) / len(by_seed)
            e = pd.DataFrame(mean, index=by_seed[0].index, columns=by_seed[0].columns)
            loss[h, label(c)] = e["pmv"]
            spread = [float(x["pmv"].mean()) for x in by_seed]
            table[label(c)] = {"pmv_mae": float(e["pmv"].mean()), "seed_sd": float(np.std(spread, ddof=1)) if len(spread) > 1 else 0.0,
                               "temperature_mae": float(e["temperature"].mean()), "limit_accuracy": float(e["limit_right"].mean())}
            log.info("%s h=%s %s PMV error %.5f, temperature %.4f K (%.0f s)", building_id, h, label(c),
                     table[label(c)]["pmv_mae"], table[label(c)]["temperature_mae"], time.time() - started)
        if len({len(loss[h, k]) for k in table}) != 1:
            raise RuntimeError("models were scored on different rows")
        out["horizons"][str(h)] = {"rows": len(e), "models": table}
    for c in comparisons:
        for h in horizons:
            a, b = label(c["a"]), label(c["b"])
            difference = daily(loss[h, a] - loss[h, b])
            statistic, p = diebold_mariano(difference.to_numpy())
            out["comparisons"].append({"question": c["question"], "horizon": h, "a": a, "b": b, "days": len(difference),
                                       "difference": float((loss[h, a] - loss[h, b]).mean()),
                                       "daily_difference": float(difference.mean()), "dm": statistic, "p": p})
    for c, adjusted in zip(out["comparisons"], holm([c["p"] for c in out["comparisons"]])):
        c["p_holm"] = adjusted
    out["answers"] = answers(out["comparisons"])
    out["seconds"] = round(time.time() - started, 1)
    _save(out, "backtest")
    return out


def answers(comparisons: list[dict[str, Any]]) -> dict[str, str]:
    """Supported: a lower mean error over the horizons, one horizon significantly better, none significantly worse."""
    out = {}
    for q in dict.fromkeys(c["question"] for c in comparisons):
        part = [c for c in comparisons if c["question"] == q]
        better, worse = (any(c["p_holm"] < 0.05 and sign * c["daily_difference"] < 0 for c in part) for sign in (1, -1))
        lower = np.mean([c["difference"] for c in part]) < 0
        out[q] = "supported" if lower and better and not worse else "not supported"
    return out


def report_grid(out: dict[str, Any]) -> None:
    for key, m in out["models"].items():
        for h in HORIZONS:
            if f"val_h{h}_n" in m:
                log.info("%-55s h=%-5s %s", key, h, "  ".join(
                    f"{q} {m[f'val_h{h}_model_{q}']:.4f}/{m[f'val_h{h}_persistence_{q}']:.4f}"
                    for q in ("pmv_mae", "temperature_mae", "humidity_mae", "limit_accuracy")))
    for r in out["days"]:
        low, high = (float("nan") if v is None else v for v in (r["low"], r["high"]))
        log.info("%s h=%s %s against %s: %+.4f [%+.4f, %+.4f], %s days", r["question"], r["horizon"], r["a"], r["b"],
                 r["difference"], low, high, r["days"])
    log.info("chosen %s, served %s; %s s, stored in %s", out["chosen"], out["served"], out["seconds"], out["artefact"])


def report_backtest(out: dict[str, Any]) -> None:
    for h, part in out["horizons"].items():
        for model, m in part["models"].items():
            log.info("h=%s %s PMV error %.5f (seed sd %.5f), temperature %.4f K, limit right %.4f", h, model, m["pmv_mae"],
                     m["seed_sd"], m["temperature_mae"], m["limit_accuracy"])
    for c in out["comparisons"]:
        log.info("%s h=%s %s against %s: %+.5f (daily %+.5f), DM %.2f, p %.4g, Holm %.4g, %s days",
                 *(c[k] for k in ("question", "horizon", "a", "b", "difference", "daily_difference", "dm", "p", "p_holm", "days")))
    log.info("%s; %s s, stored in %s", out["answers"], out["seconds"], out["artefact"])

"""The one look at the test period (research doc, section 14): scores the chosen models, and repeats the planned
tests of the energy study.

    python -m occupancy.final_run models                  # rehearsal on validation; stores nothing in the registry
    python -m occupancy.final_run energy                  # rehearsal on validation
    python -m occupancy.final_run models --final-test     # the test period, once
    python -m occupancy.final_run energy --final-test     # the test period, once

Without --final-test nothing after the validation period is read. A test run leaves a marker before it reads
anything, so a second run, or a repeat after a crash, is refused. Nothing is trained, tuned or chosen here:
the energy study fits the presence forecasts again on training data, exactly as in Phase 4.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bm_common import db, registry
from bm_common.settings import get_settings
from occupancy import SERVICE, algorithms, comfort_forecast as cf, control_study as cs, energy_study as es
from occupancy import features, scoring_guard, training, uncertainty
from occupancy.control_study import ROBOD, SOLACE, Strategy
from occupancy.data import LOOKBACK, building_info, load_holidays, load_zones, window

log = logging.getLogger("bm.occupancy.final_run")
PROTOCOL = "s2-final-test-v1"
MODELS = {"ROBOD occupancy": cs.OCCUPANCY_MODELS[ROBOD], "ROBOD comfort forecast": "33af2550-5236-4b39-bf2d-cde61f86d499",
          "SolAce occupancy": cs.OCCUPANCY_MODELS[SOLACE], "SolAce comfort forecast": "bbaea95e-9fc2-4eb4-b461-b82170c75f40"}
FROZEN_MARGINS = {"H5": 0.75, "H9": None, "H11": None}   # SolAce, chosen on its training year; None: no margin matched, so 0.5 K
MIN_GROUPS = 10               # whole days (ROBOD) or ISO weeks (SolAce); below this no test is made, only the totals are given
PRESENCE, COUNT, PMV, TEMPERATURE = "presence_brier", "count_mae", "pmv_mae", "temperature_mae"


class AlreadyUsed(RuntimeError):
    pass


def open_folder(what: str, split: str) -> Path:
    """The result folder. For test it is the marker too, and there can be only one."""
    root = get_settings().artefact_root / SERVICE / "final-run"
    if split == "test":
        folder = root / f"{what}-test"
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            raise AlreadyUsed(f"{folder} exists: the test period has been used, or a run stopped halfway. It is not run again "
                              "without the owner's word.") from None
        (folder / "started.json").write_text(json.dumps({"protocol": PROTOCOL, "started": datetime.now(timezone.utc).isoformat()}))
        return folder
    folder = root / f"{what}-{split}-{datetime.now(timezone.utc):%Y%m%d%H%M%S%f}"
    folder.mkdir(parents=True)
    return folder


def save(folder: Path, out: dict[str, Any]) -> None:
    (folder / "results.json").write_text(json.dumps(out, indent=1, default=float))
    log.info("saved in %s (%s s)", folder, out["seconds"])


# ---------------------------------------------------------------------------- models

def groups(times: pd.Series, tz: str, building_id: str) -> pd.Index:
    """The whole day or ISO week each row belongs to: what is resampled."""
    return pd.Index(es.cluster(pd.Index(pd.DatetimeIndex(times).tz_convert(tz).strftime("%Y-%m-%d")), building_id))


def occupancy_losses(bundle: dict[str, Any], h: int, fs: features.FeatureSet, mask: np.ndarray, building_id: str) -> dict[str, pd.DataFrame]:
    """Row by row, the loss of the model and of persistence on the rows where both exist."""
    part, tz = bundle["models"][h], bundle["timezone"]
    X, at = fs.X[mask].reindex(columns=part["columns"]), groups(fs.meta["issue"][mask], tz, building_id)
    naive, out = fs.persistence[mask], {}
    y, now = fs.presence[mask].to_numpy(dtype=float), naive["presence_now"].to_numpy(dtype=float)
    out[PRESENCE] = pd.DataFrame({"model": (algorithms.presence_prob(part["presence"], X) - y) ** 2, "persistence": (now - y) ** 2}, index=at)
    if part.get("count") is not None:
        y, now = fs.count[mask].to_numpy(dtype=float), naive["count_now"].to_numpy(dtype=float)
        out[COUNT] = pd.DataFrame({"model": np.abs(algorithms.count_pred(part["count"], X) - y), "persistence": np.abs(now - y)}, index=at)
    return {k: d.dropna() for k, d in out.items()}


def intervals(losses: dict[str, dict[int, pd.DataFrame]]) -> dict[str, dict[str, Any]]:
    """Per measure and horizon, and for the mean over the horizons: model, persistence, and the difference with a
    95% interval over whole days or weeks (negative favours the model)."""
    out: dict[str, dict[str, Any]] = {}
    for measure, by_h in losses.items():
        for hs in (*((h,) for h in by_h), tuple(by_h)):
            mean, low, high = uncertainty.day_bootstrap({h: by_h[h]["model"] - by_h[h]["persistence"] for h in hs})
            out.setdefault(measure, {})["mean" if hs == tuple(by_h) and len(by_h) > 1 else str(hs[0])] = {
                "model": float(np.mean([by_h[h]["model"].mean() for h in hs])), "persistence": float(np.mean([by_h[h]["persistence"].mean() for h in hs])),
                "difference": mean, "low": low, "high": high, "groups": len(set().union(*(by_h[h].index for h in hs))),
                "rows": int(sum(len(by_h[h]) for h in hs))}
    return out


def score_model(model_id: str, split: str) -> dict[str, Any]:
    """Reads the split once; the metrics are those of the ordinary scorers. On test they are stored at once."""
    with db.connect() as conn:
        scoring_guard.check(conn, [model_id], split)
        row = registry.get(conn, SERVICE, model_id)
        bundle, kind = registry.load(row), row["metrics"]["kind"]
        info = building_info(conn, row["building_id"])
        start, end = window(info.split, split)
        # From the start of training, not of the split: a zone or sensor silent all through the split still has its
        # column, and its rows drop out as gaps instead of stopping the only run.
        frames = load_zones(conn, row["building_id"], bundle["zones"], window(info.split, "train")[0] - LOOKBACK, end, bundle["signals"] if kind == cf.KIND else None)
        holidays = load_holidays(conn, bundle["timezone"])
    metrics: dict[str, Any] = {}
    losses: dict[str, dict[int, pd.DataFrame]] = {}
    for h in bundle["models"]:
        if kind == cf.KIND:
            fr = cf.for_model(bundle, frames, h)
            m, e = cf.scores(bundle["models"][h], fr, training.rows(fr, start, end) & cf.scorable(fr, bundle["has_humidity"]), f"{split}_h{h}")
            at = groups(e["model"].index, info.timezone, row["building_id"])
            by = {n: pd.DataFrame({who: e[who][c].to_numpy() for who in e}, index=at) for n, c in ((PMV, "pmv"), (TEMPERATURE, "temperature"))}
        else:
            fs = features.for_model(bundle, frames, h, holidays)
            mask = training.rows(fs, start, end)
            m, by = training.scores(bundle, h, fs, mask, split, with_coverage=split == "test"), occupancy_losses(bundle, h, fs, mask, row["building_id"])
        metrics |= m
        for k, d in by.items():
            losses.setdefault(k, {})[h] = d
    metrics = registry.clean(metrics)
    if split == "test":
        with db.connect() as conn:
            scoring_guard.store(conn, model_id, split, metrics)
    return {"model_id": model_id, "kind": kind, "building": row["building_id"], "split": split, "status": row["status"], "metrics": metrics,
            "against_persistence": intervals(losses), "largest_difference_to_stored": None if split == "test" else difference(metrics, row["metrics"], split)}


def difference(now: dict[str, Any], stored: dict[str, Any], split: str) -> dict[str, Any]:
    """The rehearsal's check: every number again, against what training stored (val_*)."""
    pairs = [(k, v, stored.get(k.replace(f"{split}_", "val_", 1))) for k, v in now.items()]
    known = [(k, a, b) for k, a, b in pairs if a is not None and b is not None]
    worst = max(known, key=lambda x: abs(x[1] - x[2]))
    return {"compared": len(known), "not_stored": [k for k, a, b in pairs if (a is None) != (b is None)], "metric": worst[0], "by": abs(worst[1] - worst[2])}


def run_models(split: str, models: dict[str, str] | None = None) -> dict[str, Any]:
    started, models = time.time(), models or MODELS
    with db.connect() as conn:
        scoring_guard.check(conn, list(models.values()), split)      # all or none, before the marker is set
    folder = open_folder("models", split)
    out: dict[str, Any] = {"protocol": PROTOCOL, "split": split, "models": {}}
    for name, model_id in models.items():
        out["models"][name] = score_model(model_id, split)
        out["seconds"] = round(time.time() - started, 1)
        save(folder, out)                                            # after every model: a crash loses nothing
        for measure, by_h in out["models"][name]["against_persistence"].items():
            for h, r in by_h.items():
                log.info("%s %s h=%s: model %.4f, persistence %.4f, difference %+.4f [%s, %s], %s groups, %s rows", name, measure, h,
                         r["model"], r["persistence"], r["difference"], _r(r["low"]), _r(r["high"]), r["groups"], r["rows"])
        if split != "test":
            log.info("%s: largest difference to the stored validation numbers %s", name, out["models"][name]["largest_difference_to_stored"])
    return out


def _r(v: float | None) -> str:
    return "-" if v is None else f"{v:+.4f}"


# ---------------------------------------------------------------------------- energy study

def frozen(b: str, tuning: pd.DataFrame | None) -> None:
    """The margins of Phase 4, chosen on the training year, must come out again before anything else is done."""
    if tuning is None:
        return
    mass, equipment = es.MAIN[b]
    config = {"case": "main", "mass": mass, "equipment": equipment}
    for h, a, ref in (("H5", "S2_FULL", "CURRENT"), ("H9", "CURRENT", "ALWAYS_ON"), ("H11", "S2_FULL", "S2_ARRIVALS")):
        if (m := es.matching_margin(tuning, a, ref, config)) != FROZEN_MARGINS[h]:
            raise RuntimeError(f"{h}: margin {m} instead of the frozen {FROZEN_MARGINS[h]}; nothing was scored")


def against_trained(scenes: list[cs.Scene], b: str) -> list[dict[str, Any]]:
    """Step 1's trained timetable (section 13), main configuration, planned setback."""
    mass, equipment = es.MAIN[b]
    ready = [cs.Prepared(s, "main") for s in scenes]
    d = {n: pd.concat([p.run(Strategy(n), mass, equipment) for p in ready]).groupby(level="day").sum()
         for n in ("ALWAYS_ON", "TIMETABLE_TRAINED", "CURRENT", "S2_ARRIVALS")}
    return [{"strategy": a, "reference": ref, "electric_kwh": float(d[a]["electric_kwh"].sum()), "violation_h": float(es.violation(d[a]).sum()),
             "occupied_h": float(d[a]["occupied_h"].sum()), "discomfort_h": float(d[a]["discomfort_h"].sum()), **es.compare(d[a], d[ref], b)}
            for a, ref in (("TIMETABLE_TRAINED", "ALWAYS_ON"), ("CURRENT", "TIMETABLE_TRAINED"), ("S2_ARRIVALS", "TIMETABLE_TRAINED"))]


def run_energy(split: str, loaded: dict[str, cs.Building] | None = None) -> dict[str, Any]:
    started = time.time()
    folder = open_folder("energy", split)
    out: dict[str, Any] = {"protocol": PROTOCOL, "split": split, "note": "simulated savings; no real building saved energy", "data": {}, "fixed": {}, "timetable": {}}
    runs, tuning, few, buildings = {}, {}, [], {}
    for b in (ROBOD, SOLACE):                    # both checks before any result exists
        buildings[b] = cs.load(b, until=split) if loaded is None else loaded[b]
        train_year = es.periods(b, buildings[b].data.info.split)[1]
        tuning[b] = es.simulate(cs.scenes(buildings[b], *train_year), cases=("main",)) if train_year else None
        frozen(b, tuning[b])
    for b, data in buildings.items():
        scenes = cs.scenes(data, *window(data.data.info.split, split))
        about = {"zone_days": 0, "days": 0, "groups_resampled": 0}
        if scenes and any(s.scored.any() for s in scenes):
            r = es.simulate(scenes, cases=("main",))
            days = pd.Index(r["day"].unique())
            about = {"zone_days": int(len(r[["zone", "day"]].drop_duplicates())), "days": len(days), "groups_resampled": len(set(es.cluster(days, b))),
                     "first_day": min(days), "last_day": max(days)}
            mass, equipment = es.MAIN[b]
            out["fixed"][b] = es.table(r, b, {"case": "main", "mass": mass, "equipment": equipment}).to_dict("records")
            out["timetable"][b] = against_trained(scenes, b)
            r.to_csv(folder / f"{b}-{split}-daily.csv.gz", index=False)
            if about["groups_resampled"] >= MIN_GROUPS:
                runs[b] = r
        if b not in runs:
            few.append(b)
        out["data"][b] = about
        log.info("%s: %s", b, about)
    out["too_few_complete_days"] = few
    out["planned_tests"] = [{k: v for k, v in t.items() if k != "matching_on_validation"} for t in es.planned_tests(runs, {b: tuning[b] for b in runs})] if runs else []
    out["seconds"] = round(time.time() - started, 1)
    save(folder, out)
    for t in out["planned_tests"]:
        log.info("%s %s: %s, Holm p %.4f, %s", t["hypothesis"], t["building"], f"saving {t['saving_pct']:.2f}% {t['saving_pct_ci']}" if "saving_pct" in t
                 else f"{t['difference_h']:+.2f} h {t['difference_h_ci']}", t["p_holm"], t["answer"])
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("models", "energy"))
    a.add_argument("--final-test", action="store_true", help="read the TEST period, once; without it this is a rehearsal on validation")
    args = a.parse_args()
    split = "test" if args.final_test else "validation"
    log.warning("%s on the %s period", args.what, split.upper())
    try:
        run_models(split) if args.what == "models" else run_energy(split)
    except AlreadyUsed as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()

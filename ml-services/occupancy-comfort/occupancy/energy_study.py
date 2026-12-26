"""Runs and compares the control strategies of the simulated energy study (research doc, sections 8 and 12).

    python -m occupancy.energy_study                # everything: results, tables and figures, a few minutes

Every number is a simulated saving. All strategies are compared on the same real days. A strategy that saves
energy by being less comfortable has not won: strict() decides, practical() is reported beside it. Whole
days (ROBOD) or whole ISO weeks (SolAce) are resampled, because the evidence is the number of real days,
not the number of simulated rooms. The test period is never loaded.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from bm_common.settings import get_settings
from occupancy import SERVICE, control_study as cs, room_model as rm, second_model, study_figures
from occupancy.backtest import holm
from occupancy.control_study import LEAD, MARGIN, MARGINS, ROBOD, SOLACE, THRESHOLD, Strategy
from occupancy.data import window

log = logging.getLogger("bm.occupancy.energy_study")
PROTOCOL = "s2-energy-study-v1"
MAIN = {ROBOD: ("medium", "fast"), SOLACE: ("light", "slow")}
DRAWS = 10_000
PRACTICAL = 0.01               # of the occupied hours, or person-hours
TUNING_DAYS = 365              # SolAce: the last training year chooses the margin
SOLACE_PEAK = (22.0, 43.0)     # W/m2, documented cooling and heating peak


# ---------------------------------------------------------------------------- simulate

def variants(building_id: str) -> list[tuple[Strategy, float]]:
    """Every strategy over the margins, and the forecasting ones over lead and threshold at the main margin."""
    main = cs.strategies(building_id)
    out = [(s, m) for s in main for m in MARGINS]
    for lead, threshold in product(cs.LEADS, cs.THRESHOLDS):
        for name in ("S2_ARRIVALS", "S2_FULL", "PERFECT_ARRIVALS", "PERFECT_FULL"):
            s = Strategy(name, lead, threshold)
            if s not in main and (name.startswith("S2") or threshold == THRESHOLD):
                out.append((s, MARGIN))
    return out


def _case(work: tuple[list[cs.Scene], str, tuple[float, float] | None]) -> pd.DataFrame:
    scenes, case, limits = work
    out = []
    for s in scenes:
        p = cs.Prepared(s, case)
        for mass, equipment in product(rm.MASS, ("fast", "slow")):
            for strategy, margin in variants(s.building_id):
                d = p.run(strategy, mass, equipment, margin, limits)
                out.append(d.assign(zone=s.zone, case=case, mass=mass, equipment=equipment, margin=margin, strategy=strategy.name,
                                    lead=strategy.lead, threshold=strategy.threshold))
    return pd.concat(out).reset_index()


def simulate(scenes: list[cs.Scene], limits: tuple[float, float] | None = None, cases: tuple[str, ...] = tuple(cs.CASES)) -> pd.DataFrame:
    """One row per zone, day and configuration."""
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = pd.concat(pool.map(_case, [(scenes, c, limits) for c in cases]), ignore_index=True)
    return runs.astype({c: "category" for c in ("case", "mass", "equipment", "strategy")})      # fast to select


# ---------------------------------------------------------------------------- compare

def pick(runs: pd.DataFrame, strategy: str, case: str = "main", mass: str = "medium", equipment: str = "fast", margin: float = MARGIN,
         lead: int = LEAD, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Daily totals over the zones of one configuration."""
    r = runs[(runs["strategy"] == strategy) & (runs["case"] == case) & (runs["mass"] == mass) & (runs["equipment"] == equipment)
             & (runs["margin"] == margin) & (runs["lead"] == lead) & (runs["threshold"] == threshold)]
    if r.empty:
        raise KeyError((strategy, case, mass, equipment, margin, lead, threshold))
    d = r.groupby("day")[list(cs.METRICS)].sum()
    d.attrs["peak_kw"] = float(r.groupby("zone", observed=True)["peak_kw"].max().mean())
    return d


def violation(d: pd.DataFrame) -> pd.Series:
    return d["warm_h"] + d["cool_h"]


def strict(a: pd.DataFrame, b: pd.DataFrame, tolerance: float = 0.0) -> bool:
    """a is no less comfortable than b, by hours outside the limit and by discomfort."""
    return bool(violation(a).sum() <= violation(b).sum() + tolerance * b["occupied_h"].sum() + 1e-9
                and a["discomfort_h"].sum() <= b["discomfort_h"].sum() + tolerance * b["person_h"].sum() + 1e-9)


def practical(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return strict(a, b, PRACTICAL)


def cluster(days: pd.Index, building_id: str) -> np.ndarray:
    """ROBOD: the day. SolAce: the ISO week."""
    if building_id == ROBOD:
        return np.asarray(days)
    iso = pd.DatetimeIndex(days).isocalendar()
    return (iso["year"].astype(str) + "-" + iso["week"].astype(str)).to_numpy()


def resampled(columns: np.ndarray, groups: np.ndarray, draws: int = DRAWS, seed: int = 0) -> np.ndarray:
    """Totals of each column over resampled whole groups: draws x columns."""
    codes, names = pd.factorize(groups)
    totals = np.zeros((len(names), columns.shape[1]))
    np.add.at(totals, codes, columns)
    return np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws) @ totals


def p_value(draws: np.ndarray) -> float:
    return float(min(1.0, max(2 * min((draws <= 0).mean(), (draws >= 0).mean()), 1 / len(draws))))


def _ci(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.quantile(x, [0.025, 0.975])]


def compare(a: pd.DataFrame, b: pd.DataFrame, building_id: str) -> dict[str, Any]:
    """a against the reference b on the same days. A positive saving favours a; positive hours are worse for a."""
    if not a.index.equals(b.index) or not np.allclose(a["occupied_h"], b["occupied_h"]):
        raise ValueError("not the same days")
    x = np.column_stack([a["electric_kwh"], b["electric_kwh"], violation(a) - violation(b), a["discomfort_h"] - b["discomfort_h"],
                         a["heat_kwh"], b["heat_kwh"]])
    r, t = resampled(x, cluster(a.index, building_id)), x.sum(axis=0)
    return {"saving_kwh": float(t[1] - t[0]), "saving_pct": float(100 * (1 - t[0] / t[1])), "saving_pct_ci": _ci(100 * (1 - r[:, 0] / r[:, 1])),
            "p": p_value(r[:, 1] - r[:, 0]), "heat_saving_pct": float(100 * (1 - t[4] / t[5])),
            "more_violation_h": float(t[2]), "more_violation_h_ci": _ci(r[:, 2]), "more_discomfort_h": float(t[3]), "more_discomfort_h_ci": _ci(r[:, 3]),
            "strict": strict(a, b), "practical": practical(a, b)}


def matching_margin(runs: pd.DataFrame, candidate: str, reference: str, config: dict[str, str], rule=strict) -> float | None:
    """The margin with the lowest energy at which the candidate is no less comfortable than the reference at
    the main margin; None if there is none."""
    ref = pick(runs, reference, **config)
    ok = {m: d["electric_kwh"].sum() for m in MARGINS if rule(d := pick(runs, candidate, margin=m, **config), ref)}
    return min(ok, key=ok.get) if ok else None


def equal_comfort(runs: pd.DataFrame, tuning: pd.DataFrame | None, candidate: str, reference: str, building_id: str,
                  config: dict[str, str]) -> dict[str, Any]:
    """SolAce chooses the margin on the training year and is scored on validation. ROBOD keeps the fixed
    margin; what would have matched on the validation days is only a description."""
    ref = pick(runs, reference, **config)
    chosen = matching_margin(tuning, candidate, reference, config) if tuning is not None else None
    margin = MARGIN if chosen is None else chosen
    out = {"candidate": candidate, "reference": reference, **config, "margin": margin, "chosen_on_training": chosen, "tuned": tuning is not None,
           **compare(pick(runs, candidate, margin=margin, **config), ref, building_id)}
    if tuning is not None:
        out["practical_margin_on_training"] = matching_margin(tuning, candidate, reference, config, practical)
    seen = matching_margin(runs, candidate, reference, config)
    out["matching_on_validation"] = None if seen is None else {
        "margin": seen, "saving_pct": compare(pick(runs, candidate, margin=seen, **config), ref, building_id)["saving_pct"]}
    return out


def avoided(runs: pd.DataFrame, building_id: str, slow: dict[str, str], quick: dict[str, str]) -> dict[str, Any]:
    """H10: violation hours that S2_ARRIVALS avoids against CURRENT, in the slower room minus the quicker one."""
    parts = []
    for config in (slow, quick):
        cur, arr = pick(runs, "CURRENT", **config), pick(runs, "S2_ARRIVALS", **config)
        parts += [violation(cur) - violation(arr), arr["electric_kwh"] - cur["electric_kwh"], cur["electric_kwh"]]
    x = np.column_stack(parts)
    r, t = resampled(x, cluster(parts[0].index, building_id)), x.sum(axis=0)
    d = r[:, 0] - r[:, 3]
    return {"slow": slow, "quick": quick, "avoided_h_slow": float(t[0]), "avoided_h_quick": float(t[3]), "difference_h": float(t[0] - t[3]), "difference_h_ci": _ci(d),
            "p": p_value(d), "extra_energy_pct_slow": float(100 * t[1] / t[2]), "extra_energy_pct_quick": float(100 * t[4] / t[5])}


def planned_tests(runs: dict[str, pd.DataFrame], tuning: dict[str, pd.DataFrame | None]) -> list[dict[str, Any]]:
    out = []
    for b, r in runs.items():
        mass, equipment = MAIN[b]
        config = {"case": "main", "mass": mass, "equipment": equipment}
        for h, a, ref in (("H5", "S2_FULL", "CURRENT"), ("H9", "CURRENT", "ALWAYS_ON"), ("H11", "S2_FULL", "S2_ARRIVALS")):
            out.append({"hypothesis": h, "building": b, **equal_comfort(r, tuning[b], a, ref, b, config)})
        out.append({"hypothesis": "H10a", "building": b, **avoided(r, b, {**config, "equipment": "slow"}, {**config, "equipment": "fast"})})
        out.append({"hypothesis": "H10b", "building": b, **avoided(r, b, {**config, "mass": "heavy"}, {**config, "mass": "light"})})
    for t, p in zip(out, holm([t["p"] for t in out])):
        t["p_holm"] = p
        if t["hypothesis"].startswith("H10"):
            t["answer"] = "not shown" if p >= 0.05 else "in the expected direction" if t["difference_h"] > 0 else "reversed"
        else:
            saves = p < 0.05 and t["saving_pct"] > 0
            t["answer"] = ("supported" if saves and t["strict"] else "saves, but only at practically equal comfort" if saves and t["practical"]
                           else "saves, but less comfortable" if saves else "not supported")
    return out


def table(runs: pd.DataFrame, building_id: str, config: dict[str, str], extra: dict[str, Any] | None = None) -> pd.DataFrame:
    """Every strategy at the fixed margin, with its simulated saving against the three references."""
    rows, extra = [], extra or {}
    names = [s.name for s in cs.strategies(building_id)]
    days = {n: pick(runs, n, **config, **extra) if n in cs.FORECASTING[1:] else pick(runs, n, **config) for n in names}
    for n, d in days.items():
        zones = runs["zone"].nunique()
        row = {"strategy": n, **config, **extra, "electric_kwh": d["electric_kwh"].sum(), "heat_kwh": d["heat_kwh"].sum()}
        for ref in ("ALWAYS_ON", "TIMETABLE", "CURRENT"):
            row[f"saving_vs_{ref.lower()}_pct"] = 100 * (1 - d["electric_kwh"].sum() / days[ref]["electric_kwh"].sum())
        row |= {c: d[c].sum() for c in ("occupied_h", "warm_h", "cool_h", "warm_operative_h", "cool_operative_h", "person_h", "discomfort_h")}
        row |= {"changes_per_zone_day": d["changes"].sum() / len(runs[["zone", "day"]].drop_duplicates()), "peak_kw": d.attrs["peak_kw"], "zones": zones}
        rows.append(row)
    return pd.DataFrame(rows)


def share_of_possible(runs: pd.DataFrame, config: dict[str, str], lead: int = LEAD, threshold: float = THRESHOLD) -> dict[str, Any]:
    """How much of the perfect forecast's gain over CURRENT S2 reaches, in energy and in violation hours."""
    out: dict[str, Any] = {}
    cur = pick(runs, "CURRENT", **config)
    for kind in ("ARRIVALS", "FULL"):
        s2, best = pick(runs, f"S2_{kind}", lead=lead, threshold=threshold, **config), pick(runs, f"PERFECT_{kind}", lead=lead, **config)
        for what, f in (("energy_kwh", lambda d: d["electric_kwh"].sum()), ("violation_h", lambda d: violation(d).sum())):
            gain, possible = float(f(cur) - f(s2)), float(f(cur) - f(best))
            out[f"{kind.lower()}_{what}"] = {"s2_gain": gain, "perfect_gain": possible,
                                             "share": gain / possible if possible > 1e-9 else "no forecast could have helped here"}
    return out


ABSENCES = ((0, 1), (1, 4), (4, 12), (12, 1e9))   # hours empty before an arrival


def arrivals(scenes: list[cs.Scene], config: dict[str, str]) -> list[dict[str, Any]]:
    """When a forecast helps: every arrival on a scored day, by how long the zone had been empty. Hours outside
    the limit are those of the visit's first 2 hours; expected is the share S2 announced before the arrival."""
    rows = []
    for s in scenes:
        p = cs.Prepared(s, config["case"])
        starts = np.flatnonzero(s.present & ~cs.last(s.present))
        starts = starts[s.scored[starts]]
        ends = np.flatnonzero(~s.present & cs.last(s.present))
        empty = [(k - ends[ends < k].max()) / 4 if (ends < k).any() else np.nan for k in starts]
        found = {"absence_h": empty}
        for name, st in {"CURRENT": Strategy("CURRENT"), **{f"{n} {lead}": Strategy(n, lead) for n in ("S2_ARRIVALS", "PERFECT_ARRIVALS") for lead in cs.LEADS}}.items():
            trace, state = p.trace(st, config["mass"], config["equipment"])
            bad = _outside(trace[:, rm.AIR_T], p.table)
            visit = [bad[k:k + 8][np.cumprod(s.present[k:k + 8]).astype(bool)].sum() / 4 for k in starts]
            found[f"outside_h {name}"] = visit
            if name.startswith("S2"):
                found[f"expected {name}"] = state[starts] == rm.COMFORT
        rows.append(pd.DataFrame(found))
    d = pd.concat(rows, ignore_index=True)
    out = []
    for low, high in ABSENCES:
        g = d[(d["absence_h"] >= low) & (d["absence_h"] < high)]
        if len(g):
            out.append({**config, "empty_for_h": f"{low} to {high}" if high < 1e9 else f"over {low}", "arrivals": len(g), **g.drop(columns="absence_h").mean().to_dict()})
    return out


def _outside(t: np.ndarray, pmv: np.ndarray) -> np.ndarray:
    x = np.clip((t - cs.GRID[0]) / 0.25, 0, len(cs.GRID) - 1.001)
    j = x.astype(int)
    k = np.arange(len(t))
    v = pmv[k, j] + (x - j) * (pmv[k, j + 1] - pmv[k, j])
    return np.abs(v) > 0.5      # NaN (empty or not scored) is not outside


def independent_check(scenes: list[cs.Scene], runs: pd.DataFrame, building_id: str) -> list[dict[str, Any]]:
    """Do the two room models rank the strategies the same way? Main case, every room type and equipment."""
    out = []
    for mass, equipment in product(rm.MASS, ("fast", "slow")):
        config = {"case": "main", "mass": mass, "equipment": equipment}
        first = pd.DataFrame({s.name: pick(runs, s.name, **config).sum() for s in cs.strategies(building_id)}).T
        first["violation_h"] = first["warm_h"] + first["cool_h"]
        other = second_model.ranking(scenes, "main", mass, equipment)
        out.append({**config, "table": pd.concat({"main_model": first[["electric_kwh", "violation_h", "discomfort_h"]],
                                                  "second_model": other[["electric_kwh", "violation_h", "discomfort_h"]]}, axis=1).pipe(
                        lambda d: d.set_axis([" ".join(c) for c in d.columns], axis=1)).rename_axis("strategy").reset_index().to_dict("records"),
                    **{m: second_model.agreement(first[m], other[m], 0.01) for m in ("electric_kwh", "violation_h", "discomfort_h")}})
    return out


SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer", 8: "summer"}


def in_season(runs: pd.DataFrame, season: str) -> pd.DataFrame:
    return runs[pd.DatetimeIndex(runs["day"]).month.map(lambda m: SEASONS.get(m, "autumn")) == season]


# ---------------------------------------------------------------------------- run

def periods(building_id: str, split: dict[str, Any]) -> tuple[tuple[pd.Timestamp, pd.Timestamp], tuple[pd.Timestamp, pd.Timestamp] | None]:
    """Validation, and for SolAce the last training year, which chooses the margins."""
    train = window(split, "train")
    return window(split, "validation"), (train[1] - pd.Timedelta(days=TUNING_DAYS), train[1]) if building_id == SOLACE else None


def by_lead_and_threshold(runs: pd.DataFrame, config: dict[str, str]) -> list[dict[str, Any]]:
    cur, out = pick(runs, "CURRENT", **config), []
    for name, lead, threshold in product(("S2_ARRIVALS", "S2_FULL", "PERFECT_ARRIVALS", "PERFECT_FULL"), cs.LEADS, cs.THRESHOLDS):
        if name.startswith("S2") or threshold == THRESHOLD:
            d = pick(runs, name, lead=lead, threshold=threshold, **config)
            out.append({"strategy": name, "lead": lead, "threshold": threshold, "electric_kwh": float(d["electric_kwh"].sum()),
                        "saving_vs_current_pct": float(100 * (1 - d["electric_kwh"].sum() / cur["electric_kwh"].sum())),
                        "violation_h": float(violation(d).sum()), "discomfort_h": float(d["discomfort_h"].sum())})
    return out


def answer(b: str, runs: pd.DataFrame, tuning: pd.DataFrame | None) -> dict[str, Any]:
    """Tables of one building. Nothing here is selected: every configuration is in the result."""
    mass, equipment = MAIN[b]
    main = {"case": "main", "mass": mass, "equipment": equipment}
    configs = [{"case": c, "mass": m, "equipment": e} for c, m, e in product(cs.CASES, rm.MASS, ("fast", "slow"))]
    names = [s.name for s in cs.strategies(b)]
    pairs = [(a, r) for r in ("ALWAYS_ON", "TIMETABLE", "CURRENT") for a in names if a != r]
    out = {"main": main, "fixed": pd.concat([table(runs, b, c) for c in configs]).to_dict("records"),
           "by_lead_and_threshold": by_lead_and_threshold(runs, main),
           "equal_comfort_main": [equal_comfort(runs, tuning, a, r, b, main) for a, r in pairs],
           "equal_comfort_all": [equal_comfort(runs, tuning, a, r, b, c) for c in configs for a, r in (("S2_FULL", "CURRENT"), ("S2_ARRIVALS", "CURRENT"), ("CURRENT", "ALWAYS_ON"), ("S2_FULL", "ALWAYS_ON"), ("S2_FULL", "S2_ARRIVALS"))],
           "share_of_possible": [{**c, "lead": lead, **share_of_possible(runs, c, lead)} for c in configs for lead in cs.LEADS]}
    out["energy_against_discomfort"] = [
        {"strategy": n, "margin": m, "electric_kwh": float(d["electric_kwh"].sum()), "violation_h": float(violation(d).sum()), "discomfort_h": float(d["discomfort_h"].sum())}
        for n in names for m in MARGINS for d in [pick(runs, n, margin=m, **main)]]
    return out


def run(folder=None, forecast: dict[str, Any] | None = None) -> dict[str, Any]:
    started = time.time()
    folder = folder or get_settings().artefact_root / SERVICE / "energy-study" / f"{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
    folder.mkdir(parents=True)
    runs, tuning, extra, about, why, check, per_zone = {}, {}, {}, {}, {}, {}, {}
    for b in (ROBOD, SOLACE):
        data = cs.load(b, None if forecast is None else forecast[b])
        valid, train_year = periods(b, data.data.info.split)
        scenes = cs.scenes(data, *valid)
        runs[b] = simulate(scenes)
        tuning[b] = simulate(cs.scenes(data, *train_year)) if train_year else None
        mass, equipment = MAIN[b]
        config = {"case": "main", "mass": mass, "equipment": equipment}
        if b == ROBOD:
            wide = cs.load(b, data.forecast, area_m2=200.0)
            other = simulate(cs.scenes(wide, *valid), cases=("main",))
            extra[b] = {"floor area 200 m2 instead of 100": table(other, b, config).to_dict("records")}
        else:
            other = simulate(scenes, SOLACE_PEAK, cases=("main",))
            extra[b] = {"documented peak power": table(other, b, config).to_dict("records"),
                        **{f"season: {s}": table(in_season(runs[b], s), b, config).to_dict("records") for s in ("winter", "spring", "summer", "autumn")}}
        why[b] = [a for e in ("fast", "slow") for a in arrivals(scenes, {**config, "equipment": e})]
        check[b] = independent_check(scenes, runs[b], b)
        per_zone[b] = [{"zone": z, **row} for z, part in runs[b].groupby("zone") for row in table(part, b, config).to_dict("records")]
        about[b] = {"zone_days": int(len(runs[b][["zone", "day"]].drop_duplicates())), "days": int(runs[b]["day"].nunique()),
                    "groups_resampled": int(len(set(cluster(pd.Index(runs[b]["day"].unique()), b)))), "limits_w_m2": data.limits,
                    "first_day": min(runs[b]["day"]), "last_day": max(runs[b]["day"])}
        runs[b].to_csv(folder / f"{b}-validation-daily.csv.gz", index=False)
        if tuning[b] is not None:
            tuning[b].to_csv(folder / f"{b}-training-year-daily.csv.gz", index=False)
        log.info("%s simulated: %s", b, about[b])
    out = {"protocol": PROTOCOL, "note": "simulated savings; no real building saved energy", "created": datetime.now(timezone.utc).isoformat(), "data": about,
           "planned_tests": planned_tests(runs, tuning), "buildings": {b: answer(b, runs[b], tuning[b]) for b in runs}, "sensitivity": extra,
           "arrivals": why, "independent_check": check, "per_zone": per_zone}
    out["seconds"] = round(time.time() - started, 1)
    (folder / "results.json").write_text(json.dumps(out, indent=1, default=float))
    study_figures.draw(out, folder)
    log.info("saved in %s (%s s)", folder, out["seconds"])
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

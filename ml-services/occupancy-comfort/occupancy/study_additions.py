"""Exploratory additions to the simulated energy study (research doc, section 13), made after its results were
known. The planned study (energy_study.py) and its tests are unchanged.

    python -m occupancy.study_additions             # about a minute

1. Timetables a sensible operator could set, learned from each zone's training days.
2. Where the saving comes from: 07:00 to 22:00 against the night.
3. Milder setbacks than 16 to 30 degC.
   Also with the warmer and cooler comfort cases, because the setback's ends lie close to the comfort limit.
4. S2_FULL against CURRENT at the same margin.

Main configuration of each building, validation period, margin 0.5 K for every strategy unless stated. Every
number is a simulated saving. Nothing is selected here: every configuration that was run is in the result.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from bm_common.settings import get_settings
from occupancy import SERVICE, control_study as cs, energy_study as es
from occupancy.control_study import MARGIN, MARGINS, ROBOD, SETBACK_BAND, SOLACE, Strategy

log = logging.getLogger("bm.occupancy.study_additions")
PROTOCOL = "s2-energy-study-additions-v1"
SETBACKS = (SETBACK_BAND, (18.0, 28.0), (20.0, 27.0))
DAY = (7, 22)                 # local hours; the rest is night
PARTS = ("all", "day", "night")
AGAINST_TRAINED = ("CURRENT", "S2_ARRIVALS", "S2_FULL", "PERFECT_ARRIVALS")


def names(building_id: str) -> list[str]:
    return [*(s.name for s in cs.strategies(building_id)), *cs.TRAINED]


def simulate(scenes: list[cs.Scene], building_id: str) -> dict[tuple[str, tuple[float, float], float, str], pd.DataFrame]:
    """(strategy, setback, margin, part of the day) -> daily totals over the zones."""
    mass, equipment = es.MAIN[building_id]
    wanted = [(n, b, MARGIN) for n in names(building_id) for b in SETBACKS] + [("S2_FULL", SETBACK_BAND, m) for m in MARGINS] + \
             [("CURRENT", SETBACK_BAND, m) for m in MARGINS]
    out: dict[Any, list[pd.DataFrame]] = {}
    for s in scenes:
        p = cs.Prepared(s, "main")
        day = np.asarray((s.local.hour >= DAY[0]) & (s.local.hour < DAY[1]))
        for name, band, margin in dict.fromkeys(wanted):
            trace, state = p.trace(Strategy(name), mass, equipment, margin, setback=band)
            for part, mask in zip(PARTS, (None, day, ~day)):
                out.setdefault((name, band, margin, part), []).append(p.score(trace, state, mask))
    return {k: pd.concat(v).groupby(level="day").sum() for k, v in out.items()}


def by_case(scenes: list[cs.Scene], building_id: str) -> list[dict[str, Any]]:
    """The setbacks again in the other comfort cases, for the strategies that matter to a user of this study."""
    mass, equipment = es.MAIN[building_id]
    out = []
    for case in ("warmer", "cooler"):
        ready = [cs.Prepared(s, case) for s in scenes]
        for band in SETBACKS:
            d = {n: pd.concat([p.run(Strategy(n), mass, equipment, setback=band) for p in ready]).groupby(level="day").sum() for n in ("ALWAYS_ON", *AGAINST_TRAINED[:2])}
            out += [{"case": case, "setback_degc": band, "strategy": n, **row(x, d["ALWAYS_ON"], building_id)} for n, x in d.items()]
    return out


def row(d: pd.DataFrame, reference: pd.DataFrame, building_id: str) -> dict[str, Any]:
    return {"electric_kwh": float(d["electric_kwh"].sum()), "heat_kwh": float(d["heat_kwh"].sum()), "occupied_h": float(d["occupied_h"].sum()),
            "warm_h": float(d["warm_h"].sum()), "cool_h": float(d["cool_h"].sum()), "discomfort_h": float(d["discomfort_h"].sum()),
            **{f"against_reference_{k}": v for k, v in es.compare(d, reference, building_id).items()}}


def answer(runs: dict[Any, pd.DataFrame], building_id: str) -> dict[str, Any]:
    def at(name: str, band=SETBACK_BAND, margin: float = MARGIN, part: str = "all") -> pd.DataFrame:
        return runs[name, band, margin, part]
    every = names(building_id)
    return {
        "against_always_on": [{"strategy": n, **row(at(n), at("ALWAYS_ON"), building_id)} for n in every],
        "against_timetable": [{"strategy": n, "reference": t, **row(at(n), at(t), building_id)} for t in cs.TRAINED for n in AGAINST_TRAINED],
        "by_part_of_day": [{"strategy": n, "part": part, "saving_kwh_share_of_total": _share(at("ALWAYS_ON", part=part), at(n, part=part), at("ALWAYS_ON"), at(n)),
                            **row(at(n, part=part), at("ALWAYS_ON", part=part), building_id)} for n in every for part in PARTS[1:]],
        "by_setback": [{"strategy": n, "setback_degc": band, **row(at(n, band), at("ALWAYS_ON", band), building_id)} for band in SETBACKS for n in every],
        "h5_at_the_same_margin": [{"margin": m, **row(at("S2_FULL", margin=m), at("CURRENT", margin=m), building_id)} for m in MARGINS]}


def _share(ref_part: pd.DataFrame, part: pd.DataFrame, ref: pd.DataFrame, whole: pd.DataFrame) -> float | None:
    total = ref["electric_kwh"].sum() - whole["electric_kwh"].sum()
    return float((ref_part["electric_kwh"].sum() - part["electric_kwh"].sum()) / total) if abs(total) > 1e-9 else None


def run(folder=None, loaded: dict[str, cs.Building] | None = None) -> dict[str, Any]:
    started = time.time()
    folder = folder or get_settings().artefact_root / SERVICE / "energy-study-additions" / f"{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
    out: dict[str, Any] = {"protocol": PROTOCOL, "note": "exploratory; simulated savings; no real building saved energy",
                           "created": datetime.now(timezone.utc).isoformat(), "buildings": {}}
    for b in (ROBOD, SOLACE):
        data = cs.load(b) if loaded is None else loaded[b]
        scenes = cs.scenes(data, *es.periods(b, data.data.info.split)[0])
        out["buildings"][b] = {"hours_local": {z: {n: f"{a // 60:02d}:{a % 60:02d}-{e // 60:02d}:{e % 60:02d}" for n, (a, e) in h.items()} for z, h in data.hours.items()},
                               **answer(simulate(scenes, b), b), "setback_by_case": by_case(scenes, b)}
        log.info("%s done", b)
    out["seconds"] = round(time.time() - started, 1)
    folder.mkdir(parents=True)
    (folder / "results.json").write_text(json.dumps(out, indent=1, default=float))
    log.info("saved in %s (%s s)", folder, out["seconds"])
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

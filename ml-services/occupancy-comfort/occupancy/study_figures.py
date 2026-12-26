"""Figures of the simulated energy study. Needs matplotlib (extra "study"); without it the study still runs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger("bm.occupancy.study_figures")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOURS = {"CURRENT": "#257de0", "S2_ARRIVALS": "#f47230", "PERFECT_ARRIVALS": "#00b894"}
LABELS = {"CURRENT": "Current occupancy", "S2_ARRIVALS": "S2 forecast (arrivals)", "PERFECT_ARRIVALS": "Perfect forecast (arrivals)",
          "ALWAYS_ON": "Always on", "TIMETABLE": "Timetable", "RULE_5": "5 people or more", "CURRENT_HOLD": "Current, held 1 h"}
TITLES = {"b-robod": "ROBOD: 61 room-days, cooling", "b-solace": "SolAce: 288 days, heating and cooling"}


def draw(results: dict[str, Any], folder: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        log.info("matplotlib is not installed; no figures")
        return
    matplotlib.use("svg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
    for name, make in (("energy-against-discomfort", _trade_off), ("forecast-by-lead", _by_lead)):
        fig = make(plt, results)
        for kind in ("svg", "png"):
            fig.savefig(folder / f"{name}.{kind}", dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def _trade_off(plt, results):
    """Each line is one strategy over the comfort margins; the ringed point is the main margin."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax, (b, r) in zip(axes, results["buildings"].items()):
        d = pd.DataFrame(r["energy_against_discomfort"])
        for s, g in d[d["strategy"].isin(LABELS)].groupby("strategy", sort=False):
            colour = COLOURS.get(s, "#a8a8a8")
            ax.plot(g["discomfort_h"], g["electric_kwh"], color=colour, lw=2, zorder=3 if s in COLOURS else 2, label=LABELS[s] if s in COLOURS else None)
            m = g[g["margin"] == 0.5].iloc[0]
            ax.plot(m["discomfort_h"], m["electric_kwh"], "o", ms=8, color=colour, mec="white", mew=2, zorder=4)
            if s not in COLOURS:
                left = b == "b-solace" and s == "CURRENT_HOLD"      # its right side is taken by the other lines
                ax.annotate(LABELS[s], (m["discomfort_h"], m["electric_kwh"]), xytext=(-9, 0) if left else (7, 5), ha="right" if left else "left",
                            textcoords="offset points", color=MUTED, fontsize=8)
        ax.set(title=TITLES[b], xlabel="Discomfort (person-hours)" if b == "b-robod" else "Discomfort (occupied hours x PPD)", ylabel="Simulated HVAC electricity (kWh)")
        ax.margins(x=0.14)
        ax.set_ylim(0, None)
    axes[0].legend(frameon=False, loc="lower right")
    return fig


def _by_lead(plt, results):
    """Hours outside the comfort limit that a forecast avoids against current occupancy."""
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), layout="constrained")
    k = 0
    for b, r in results["buildings"].items():
        d = pd.DataFrame([{**{c: s[c] for c in ("case", "mass", "equipment", "lead")}, "S2_ARRIVALS": s["arrivals_violation_h"]["s2_gain"],
                           "PERFECT_ARRIVALS": s["arrivals_violation_h"]["perfect_gain"]} for s in r["share_of_possible"]])
        d = d[(d["case"] == "main") & (d["mass"] == r["main"]["mass"])]
        top = d[["S2_ARRIVALS", "PERFECT_ARRIVALS"]].to_numpy().max()
        for e in ("fast", "slow"):
            ax, g = axes[k], d[d["equipment"] == e].sort_values("lead")
            for s in ("S2_ARRIVALS", "PERFECT_ARRIVALS"):
                ax.plot(g["lead"], g[s], "o-", color=COLOURS[s], lw=2, ms=8, mec="white", mew=2, label=LABELS[s])
            ax.set(title=f"{'ROBOD' if b == 'b-robod' else 'SolAce'}, {e} equipment", xticks=[15, 30, 60], ylim=(-0.04 * top, 1.1 * top), xlabel="Horizon used (min)")
            k += 1
    axes[0].set_ylabel("Occupied hours outside\nthe limit avoided")
    axes[3].legend(frameon=False, loc="upper left", fontsize=8)
    return fig

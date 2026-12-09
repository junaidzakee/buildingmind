"""Figures for docs/research/S3_ANOMALY_DETECTION.md, drawn only from metrics stored in ml.model.

Labelled (LBNL, simulated) and unlabelled (NEST, ROBOD) results are drawn in separate figures
and titled as such. Static PNGs: legends and direct labels carry identity, never colour alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from anomaly import DETECTORS, SERVICE, benchmark, training
from bm_common import db

# categorical slots 1-4, fixed per input set (validated: CVD and normal-vision separation pass; contrast is
# below 3:1 for slots 2-4, so every bar carries a visible value label and the legend names each set)
SERIES = {"CONTEXT": "#257de0", "ENERGY_ONLY": "#f47230", "CONTEXT_NO_HVAC": "#00b894", "HVAC_NO_CONTEXT": "#f2a600"}
SINGLE = "#257de0"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"threshold": "Threshold", "isolation_forest": "Isolation Forest", "one_class_svm": "One-Class SVM",
         "autoencoder": "Autoencoder", "lstm_autoencoder": "LSTM autoencoder"}
FS_NAMES = {"CONTEXT": "Context-aware (context + HVAC state)", "ENERGY_ONLY": "Energy only",
            "CONTEXT_NO_HVAC": "Context, no HVAC state", "HVAC_NO_CONTEXT": "HVAC state, no context"}
SERVED = ("CONTEXT", "ENERGY_ONLY")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
                         "legend.frameon": False})
    return plt


def _newest(conn, building_id, kind) -> list[dict[str, Any]]:
    return list(conn.execute("""SELECT DISTINCT ON (algorithm, feature_set) id::text AS model_id, algorithm, feature_set,
                                       metrics FROM ml.model
                                 WHERE module = %s AND building_id IS NOT DISTINCT FROM %s AND metrics ->> 'kind' = %s
                                   AND status IN ('READY', 'ACTIVE')
                                 ORDER BY algorithm, feature_set, trained_at DESC""", (SERVICE, building_id, kind)))


def _grouped(ax, rows, key: str, xlabel: str, ref: float | None = None, fmt="{:.2f}", sets=SERVED):
    algs = [a for a in DETECTORS if any(r["algorithm"] == a for r in rows)]
    y = np.arange(len(algs))
    h = 0.72 / len(sets)
    for k, fs in enumerate(sets):
        vals = [next((r["metrics"].get(key) for r in rows if r["algorithm"] == a and r["feature_set"] == fs), None)
                for a in algs]
        pos = y + (k - (len(sets) - 1) / 2) * (h + 0.02)
        ax.barh(pos, [v or 0 for v in vals], height=h, color=SERIES[fs], label=FS_NAMES[fs])
        for p, v in zip(pos, vals):
            ax.text((v or 0) + 0.005, p, "n/a" if v is None else fmt.format(v), va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [NAMES[a] for a in algs])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ref is not None:
        ax.axvline(ref, color=MUTED, linewidth=1, linestyle="--")


def lbnl_detectors(out: Path) -> Path | None:
    plt = _plt()
    with db.connect() as conn:
        rows = [r for r in _newest(conn, None, benchmark.KIND) if "test_mean_run_auc" in r["metrics"]
                and r["feature_set"] in SERVED]
    if not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    _grouped(axes[0], rows, "test_mean_run_auc", "Mean ROC AUC per fault run (0.5 = chance)", ref=0.5)
    axes[0].set_xlim(0, 1.08)
    axes[0].set_title("Separation of faulty from fault-free rows")
    _grouped(axes[1], rows, "test_mean_day_detection_rate", "Share of test days with >= 1 h of alarms")
    axes[1].set_xlim(0, 1.08)
    axes[1].set_title("Day-level detection at 1 % alarm rate")
    axes[0].legend(loc="lower right")
    fig.suptitle("LABELLED - LBNL fan-coil unit (simulated), test weeks, 48 fault runs", x=0.01, ha="left",
                 fontsize=10, color=MUTED)
    fig.tight_layout()
    path = out / "s3_lbnl_detectors.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def lbnl_ablation(out: Path) -> Path | None:
    """Context vs extra HVAC channels: the four input sets on the labelled test weeks."""
    plt = _plt()
    with db.connect() as conn:
        rows = [r for r in _newest(conn, None, benchmark.KIND) if "test_mean_run_auc" in r["metrics"]]
    if not any(r["feature_set"] in benchmark.ABLATION for r in rows):
        return None
    sets = ("ENERGY_ONLY", "CONTEXT_NO_HVAC", "HVAC_NO_CONTEXT", "CONTEXT")
    fig, ax = plt.subplots(figsize=(8, 5.6))
    _grouped(ax, rows, "test_mean_run_auc", "Mean ROC AUC per fault run (0.5 = chance)", ref=0.5, sets=sets)
    ax.set_xlim(0, 1.08)
    ax.set_title("LABELLED - LBNL FCU (simulated), test weeks\nWhere the context-aware gain comes from", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    fig.tight_layout()
    path = out / "s3_lbnl_ablation.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def lbnl_families(out: Path) -> Path | None:
    plt = _plt()
    with db.connect() as conn:
        rows = [r for r in _newest(conn, None, benchmark.KIND) if r["metrics"].get("selected_on_validation")
                and "test_per_run" in r["metrics"]]
    if not rows:
        return None
    r = rows[0]
    fam: dict[str, list[float]] = {}
    for run in r["metrics"]["test_per_run"].values():
        if run["auc"] is not None:
            fam.setdefault(run["label"], []).append(run["auc"])
    items = sorted(((k, float(np.mean(v)), len(v)) for k, v in fam.items()), key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(items) + 1.2))
    y = np.arange(len(items))
    ax.barh(y, [v for _, v, _ in items], height=0.62, color=SINGLE)
    for yi, (_, v, n) in zip(y, items):
        ax.text(v + 0.005, yi, f"{v:.2f}" + (f"  (n={n})" if n > 1 else ""), va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [k for k, _, _ in items])
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Test ROC AUC, mean over the fault's severities (0.5 = chance)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"LABELLED - LBNL FCU (simulated), test weeks, by fault\n{NAMES[r['algorithm']]}, "
                 f"{FS_NAMES[r['feature_set']]} (selected on validation)", loc="left")
    fig.tight_layout()
    path = out / "s3_lbnl_fault_families.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def buildings(out: Path, building_ids: list[str]) -> Path | None:
    plt = _plt()
    with db.connect() as conn:
        data = {b: [r for r in _newest(conn, b, training.KIND) if "test_alarm_rate" in r["metrics"]] for b in building_ids}
    data = {b: rows for b, rows in data.items() if rows}
    if not data:
        return None
    fig, axes = plt.subplots(1, len(data), figsize=(3.2 * len(data) + 1.5, 3.4), sharey=True, squeeze=False)
    for ax, (b, rows) in zip(axes[0], data.items()):
        for r in rows:
            r["metrics"]["test_alarm_pct"] = 100 * r["metrics"]["test_alarm_rate"]
        _grouped(ax, rows, "test_alarm_pct", "Test alarm rate, % of steps", ref=1.0, fmt="{:.1f}")
        ax.set_title(b, loc="left")
    axes[0][0].legend(loc="lower right", fontsize=8)
    fig.suptitle("UNLABELLED - real buildings: alarm rate on test vs the 1 % set on validation (dashed); "
                 "no precision or recall exists", x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    path = out / "s3_buildings_alarm_rate.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def draw_all(out: str, building_ids: tuple[str, ...] = ("b-dfab", "b-umar", "b-solace", "b-robod")) -> list[Path]:
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [lbnl_detectors(directory), lbnl_ablation(directory), lbnl_families(directory),
             buildings(directory, list(building_ids))]
    return [p for p in paths if p is not None]

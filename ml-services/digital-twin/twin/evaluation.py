"""Remediation step R1 (protocol m2.2, research doc section 13): evaluation framework for the S4
control models. Diagnostics only.

- **Data:** training split only. The loader stops at the end of the training split, so validation and
  test rows are never read.
- **Folds:** two chronological training folds (the two training years; on short synthetic splits,
  the two halves). The evaluation fits on one fold and scores the other, in both directions.
- **Embargo:** when the held-out fold comes first, the start of the fitting fold is embargoed for
  `EMBARGO_STEPS` (72-h warm-up plus 24-h running mean), so no held-out data reaches a fit.
- **Matched runs:** every model is scored on the same Runs objects (same starts, start states,
  weather, setpoints and valves). Fingerprints of those runs are stored and checked.
- **Bootstrap:** weekly-block bootstrap of paired differences. Zones are weighted equally within a
  building, and buildings are never pooled.
- **Comparators, all on the same runs:**
  - **persistence:** air temperature, valve and energy held from the start, or from the day before;
  - **"M2.1 refit":** the frozen M2.1 zone structure with parameters fitted on the fitting fold only;
    the fair cross-validation reference;
  - **"M2.1 frozen":** the stored model, which saw both training years, so it is in-sample here and
    reported only to show the optimism of in-sample scores.

The frozen M1 thermal model was fitted on both training years, so closed-loop temperature is
partly in-sample for every controller alike; this is disclosed in each result.

Results are written as JSON under `<artefact root>/evaluations/digital-twin/<building>/`. Nothing is
written to the database, and no model row, artefact, metric or test stamp is touched.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
from numpy.lib.stride_tricks import sliding_window_view

from bm_common import db, registry
from bm_common.problems import ApiError
from bm_common.settings import get_settings
from twin import SERVICE, control, rc
from twin import control_training as ct
from twin.data import LOOKBACK, RUNNING_MEAN_STEPS, BuildingInfo, Loaded, building_info, load, window
from twin.data import meter as data_meter

PROTOCOL = "m2.2"
STAGE = "R1"
STEP = pd.Timedelta(minutes=15)
EMBARGO_STEPS = rc.WARMUP + RUNNING_MEAN_STEPS       # 4 days: warm-up and running mean stay inside the fitting fold
BOOTSTRAP = 1000
SEED = 0
DIRECTION_MIN_KW = 0.5                               # meter steps this large define heating/cooling direction
CLOSED = 0.01                                        # valve opening below this counts as closed
H24 = rc.HORIZONS["24h"]
BLOCK_6H = 24
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
SEASONS = ("DJF", "MAM", "JJA", "SON")
DIRECTIONS = (("A", "B"), ("B", "A"))                # (fit fold, scored fold)

# Comparisons fixed before any m2.2 candidate is fitted (lower is better for every metric).
ZONE_COMPARISONS = (
    ("V1", "m21_refit", "persistence"), ("V2", "m21_refit", "persistence"), ("V3", "m21_refit", "persistence"),
    ("T_1h", "m21_refit", "persistence"), ("T_6h", "m21_refit", "persistence"), ("T_24h", "m21_refit", "persistence"),
    ("T_24h", "m21_refit", "open_loop"),
    ("V1", "m21_frozen_insample", "m21_refit"), ("V2", "m21_frozen_insample", "m21_refit"),
)
POWER_COMPARISONS = (
    ("P1", "split_refit", "weather_refit"),
    ("E24_measured_valves", "split_refit", "yesterday"), ("E24_closed_loop", "split_refit", "yesterday"),
    ("E24_closed_loop", "split_refit", "weather_refit"),
    ("PEAK24_measured_valves", "split_refit", "yesterday"), ("PEAK24_closed_loop", "split_refit", "yesterday"),
    ("P1", "split_frozen_insample", "split_refit"),
)
CRITERION = "CL_CRITERION"          # closed-loop criterion: mean over zones and horizons of temperature RMSE
# R2 (research doc 13.10), fixed before any R2 fit
R2_ZONE_COMPARISONS = (
    ("V1", "r2_meter_refit", "m21_refit"), (CRITERION, "r2_meter_refit", "m21_refit"),
    ("V2", "r2_meter_refit", "m21_refit"), ("V3", "r2_meter_refit", "m21_refit"),
    ("T_1h", "r2_meter_refit", "m21_refit"), ("T_6h", "r2_meter_refit", "m21_refit"), ("T_24h", "r2_meter_refit", "m21_refit"),
    ("V1", "r2_meter_refit", "persistence"), ("V2", "r2_meter_refit", "persistence"),
    ("T_24h", "r2_meter_refit", "persistence"),
)
R2_POWER_COMPARISONS = (
    ("E24_closed_loop", "r2_meter_refit", "split_refit"), ("E24_closed_loop", "r2_meter_refit", "yesterday"),
    ("PEAK24_closed_loop", "r2_meter_refit", "split_refit"), ("PEAK24_closed_loop", "r2_meter_refit", "yesterday"),
)
R2_V1_GAIN, R2_T_TOLERANCE, R2_T_MARGIN, R2_ZONE_SHARE = 0.02, 0.02, 0.06, 2 / 3
# R3 closure gate (research doc 13.11), fixed before any gate evaluation
R3_CANDIDATES = {"r3_gate_A": 1.0, "r3_gate_B": 2.0}       # name -> controller flag 'closure_gate'
OPERATING, SHUT = "V1_operating_days", "V1_fully_shut_days"
R3_SEASON_METRICS = tuple(f"V1_{s}" for s in SEASONS)
R3_ZONE_COMPARISONS = tuple(
    c for name in R3_CANDIDATES for c in (
        ("V1", name, "m21_refit"), ("V1", name, "persistence"), (CRITERION, name, "m21_refit"),
        (OPERATING, name, "m21_refit"), (SHUT, name, "m21_refit"),
        *((m, name, "m21_refit") for m in R3_SEASON_METRICS),
        ("V2", name, "m21_refit"), ("T_1h", name, "m21_refit"), ("T_6h", name, "m21_refit"),
        ("T_24h", name, "m21_refit"), ("T_24h", name, "persistence")))
R3_POWER_COMPARISONS = tuple(c for name in R3_CANDIDATES for c in (
    ("E24_closed_loop", name, "split_refit"), ("PEAK24_closed_loop", name, "split_refit")))
R3_V1_GAIN, R3_ZONE_SHARE, R3_OPERATING_TOLERANCE, R3_SEASON_TOLERANCE = 0.03, 2 / 3, 0.02, 0.05
R3_T_TOLERANCE, R3_T_MARGIN, R3_FALSE_OPEN_CUT = 0.02, 0.06, 0.25
FALSE_OPEN_MEAN = 0.05          # a fully shut run counts as falsely opened when the mean predicted opening exceeds this


# ---------------------------------------------------------------- folds and leakage guards

@dataclass(frozen=True)
class Fold:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp

    def rows(self, grid: pd.DatetimeIndex) -> np.ndarray:
        return np.asarray((grid >= self.start) & (grid < self.end))


def folds(split: dict[str, Any]) -> dict[str, Fold]:
    """Two chronological, non-overlapping folds covering the training split: the two training years
    (boundary one calendar year after the start) when the split is long enough, otherwise its two
    halves (short synthetic splits)."""
    start, end = window(split, "train")
    boundary = start + pd.DateOffset(years=1)
    if end - boundary < pd.Timedelta(days=180):
        boundary = (start + (end - start) / 2).floor("D")
    return {"A": Fold("A", start, boundary), "B": Fold("B", boundary, end)}


def fit_rows(grid: pd.DatetimeIndex, fit: Fold, held: Fold) -> np.ndarray:
    """Rows a fit may target. When the held-out fold lies just before the fitting fold, the first
    EMBARGO_STEPS of the fitting fold are dropped so that no run's warm-up or running mean reaches into
    the held-out fold."""
    rows = fit.rows(grid)
    if held.end <= fit.start:
        rows &= np.asarray(grid >= fit.start + EMBARGO_STEPS * STEP)
    return rows


def load_training(conn: psycopg.Connection, info: BuildingInfo) -> Loaded:
    """The building's data from the lookback before the training split to its end; never later."""
    start, end = window(info.split, "train")
    loaded = load(conn, info, start - LOOKBACK, end)
    if len(loaded.grid) and loaded.grid[-1] >= end:
        raise AssertionError("evaluation loaded data beyond the training split")
    return loaded


def meter(conn: psycopg.Connection, info: BuildingInfo, grid: pd.DatetimeIndex) -> tuple[np.ndarray | None, str | None]:
    """Signed building HVAC meter on the grid (data.meter), for direction checks and the R2 meter mode."""
    return data_meter(conn, info, grid)


def fingerprint(r: control.Runs) -> str:
    """Identity of a set of runs: starts, start temperatures, inputs, setpoints and measured valves."""
    h = hashlib.sha256()
    for a in (r.seg.starts, r.seg.T0, r.seg.To, r.seg.I, r.seg.Trm, r.seg.u, r.sp):
        h.update(np.ascontiguousarray(np.nan_to_num(np.asarray(a, dtype=float), nan=-9999.0)).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- losses and summaries

@dataclass
class Loss:
    """Per-unit (run or step) error sums, so that RMSE, MAE and bias can be recomputed for any subset
    or bootstrap resample. t: the unit's start time (UTC)."""
    t: pd.DatetimeIndex
    sse: np.ndarray
    sae: np.ndarray
    se: np.ndarray
    n: np.ndarray


def loss(pred: np.ndarray, actual: np.ndarray, t: pd.DatetimeIndex) -> Loss:
    pred, actual = np.asarray(pred, float), np.asarray(actual, float)
    if pred.ndim == 1:
        pred, actual = pred[:, None], actual[:, None]
    e = pred - actual
    ok = np.isfinite(e)
    e = np.where(ok, e, 0.0)
    return Loss(pd.DatetimeIndex(t), (e ** 2).sum(1), np.abs(e).sum(1), e.sum(1), ok.sum(1).astype(float))


def summary(x: Loss, keep: np.ndarray | None = None) -> dict[str, float]:
    k = np.ones(len(x.n), bool) if keep is None else np.asarray(keep, bool)
    n = float(x.n[k].sum())
    if n == 0:
        return {"n": 0.0, "units": 0.0}
    return {"n": n, "units": float((x.n[k] > 0).sum()), "rmse": float(np.sqrt(x.sse[k].sum() / n)),
            "mae": float(x.sae[k].sum() / n), "bias": float(x.se[k].sum() / n)}


def seasons_of(t: pd.DatetimeIndex) -> np.ndarray:
    return np.array([SEASON[m] for m in pd.DatetimeIndex(t).month], dtype=object)


def by_season(x: Loss) -> dict[str, dict[str, float]]:
    s = seasons_of(x.t)
    return {name: summary(x, s == name) for name in SEASONS}


def verdict(ci: list[float]) -> str:
    lo, hi = ci
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "insufficient data"
    return "improves" if hi < 0 else "worsens" if lo > 0 else "inconclusive"


def _week_key(t: pd.DatetimeIndex) -> np.ndarray:
    t = pd.DatetimeIndex(t).tz_convert("UTC").tz_localize(None)
    monday = t.normalize() - pd.to_timedelta(t.dayofweek, unit="D")
    return monday.to_numpy(dtype="datetime64[ns]").astype(np.int64)


def boot_compare(cand: dict[str, Loss], ref: dict[str, Loss], B: int = BOOTSTRAP,
                 seed: int = SEED) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Mean over zones (weighted equally) of RMSE, candidate against reference, on matched units.
    Weekly blocks are resampled with replacement (the same weeks for every zone). Returns the record
    and the bootstrap samples of the absolute and relative differences (for averaging directions)."""
    zones = [z for z in cand if z in ref and ref[z].n.sum() > 0]
    for z in zones:
        if not (cand[z].t.equals(ref[z].t) and np.array_equal(cand[z].n > 0, ref[z].n > 0)):
            raise ValueError(f"unmatched units in zone {z}: candidate and reference were not scored on the same runs")
    if not zones:
        nan = np.full(B, np.nan)
        return {"zones": 0}, nan, nan
    weeks = np.unique(np.concatenate([_week_key(ref[z].t) for z in zones]))
    W = len(weeks)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, W, size=(B, W))
    counts = np.zeros((B, W))
    np.add.at(counts, (np.repeat(np.arange(B), W), draws.ravel()), 1.0)
    point_c, point_r, samp_c, samp_r = [], [], [], []
    for z in zones:
        k = np.searchsorted(weeks, _week_key(ref[z].t))
        sc = np.bincount(k, weights=cand[z].sse, minlength=W)
        sr = np.bincount(k, weights=ref[z].sse, minlength=W)
        nn = np.bincount(k, weights=ref[z].n, minlength=W)
        point_c.append(np.sqrt(sc.sum() / nn.sum()))
        point_r.append(np.sqrt(sr.sum() / nn.sum()))
        with np.errstate(invalid="ignore", divide="ignore"):
            N = counts @ nn
            samp_c.append(np.sqrt((counts @ sc) / N))
            samp_r.append(np.sqrt((counts @ sr) / N))
    pc, pr = float(np.mean(point_c)), float(np.mean(point_r))
    with np.errstate(invalid="ignore"):
        mc, mr = np.nanmean(np.array(samp_c), axis=0), np.nanmean(np.array(samp_r), axis=0)
    d, rel = mc - mr, mc / mr - 1.0
    ci = [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
    rci = [float(np.nanpercentile(rel, 2.5)), float(np.nanpercentile(rel, 97.5))]
    rec = {"zones": len(zones), "weeks": W, "candidate_rmse": pc, "reference_rmse": pr, "diff": pc - pr,
           "diff_ci95": ci, "rel": pc / pr - 1.0 if pr > 0 else None, "rel_ci95": rci, "verdict": verdict(rci),
           "zone_rel": {z: float(c / r - 1.0) if r > 0 else None for z, c, r in zip(zones, point_c, point_r)}}
    return rec, d, rel


def average_directions(recs: list[dict[str, Any]], rels: list[np.ndarray]) -> dict[str, Any]:
    """Mean of the two directions' relative differences; interval from the mean of independent
    bootstrap samples of each direction. 'consistent': both directions point the same way."""
    vals = [r.get("rel") for r in recs]
    if any(v is None for v in vals) or len(vals) != 2:
        return {"rel": None, "verdict": "insufficient data", "consistent": False}
    with np.errstate(invalid="ignore"):
        m = (rels[0] + rels[1]) / 2.0
    ci = [float(np.nanpercentile(m, 2.5)), float(np.nanpercentile(m, 97.5))]
    return {"rel": float(np.mean(vals)), "rel_ci95": ci, "verdict": verdict(ci),
            "consistent": bool(np.sign(vals[0]) == np.sign(vals[1]) and vals[0] != 0),
            "zones_improved_both_directions": sorted(
                z for z in recs[0].get("zone_rel", {})
                if (recs[0]["zone_rel"].get(z) or 0) < 0 and (recs[1].get("zone_rel", {}).get(z) or 0) < 0)}


# ---------------------------------------------------------------- zone evaluation (one direction)

def _blocks(x: np.ndarray, size: int) -> np.ndarray:
    S, H = x.shape
    return x[:, : H - H % size].reshape(S, H // size, size).mean(axis=2)


MODE_STATES = ("clear_agree", "clear_disagree", "ambiguous")


def masked(x: Loss, keep: np.ndarray) -> Loss:
    """The same units with those outside `keep` emptied (n = 0), so subgroups stay matched."""
    k = np.asarray(keep, bool)
    z = lambda a: np.where(k, a, 0.0)
    return Loss(x.t, z(x.sse), z(x.sae), z(x.se), z(x.n))


def with_gate_history(frames: dict[str, pd.DataFrame], net: np.ndarray | None) -> dict[str, pd.DataFrame]:
    """Zone frames with the R3 gate history columns (research doc 13.11), each from the 96 steps strictly
    before the row: 'Gv' valve closed (complete history), 'Gc' valve history complete, 'Gm' meter quiet,
    'Gn' meter history sufficient."""
    size = len(next(iter(frames.values()))) if frames else 0
    mq = control.meter_quiet(net, size)
    if net is None:
        mn = np.zeros(size, bool)
    else:
        mn = pd.Series(np.isfinite(np.asarray(net, float)).astype(float)).rolling(
            control.GATE_WINDOW, min_periods=1).sum().shift(1).to_numpy() >= control.METER_MODE_MIN_STEPS
    for f in frames.values():
        u = f["u"].to_numpy(float)
        f["Gv"], f["Gc"], f["Gm"], f["Gn"] = control.valve_closed_history(u), control.valve_history_complete(u), mq, mn
    return frames


def gate_record(frame: pd.DataFrame, r: control.Runs, preds: dict[str, np.ndarray], shut: np.ndarray) -> dict[str, Any]:
    """Per zone and direction: history completeness, gate activation (overall, by season, on shut days)
    and the false-opening rate of every valve prediction on fully shut days."""
    st = r.seg.starts
    seas = seasons_of(frame.index[st])
    gA = r.vc
    gB = r.vc & r.mq
    share = lambda x, k=None: float(np.mean(x if k is None else x[k])) if (k is None or np.any(k)) and len(x) else None
    rec = {"runs": int(len(r)), "fully_shut_runs": int(shut.sum()),
           "valve_history_incomplete_share": share(~frame["Gc"].to_numpy(bool)[st]),
           "meter_history_insufficient_share": share(~frame["Gn"].to_numpy(bool)[st]),
           "meter_quiet_share": share(r.mq),
           "gate_A_share": share(gA), "gate_B_share": share(gB),
           "gate_A_share_by_season": {sn: share(gA, seas == sn) for sn in SEASONS},
           "gate_B_share_by_season": {sn: share(gB, seas == sn) for sn in SEASONS},
           "gate_A_on_shut_runs": share(gA, shut), "gate_B_on_shut_runs": share(gB, shut),
           "shut_given_gate_A": share(shut, gA), "shut_given_gate_B": share(shut, gB),
           "false_open": {m: int((x[shut].mean(axis=1) > FALSE_OPEN_MEAN).sum()) for m, x in preds.items()}}
    return rec


def mode_states(kind: str, thermal: dict[str, float], r: control.Runs) -> np.ndarray:
    """Per run: the R2 meter mode at the start is clear and agrees with the switch-over mode, clear and
    disagrees, or ambiguous (near zero, conflicting or missing)."""
    if r.mm is None or not len(r):
        return np.full(len(r), "ambiguous", dtype=object)
    sw = control.mode(kind, thermal, r.seg.Trm[:, 0])
    return np.where(r.mm == 0, "ambiguous", np.where(r.mm == sw, "clear_agree", "clear_disagree")).astype(object)


def evaluate_zone(frame: pd.DataFrame, fit: np.ndarray, score: np.ndarray, tp: dict[str, Any],
                  frozen: dict[str, Any], net_meter: np.ndarray | None,
                  r2: bool = False, r3: bool = False) -> tuple[dict[str, Any], dict[str, dict[str, Loss]], dict[str, Any]]:
    """Refit the frozen zone structure on the fitting rows; score persistence, open loop, the refit and
    the frozen controller on identical runs of the scored rows. Returns (record, losses, refit controller).
    r2: also the R2 candidate (same structure, meter mode; the frame needs 'Mm'), as 'r2_meter_refit'; the
    returned controller is then {'m21_refit': ..., 'r2_meter_refit': ...}.
    r3: also the R3 closure-gate candidates (the refit with the gate, nothing fitted; the frame needs the
    gate columns), with subgroup losses (operating and fully shut days, seasons) and the gate record; the
    returned controller is then {'m21_refit': ..., 'r3_gate_A': ..., 'r3_gate_B': ...}."""
    kind, st, p = tp["kind"], tp["structure"], tp["params"]
    structure = frozen["structure"]
    fit_runs = control.runs(frame, fit, rc.FIT_H, ct.FIT_STRIDE, kind)
    if len(fit_runs) < ct.MIN_FIT_RUNS:
        raise ValueError(f"only {len(fit_runs)} complete 24-h fitting runs (need {ct.MIN_FIT_RUNS})")
    refit = control.fit(structure, "setpoint", kind, p, fit_runs)
    ctrls = {"m21_refit": refit["params"], "m21_frozen_insample": frozen["controller"]}
    rec: dict[str, Any] = {"structure": structure, "fit_runs": len(fit_runs), "refit_params": refit["params"],
                           "refit_plausible": control.plausibility(structure, kind, st, p, refit["params"],
                                                                   refit["at_bounds"])["plausible"],
                           "fingerprints": {}}
    if r2:
        if "Mm" not in frame:
            raise ValueError("R2 needs the meter mode column 'Mm'")
        cand = control.fit(structure, "setpoint", kind, p, fit_runs, meter_mode=True)
        ctrls["r2_meter_refit"] = cand["params"]
        rec.update({"r2_refit_params": cand["params"],
                    "r2_refit_plausible": control.plausibility(structure, kind, st, p, cand["params"],
                                                               cand["at_bounds"])["plausible"],
                    "fit_runs_mode_states": {k: int(v) for k, v in zip(*np.unique(mode_states(kind, p, fit_runs), return_counts=True))}})
        rec["by_mode_state"] = {}
    if r3:
        if not {"Gv", "Gc", "Gm", "Gn"} <= set(frame.columns):
            raise ValueError("R3 needs the gate history columns (with_gate_history)")
        for name, flag in R3_CANDIDATES.items():
            ctrls[name] = {**refit["params"], "closure_gate": flag}
    losses: dict[str, dict[str, Loss]] = {}
    for hname, H in rc.HORIZONS.items():
        r = control.runs(frame, score, H, rc.EVAL_STRIDE, kind)
        rec["fingerprints"][f"T_{hname}"] = fingerprint(r)
        if not len(r):
            continue
        t, y = frame.index[r.seg.starts], r.seg.Y[:, -1]
        ls = {"persistence": loss(r.seg.T0, y, t),
              "open_loop": loss(control.closed_loop(st, p, kind, None, r, measured_valve=True)[0][:, -1], y, t)}
        for name, c in ctrls.items():
            ls[name] = loss(control.closed_loop(st, p, kind, c, r)[0][:, -1], y, t)
        losses[f"T_{hname}"] = ls
        if r2:
            ms = mode_states(kind, p, r)
            rec["by_mode_state"][f"T_{hname}"] = {s_: {m: summary(x, ms == s_).get("rmse") for m, x in ls.items()}
                                                 | {"runs": int((ms == s_).sum())} for s_ in MODE_STATES}
    r = control.runs(frame, score, H24, rc.EVAL_STRIDE, kind)
    rec["fingerprints"]["valve"] = fingerprint(r)
    rec["runs"] = len(r)
    if len(r):
        t, U = frame.index[r.seg.starts], r.seg.u
        preds = {"persistence": np.repeat(U[:, :1], U.shape[1], axis=1),
                 **{name: control.replay(c, kind, p, r) for name, c in ctrls.items()}}
        losses["V1"] = {m: loss(x, U, t) for m, x in preds.items()}
        losses["V2"] = {m: loss(x.mean(axis=1), U.mean(axis=1), t) for m, x in preds.items()}
        losses["V3"] = {m: loss(_blocks(x, BLOCK_6H), _blocks(U, BLOCK_6H), t) for m, x in preds.items()}
        if r3:
            shut = np.isfinite(U).all(axis=1) & (np.nanmax(U, axis=1) < CLOSED)   # future label: grouping only
            seas = seasons_of(t)
            losses[OPERATING] = {m: masked(x, ~shut) for m, x in losses["V1"].items()}
            losses[SHUT] = {m: masked(x, shut) for m, x in losses["V1"].items()}
            for sn in SEASONS:
                losses[f"V1_{sn}"] = {m: masked(x, seas == sn) for m, x in losses["V1"].items()}
            rec["gate"] = gate_record(frame, r, preds, shut)
        if r2:
            ms = mode_states(kind, p, r)
            for metric in ("V1", "V2"):
                rec["by_mode_state"][metric] = {s_: {m: summary(x, ms == s_).get("rmse") for m, x in losses[metric].items()}
                                                | {"runs": int((ms == s_).sum())} for s_ in MODE_STATES}
    rec["direction"] = direction_accuracy(frame, score, tp, net_meter)
    if r2:
        return rec, losses, {"m21_refit": refit["params"], "r2_meter_refit": ctrls["r2_meter_refit"]}
    if r3:
        return rec, losses, {"m21_refit": refit["params"], **{n: ctrls[n] for n in R3_CANDIDATES}}
    return rec, losses, refit["params"]


def direction_accuracy(frame: pd.DataFrame, score: np.ndarray, tp: dict[str, Any],
                       net_meter: np.ndarray | None) -> dict[str, Any]:
    """Share of scored steps (|meter| >= DIRECTION_MIN_KW) where the model's heating/cooling mode has the
    sign of the measured building meter; baseline: the sign of the meter's mean over the previous 24 h.
    Mixed valves only (the mode of a heating- or cooling-only valve is fixed)."""
    if net_meter is None or tp["kind"] != "mixed":
        return {"note": "no building meter" if net_meter is None else "mode fixed by valve kind"}
    Trm = frame["Trm"].to_numpy(float)
    m = control.mode(tp["kind"], tp["params"], Trm)
    prev = pd.Series(net_meter).rolling(rc.HORIZONS["24h"], min_periods=48).mean().shift(1).to_numpy()
    ok = score & np.isfinite(net_meter) & (np.abs(net_meter) >= DIRECTION_MIN_KW) & np.isfinite(Trm)
    s = seasons_of(frame.index)
    mr2 = np.where(frame["Mm"].to_numpy(float) != 0, frame["Mm"].to_numpy(float), m) if "Mm" in frame else None
    out: dict[str, Any] = {}
    for label, keep in (("all", ok), *((name, ok & (s == name)) for name in SEASONS)):
        n = int(keep.sum())
        base = keep & np.isfinite(prev) & (prev != 0)
        out[label] = {"steps": n,
                      **({"r2_meter_mode_circular": float(np.mean(np.sign(mr2[keep]) == np.sign(net_meter[keep])))
                          if n else None} if mr2 is not None else {}),
                      "model_mode": float(np.mean(np.sign(m[keep]) == np.sign(net_meter[keep]))) if n else None,
                      "persistence_24h_meter_sign": float(np.mean(np.sign(prev[base]) == np.sign(net_meter[base])))
                      if base.any() else None}
    return out


# ---------------------------------------------------------------- building power (one direction)

def evaluate_power(loaded: Loaded, tbundle: dict[str, Any], power: dict[str, Any], frames: dict[str, pd.DataFrame],
                   fit: np.ndarray, score: np.ndarray, refit_ctrls: dict[str, dict[str, float]],
                   frozen_ctrls: dict[str, dict[str, float]],
                   extra_ctrls: dict[str, dict[str, dict[str, float]]] | None = None) -> tuple[dict[str, Any], dict[str, dict[str, Loss]]]:
    """DFAB-style signed building meter. 15-min power from measured valves (P1), its seasonal bias (P2),
    power with every valve closed (P3), heat per opening (P6), power-sign direction, and on identical
    24-h runs: energy from measured and closed-loop valves (E24) and the 24-h peak of |P| (PEAK24), from
    measured valves (power-model error alone) and closed-loop valves (adds the controller's smoothing)."""
    zones = power["zones"]
    structure = power["structure"]
    P = loaded.weather["hvac_power"].to_numpy(float)
    q = ct.zone_q(loaded, tbundle, zones)
    X = ct.weather_x(loaded)
    fin = np.isfinite(P) & np.isfinite(q).all(axis=1) & np.isfinite(X).all(axis=1)
    okf, oks = fit & fin, score & fin
    if okf.sum() < 96 * ct.MIN_FIT_RUNS or not oks.any():
        return {"note": "not enough complete meter steps"}, {}
    models = {"split_refit": control.fit_power(q[okf], P[okf], structure),
              "split_frozen_insample": power["fits"][structure]}
    wcoef = control.fit_weather_power(X[okf], P[okf])
    t = loaded.grid[oks]
    pred = {m: control.predict_power(f, q[oks], structure) for m, f in models.items()}
    pred["weather_refit"] = control.predict_weather_power(wcoef, X[oks])
    losses: dict[str, dict[str, Loss]] = {"P1": {m: loss(x, P[oks], t) for m, x in pred.items()}}
    U = np.column_stack([loaded.zones[z]["u"].to_numpy(float) for z in zones])[oks]
    closed = (U < CLOSED).all(axis=1)
    big = np.abs(P[oks]) >= DIRECTION_MIN_KW
    rec: dict[str, Any] = {
        "structure": structure, "zones": zones, "refit": models["split_refit"],
        "P2_seasonal_bias_kw": {m: {s: v.get("bias") for s, v in by_season(losses["P1"][m]).items()} for m in pred},
        "P3_all_valves_closed": {"steps": int(closed.sum()),
                                 "meter_mean_kw": float(P[oks][closed].mean()) if closed.any() else None,
                                 "meter_median_kw": float(np.median(P[oks][closed])) if closed.any() else None,
                                 **{f"{m}_max_abs_kw": float(np.abs(pred[m][closed]).max()) if closed.any() else None
                                    for m in models},
                                 **{f"{m}_analytic_kw": control.zero_valve_kw(f) for m, f in models.items()}},
        "P6_min_heat_per_opening": {m: float(min(f["C_kwh_per_k"])) for m, f in models.items()},
        "power_sign_direction": {m: float(np.mean(np.sign(pred[m][big]) == np.sign(P[oks][big]))) if big.any() else None
                                 for m in pred},
    }
    # identical 24-h runs: every power zone has a complete run, meter complete over the run and the day before
    per_zone = {z: control.runs(frames[z], score, H24, rc.EVAL_STRIDE, tbundle["zones"][z]["kind"]) for z in zones}
    common = set(per_zone[zones[0]].seg.starts.tolist())
    for z in zones[1:]:
        common &= set(per_zone[z].seg.starts.tolist())
    Pf = np.nan_to_num(P, nan=np.inf)
    starts = np.array(sorted(s for s in common if s >= H24 and np.isfinite(Pf[s - H24:s + H24]).all()), dtype=int)
    rec["runs_24h"] = int(len(starts))
    if not len(starts):
        return rec, losses
    runs = {z: control.subset(r, np.isin(r.seg.starts, starts)) for z, r in per_zone.items()}
    rec["fingerprint_24h"] = hashlib.sha256(starts.tobytes()).hexdigest()
    win = sliding_window_view(P, H24)
    Pm, Py = win[starts], win[starts - H24]
    Pw = control.predict_weather_power(wcoef, X[(starts[:, None] + np.arange(H24)).ravel()]).reshape(len(starts), H24)

    def bpower(fit_: dict[str, Any], valves: dict[str, np.ndarray]) -> np.ndarray:
        qz = np.stack([valves[z] * (tbundle["zones"][z]["params"]["c"] + tbundle["zones"][z]["params"]["d"]
                                    * runs[z].seg.Trm) for z in zones], axis=-1)
        return control.predict_power(fit_, qz.reshape(-1, len(zones)), structure).reshape(len(starts), H24)

    def closed_loop(ctrls: dict[str, dict[str, float]]) -> dict[str, np.ndarray]:
        out = {}
        for z in zones:
            tz = tbundle["zones"][z]
            out[z] = control.closed_loop(tz["structure"], tz["params"], tz["kind"], ctrls[z], runs[z])[1]
        return out
    measured = {z: runs[z].seg.u for z in zones}
    E = control.thermal_energy_kwh
    t24 = loaded.grid[starts]
    E_meter, peak_meter = E(Pm), np.abs(Pm).max(axis=1)
    series = {"yesterday": Py, "weather_refit": Pw}
    meas = {"split_refit": bpower(models["split_refit"], measured),
            "split_frozen_insample": bpower(models["split_frozen_insample"], measured)}
    clos: dict[str, np.ndarray] = {}
    if all(z in refit_ctrls for z in zones):
        clos["split_refit"] = bpower(models["split_refit"], closed_loop(refit_ctrls))
    if all(z in frozen_ctrls for z in zones):
        clos["split_frozen_insample"] = bpower(models["split_frozen_insample"], closed_loop(frozen_ctrls))
    for name, cs in (extra_ctrls or {}).items():         # other controllers with the refitted power model
        if all(z in cs for z in zones):
            clos[name] = bpower(models["split_refit"], closed_loop(cs))
    losses["E24_measured_valves"] = {**{m: loss(E(x), E_meter, t24) for m, x in meas.items()},
                                     **{m: loss(E(x), E_meter, t24) for m, x in series.items()}}
    losses["E24_closed_loop"] = {**{m: loss(E(x), E_meter, t24) for m, x in clos.items()},
                                 **{m: loss(E(x), E_meter, t24) for m, x in series.items()}}
    losses["PEAK24_measured_valves"] = {**{m: loss(np.abs(x).max(axis=1), peak_meter, t24) for m, x in meas.items()},
                                        **{m: loss(np.abs(x).max(axis=1), peak_meter, t24) for m, x in series.items()}}
    losses["PEAK24_closed_loop"] = {**{m: loss(np.abs(x).max(axis=1), peak_meter, t24) for m, x in clos.items()},
                                    **{m: loss(np.abs(x).max(axis=1), peak_meter, t24) for m, x in series.items()}}
    rec["meter_mean_24h_kwh"] = float(E_meter.mean())
    return rec, losses


# ---------------------------------------------------------------- the cross-validation run

def _summaries(losses: dict[str, dict[str, Loss]], seasons: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for metric, ms in losses.items():
        out[metric] = {m: {**summary(x), **({"season": by_season(x)} if seasons else {})} for m, x in ms.items()}
    return out


def _git_clean() -> bool | None:
    """True when the repository's working tree has no uncommitted changes; None if git is unavailable."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5,
                             cwd=get_settings().repo_root)
    except (OSError, subprocess.SubprocessError):
        return None
    return None if out.returncode != 0 else out.stdout.strip() == ""


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                              cwd=get_settings().repo_root).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def cross_validate(building_id: str, control_model_id: str, boot: int = BOOTSTRAP, r2: bool = False,
                   r3: bool = False) -> dict[str, Any]:
    """Training-year cross-validation of the frozen M2.1 control model's recipe against persistence,
    both directions and their average. Reads models (SHA-256 checked) and training rows only.
    r2: also the R2 candidate (meter mode) against the M2.1 refit, with the decision of research doc 13.10.
    r3: also the R3 closure-gate candidates A and B against the M2.1 refit, with the decision of 13.11."""
    if r2 and r3:
        raise ValueError("evaluate R2 and R3 in separate runs")
    with db.connect() as conn:
        info = building_info(conn, building_id)
        crow = registry.get(conn, SERVICE, control_model_id)
        if (crow["metrics"] or {}).get("kind") != ct.KIND or crow["building_id"] != building_id:
            raise ApiError("VALIDATION_FAILED", f"model {control_model_id} is not a control model of '{building_id}'")
        cbundle = registry.load(crow)
        trow = registry.get(conn, SERVICE, cbundle["thermal_model_id"])
        tbundle = registry.load(trow)
        loaded = load_training(conn, info)
        net, net_source = meter(conn, info, loaded.grid)
    fs = folds(info.split)
    frames = {z: rc.zone_frame(loaded.weather, loaded.zones[z]) for z in cbundle["zones"] if z in loaded.zones}
    if r2:
        if net is None:
            raise ApiError("VALIDATION_FAILED", f"'{building_id}' has no building HVAC meter for the R2 meter mode")
        frames = ct.with_meter_mode(frames, net)
    if r3:
        frames = with_gate_history(frames, net)
    result: dict[str, Any] = {
        "meta": {"protocol": PROTOCOL, "stage": STAGE, "kind": "training-year cross-validation (diagnostic)",
                 "building_id": building_id, "created_at": datetime.now(timezone.utc).isoformat(),
                 "git_commit": _git_commit(),
                 "control_model": {"id": crow["model_id"], "version": crow["version"], "sha256": crow["artefact_sha256"],
                                   "protocol": cbundle["spec"].get("protocol", "m2")},
                 "thermal_model": {"id": trow["model_id"], "version": trow["version"], "sha256": trow["artefact_sha256"]},
                 "data_window": [str(loaded.grid[0]), str(loaded.grid[-1])] if len(loaded.grid) else None,
                 "folds": {k: [str(f.start), str(f.end)] for k, f in fs.items()},
                 "embargo_steps": EMBARGO_STEPS, "bootstrap": {"resamples": boot, "seed": SEED, "block": "ISO week"},
                 "direction_meter": net_source,
                 "notes": ["validation and test rows are not read",
                           "frozen M1 thermal model fitted on both training years: closed-loop temperature is partly "
                           "in-sample for every controller alike",
                           "m21_frozen_insample saw both training years; the fair reference is m21_refit",
                           "M2.1 structures (instant or lag) were chosen on validation in milestone 2.1 and are held fixed",
                           "observational prediction errors; no intervention ground truth"]},
        "directions": {}, "comparisons": {},
    }
    if r2:
        result["meta"].update({"stage": "R2", "candidate": "r2_meter_refit: M2.1 structure, parameters refitted per fold "
                                                       "with the meter mode (research doc 13.10)",
                               "meter_mode": {"window_steps": control.METER_MODE_WINDOW, "min_steps": control.METER_MODE_MIN_STEPS,
                                              "min_kw": control.METER_MODE_MIN_KW, "dominance": control.METER_MODE_DOMINANCE}})
        result["meta"]["notes"].append("the R2 candidate's heating/cooling direction accuracy against the meter is "
                                       "circular (its mode is the meter's recent sign)")
    if r3:
        result["meta"].update({
            "stage": "R3", "candidates": {
                "r3_gate_A": "M2.1 refit; valve held at 0 over a run when the zone valve was below 0.01 at all 96 "
                             "steps before the start (complete history)",
                "r3_gate_B": "as A, and the building meter's |mean| over the same 96 steps below 0.1 kW "
                             "(at least 48 readings)"},
            "gate": {"window_steps": control.GATE_WINDOW, "closed": control.GATE_CLOSED,
                     "meter_min_steps": control.METER_MODE_MIN_STEPS, "meter_quiet_kw": control.METER_MODE_MIN_KW,
                     "false_open_mean": FALSE_OPEN_MEAN},
            "protocol_section": "research doc 13.11 (committed before any gate evaluation)"})
        result["meta"]["notes"] += [
            "the closure gate is a forecasting heuristic on measured valve history, not a plant-availability "
            "model; historical forecasting only, never what-if",
            "fully shut days are labelled from the run itself and used only to group results"]
    if net_source and net_source != "hvac_power":
        result["meta"]["notes"].append("SolAce/UMAR meters used for heating/cooling direction only; energy stays "
                                       "UNAVAILABLE (R5 pending approval)")
    all_losses: dict[str, dict[str, Any]] = {}
    for fit_name, score_name in DIRECTIONS:
        key = f"{fit_name}->{score_name}"
        fit = fit_rows(loaded.grid, fs[fit_name], fs[score_name])
        score = fs[score_name].rows(loaded.grid)
        zones_rec: dict[str, Any] = {}
        zone_losses: dict[str, dict[str, dict[str, Loss]]] = {}
        refit_ctrls: dict[str, dict[str, float]] = {}
        r2_ctrls: dict[str, dict[str, float]] = {}
        r3_ctrls: dict[str, dict[str, dict[str, float]]] = {n: {} for n in R3_CANDIDATES}
        for z, frozen in sorted(cbundle["zones"].items()):
            if z not in frames:
                zones_rec[z] = {"skipped": "no data"}
                continue
            try:
                rec, ls, ctrl = evaluate_zone(frames[z], fit, score, tbundle["zones"][z], frozen, net, r2=r2, r3=r3)
            except ValueError as exc:
                zones_rec[z] = {"skipped": str(exc)}
                continue
            rec["metrics"] = _summaries(ls, seasons=True)
            if r2:
                ctrl, r2_ctrls[z] = ctrl["m21_refit"], ctrl["r2_meter_refit"]
            if r3:
                for n in R3_CANDIDATES:
                    r3_ctrls[n][z] = ctrl[n]
                ctrl = ctrl["m21_refit"]
            zones_rec[z], zone_losses[z], refit_ctrls[z] = rec, ls, ctrl
        direction: dict[str, Any] = {"fit_fold": fit_name, "scored_fold": score_name,
                                     "fit_rows": int(fit.sum()), "scored_rows": int(score.sum()), "zones": zones_rec}
        power_losses: dict[str, dict[str, Loss]] = {}
        if cbundle.get("power") and "hvac_power" in loaded.weather:
            prec, power_losses = evaluate_power(loaded, tbundle, cbundle["power"], frames, fit, score, refit_ctrls,
                                                {z: p["controller"] for z, p in cbundle["zones"].items()},
                                                {"r2_meter_refit": r2_ctrls} if r2 else r3_ctrls if r3 else None)
            prec["metrics"] = _summaries(power_losses, seasons=True)
            direction["power"] = prec
        else:
            direction["power"] = {"note": "UNAVAILABLE: no power model (energy for this building is not evaluated)"}
        result["directions"][key] = direction
        all_losses[key] = {"zones": zone_losses, "power": power_losses}
    for metric, cand, ref in ZONE_COMPARISONS:
        _compare(result, all_losses, "zones", metric, cand, ref, boot)
    for metric, cand, ref in POWER_COMPARISONS:
        _compare(result, all_losses, "power", metric, cand, ref, boot)
    if r2:
        for metric, cand, ref in R2_ZONE_COMPARISONS:
            _compare(result, all_losses, "zones", metric, cand, ref, boot)
        for metric, cand, ref in R2_POWER_COMPARISONS:
            _compare(result, all_losses, "power", metric, cand, ref, boot)
        result["r2_decision"] = r2_decision(result)
    if r3:
        for metric, cand, ref in R3_ZONE_COMPARISONS:
            _compare(result, all_losses, "zones", metric, cand, ref, boot)
        for metric, cand, ref in R3_POWER_COMPARISONS:
            _compare(result, all_losses, "power", metric, cand, ref, boot)
        result["r3_false_open"] = false_open_rates(result)
        result["r3_decision"] = {n: r3_decision(result, n) for n in R3_CANDIDATES}
    return result


def false_open_rates(result: dict[str, Any]) -> dict[str, Any]:
    """False-opening rate on fully shut runs, pooled over zones and both directions, and per direction."""
    out: dict[str, Any] = {}
    for key, d in [("pooled", None), *result["directions"].items()]:
        recs = [r["gate"] for dd in ([d] if d else result["directions"].values()) for r in dd["zones"].values() if "gate" in r]
        n = sum(g["fully_shut_runs"] for g in recs)
        models = sorted({m for g in recs for m in g["false_open"]})
        out[key] = {"fully_shut_runs": n,
                    "rate": {m: (sum(g["false_open"].get(m, 0) for g in recs) / n if n else None) for m in models}}
    return out


def r3_decision(result: dict[str, Any], cand: str) -> dict[str, Any]:
    """Adoption of one R3 candidate for one building (research doc 13.11 rules 1-8, fixed before any gate
    evaluation). All rules must hold."""
    comps = result["comparisons"]
    get = lambda m: comps.get(f"{m}: {cand} vs m21_refit")
    v1, op, cl = get("V1"), get(OPERATING), get(CRITERION)
    if not v1 or not op or not cl:
        return {"passed": False, "reason": "comparisons missing"}
    dirs = lambda c: [d.get("rel") for d in c["directions"].values()]
    a1, ao, ac = v1["average"], op["average"], cl["average"]
    zones = {z for d in result["directions"].values() for z, r in d["zones"].items() if "skipped" not in r}
    improved = a1.get("zones_improved_both_directions", [])
    seasons = {m: (get(m) or {}).get("average", {}).get("rel") for m in R3_SEASON_METRICS}
    fo = result["r3_false_open"]["pooled"]["rate"]
    base, new = fo.get("m21_refit"), fo.get(cand)
    cut = (1.0 - new / base) if base else None
    le = lambda x, lim: x is not None and x <= lim
    checks = {
        "1_v1_average_at_least_3pct_lower": le(a1.get("rel"), -R3_V1_GAIN),
        "2_v1_lower_in_both_directions": all(x is not None and x < 0 for x in dirs(v1)),
        "3_v1_interval_upper_below_zero": a1.get("rel_ci95") is not None and a1["rel_ci95"][1] < 0,
        "4_v1_zone_share_both_directions": bool(zones) and len(improved) / len(zones) >= R3_ZONE_SHARE - 1e-9,
        "5_operating_days_average_within_2pct": le(ao.get("rel"), R3_OPERATING_TOLERANCE),
        "5_operating_days_each_direction_within_2pct": all(le(x, R3_OPERATING_TOLERANCE) for x in dirs(op)),
        "6_every_season_within_5pct": all(le(x, R3_SEASON_TOLERANCE) for x in seasons.values() if x is not None),
        "7_criterion_average_within_2pct": le(ac.get("rel"), R3_T_TOLERANCE),
        "7_criterion_each_direction_within_2pct": all(le(x, R3_T_TOLERANCE) for x in dirs(cl)),
        "7_criterion_interval_upper_within_6pct": ac.get("rel_ci95") is not None and ac["rel_ci95"][1] <= R3_T_MARGIN,
        "8_false_opening_cut_at_least_25pct": cut is not None and cut >= R3_FALSE_OPEN_CUT,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "v1_rel": a1.get("rel"), "v1_rel_ci95": a1.get("rel_ci95"), "v1_rel_directions": dirs(v1),
            "zones_improved_both_directions": improved, "zones": sorted(zones),
            "operating_rel": ao.get("rel"), "operating_rel_directions": dirs(op),
            "season_rel": seasons, "seasons_skipped": sorted(m for m, x in seasons.items() if x is None),
            "criterion_rel": ac.get("rel"), "criterion_rel_ci95": ac.get("rel_ci95"), "criterion_rel_directions": dirs(cl),
            "false_open_rate": {"m21_refit": base, cand: new}, "false_open_cut": cut,
            "rule": "research doc 13.11 rules 1-8 (fixed before any gate evaluation)"}


def r2_decision(result: dict[str, Any]) -> dict[str, Any]:
    """Adoption of R2 for one building (research doc 13.10 rules 1-4, fixed before any R2 fit)."""
    comps = result["comparisons"]
    v1 = comps.get("V1: r2_meter_refit vs m21_refit")
    cl = comps.get(f"{CRITERION}: r2_meter_refit vs m21_refit")
    if not v1 or not cl:
        return {"passed": False, "reason": "comparisons missing"}
    dirs = lambda c: [d.get("rel") for d in c["directions"].values()]
    a1, a2 = v1["average"], cl["average"]
    zones = {z for d in result["directions"].values() for z, r in d["zones"].items() if "skipped" not in r}
    improved = a1.get("zones_improved_both_directions", [])
    plausible = {f"{k}/{z}": r.get("r2_refit_plausible") for k, d in result["directions"].items()
                 for z, r in d["zones"].items() if "skipped" not in r}
    checks = {
        "1_v1_average_at_least_2pct_lower": a1.get("rel") is not None and a1["rel"] <= -R2_V1_GAIN,
        "1_v1_lower_in_both_directions": all(x is not None and x < 0 for x in dirs(v1)),
        "1_v1_interval_upper_below_zero": a1.get("rel_ci95") is not None and a1["rel_ci95"][1] < 0,
        "2_v1_zone_share_both_directions": bool(zones) and len(improved) / len(zones) >= R2_ZONE_SHARE - 1e-9,
        "3_criterion_average_within_2pct": a2.get("rel") is not None and a2["rel"] <= R2_T_TOLERANCE,
        "3_criterion_each_direction_within_2pct": all(x is not None and x <= R2_T_TOLERANCE for x in dirs(cl)),
        "3_criterion_interval_upper_within_6pct": a2.get("rel_ci95") is not None and a2["rel_ci95"][1] <= R2_T_MARGIN,
        "4_plausible_in_both_directions": all(bool(v) for v in plausible.values()),
    }
    return {"passed": all(checks.values()), "checks": checks, "v1_rel": a1.get("rel"), "v1_rel_ci95": a1.get("rel_ci95"),
            "v1_rel_directions": dirs(v1), "zones_improved_both_directions": improved, "zones": sorted(zones),
            "criterion_rel": a2.get("rel"), "criterion_rel_ci95": a2.get("rel_ci95"), "criterion_rel_directions": dirs(cl),
            "plausible": plausible, "rule": "research doc 13.10 rules 1-4 (fixed before any R2 fit)"}


# ---------------------------------------------------------------- R3 validation confirmation (research doc 13.12)

# The only (building, candidate) pair with an approved validation protocol (research doc 13.12). Any other
# pair needs its own protocol amendment and approval before this set changes.
R3_VALIDATION_APPROVED = frozenset({("b-dfab", "r3_gate_B")})
VAL_KEY = "train->validation"
VAL_REF = "m21_frozen"              # the frozen M2.1 controller: M2.1 fitted on the whole training split
R3_VAL_ZONE_COMPARISONS = (
    "V1", OPERATING, SHUT, *R3_SEASON_METRICS, CRITERION, "V2", "T_1h", "T_6h", "T_24h")


def evaluate_zone_validation(frame: pd.DataFrame, score: np.ndarray, tp: dict[str, Any], frozen: dict[str, Any],
                             cand: str) -> tuple[dict[str, Any], dict[str, dict[str, Loss]]]:
    """One zone on the validation year: persistence, open loop, the frozen M2.1 controller and the R3
    candidate (the frozen controller with its closure gate; nothing is fitted) on identical runs. Same
    metrics, subgroups and gate record as the R3 cross-validation (evaluate_zone with r3=True)."""
    kind, st, p = tp["kind"], tp["structure"], tp["params"]
    if not {"Gv", "Gc", "Gm", "Gn"} <= set(frame.columns):
        raise ValueError("R3 needs the gate history columns (with_gate_history)")
    ctrls = {VAL_REF: frozen["controller"], cand: {**frozen["controller"], "closure_gate": R3_CANDIDATES[cand]}}
    rec: dict[str, Any] = {"structure": frozen["structure"], "fingerprints": {}}
    losses: dict[str, dict[str, Loss]] = {}
    for hname, H in rc.HORIZONS.items():
        r = control.runs(frame, score, H, rc.EVAL_STRIDE, kind)
        rec["fingerprints"][f"T_{hname}"] = fingerprint(r)
        if not len(r):
            continue
        t, y = frame.index[r.seg.starts], r.seg.Y[:, -1]
        ls = {"persistence": loss(r.seg.T0, y, t),
              "open_loop": loss(control.closed_loop(st, p, kind, None, r, measured_valve=True)[0][:, -1], y, t)}
        for name, c in ctrls.items():
            ls[name] = loss(control.closed_loop(st, p, kind, c, r)[0][:, -1], y, t)
        losses[f"T_{hname}"] = ls
    r = control.runs(frame, score, H24, rc.EVAL_STRIDE, kind)
    rec["fingerprints"]["valve"] = fingerprint(r)
    rec["runs"] = len(r)
    if len(r):
        t, U = frame.index[r.seg.starts], r.seg.u
        preds = {"persistence": np.repeat(U[:, :1], U.shape[1], axis=1),
                 **{name: control.replay(c, kind, p, r) for name, c in ctrls.items()}}
        losses["V1"] = {m: loss(x, U, t) for m, x in preds.items()}
        losses["V2"] = {m: loss(x.mean(axis=1), U.mean(axis=1), t) for m, x in preds.items()}
        losses["V3"] = {m: loss(_blocks(x, BLOCK_6H), _blocks(U, BLOCK_6H), t) for m, x in preds.items()}
        shut = np.isfinite(U).all(axis=1) & (np.nanmax(U, axis=1) < CLOSED)       # future label: grouping only
        seas = seasons_of(t)
        losses[OPERATING] = {m: masked(x, ~shut) for m, x in losses["V1"].items()}
        losses[SHUT] = {m: masked(x, shut) for m, x in losses["V1"].items()}
        for sn in SEASONS:
            losses[f"V1_{sn}"] = {m: masked(x, seas == sn) for m, x in losses["V1"].items()}
        g = gate_record(frame, r, preds, shut)
        drop = "gate_B" if cand == "r3_gate_A" else "gate_A"                 # only the candidate under confirmation
        rec["gate"] = {k: v for k, v in g.items() if drop not in k}
    return rec, losses


def _compare_once(result: dict[str, Any], losses: dict[str, Any], level: str, metric: str, cand: str, ref: str,
                  boot: int) -> None:
    """One comparison on the validation year (a single scored period; no direction average)."""
    if level == "zones" and metric == CRITERION:
        hs = [f"T_{h}" for h in rc.HORIZONS]
        ok = {z: ls for z, ls in losses["zones"].items() if all(h in ls and cand in ls[h] and ref in ls[h] for h in hs)}
        c = {f"{z}|{h}": ls[h][cand] for z, ls in ok.items() for h in hs}
        r = {f"{z}|{h}": ls[h][ref] for z, ls in ok.items() for h in hs}
    elif level == "zones":
        c = {z: ls[metric][cand] for z, ls in losses["zones"].items() if metric in ls and cand in ls[metric]}
        r = {z: ls[metric][ref] for z, ls in losses["zones"].items() if metric in ls and ref in ls[metric]}
    else:
        ls = losses["power"]
        c = {"building": ls[metric][cand]} if metric in ls and cand in ls[metric] else {}
        r = {"building": ls[metric][ref]} if metric in ls and ref in ls[metric] else {}
    rec, _, _ = boot_compare(c, r, B=boot)
    if rec.get("zones", 0) == 0:
        return
    result["comparisons"][f"{metric}: {cand} vs {ref}"] = {
        "level": "building mean of zones" if level == "zones" else "building meter", "metric": metric,
        "candidate": cand, "reference": ref, "period": VAL_KEY, **rec}


def r3_validation_decision(result: dict[str, Any], cand: str) -> dict[str, Any]:
    """Validation confirmation of one R3 candidate (research doc 13.12; 13.9 rule 7: point values only).
    The 95 % intervals of V1 and of the closed-loop criterion are reported and never decide."""
    comps = result["comparisons"]
    get = lambda m: comps.get(f"{m}: {cand} vs {VAL_REF}")
    v1, op, cl = get("V1"), get(OPERATING), get(CRITERION)
    if not v1 or not op or not cl:
        return {"passed": False, "reason": "comparisons missing"}
    zone_rel = v1.get("zone_rel", {})
    zones = sorted(z for z, r in result["zones"].items() if "skipped" not in r)
    improved = sorted(z for z in zones if (zone_rel.get(z) or 0) < 0)
    seasons = {m: (get(m) or {}).get("rel") for m in R3_SEASON_METRICS}
    fo = result["r3_false_open"]["rate"]
    base, new = fo.get(VAL_REF), fo.get(cand)
    cut = (1.0 - new / base) if base else None
    le = lambda x, lim: x is not None and x <= lim
    checks = {
        "1_v1_at_least_3pct_lower": le(v1.get("rel"), -R3_V1_GAIN),
        "2_v1_lower_on_validation": v1.get("rel") is not None and v1["rel"] < 0,
        "4_v1_zone_share": bool(zones) and len(improved) / len(zones) >= R3_ZONE_SHARE - 1e-9,
        "5_operating_days_within_2pct": le(op.get("rel"), R3_OPERATING_TOLERANCE),
        "6_every_season_within_5pct": all(le(x, R3_SEASON_TOLERANCE) for x in seasons.values() if x is not None),
        "7_criterion_within_2pct": le(cl.get("rel"), R3_T_TOLERANCE),
        "8_false_opening_cut_at_least_25pct": cut is not None and cut >= R3_FALSE_OPEN_CUT,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "reported_not_deciding": {
                "3_v1_rel_ci95": v1.get("rel_ci95"),
                "3_v1_interval_upper_below_zero": v1.get("rel_ci95") is not None and v1["rel_ci95"][1] < 0,
                "7_criterion_rel_ci95": cl.get("rel_ci95"),
                "7_criterion_interval_upper_within_6pct": cl.get("rel_ci95") is not None and cl["rel_ci95"][1] <= R3_T_MARGIN},
            "v1_rel": v1.get("rel"), "zone_rel": zone_rel, "zones_improved": improved, "zones": zones,
            "operating_rel": op.get("rel"), "season_rel": seasons,
            "seasons_skipped": sorted(m for m, x in seasons.items() if x is None),
            "criterion_rel": cl.get("rel"), "false_open_rate": {VAL_REF: base, cand: new}, "false_open_cut": cut,
            "rule": "research doc 13.12 (13.11 rules 1-8 as point values on validation, 13.9 rule 7)"}


def validation_marker(building_id: str, cand: str) -> Path:
    """Marker written before any validation row is read: the one-time lock of a candidate's confirmation.
    A run that stops after it was written is not repeated without a separate approval."""
    return get_settings().artefact_root / "evaluations" / SERVICE / building_id / f"r3-val-{cand}.started"


def require_approved_validation(building_id: str, cand: str) -> None:
    """Refuse a validation confirmation for any (building, candidate) pair without an approved protocol.
    Checked before anything is read from the database."""
    if (building_id, cand) not in R3_VALIDATION_APPROVED:
        approved = ", ".join(f"{b}/{c}" for b, c in sorted(R3_VALIDATION_APPROVED))
        raise ApiError("FORBIDDEN", f"no approved R3 validation protocol for {building_id}/{cand}; approved: {approved} "
                                    "(research doc 13.12)")


def validate_r3(building_id: str, control_model_id: str, cand: str, boot: int = BOOTSTRAP) -> dict[str, Any]:
    """One-time validation confirmation of one R3 closure-gate candidate (research doc 13.12): the frozen
    M2.1 controller with and without the gate, scored on the validation year only. Reads the training
    split (lookback, warm-up and gate history, power fit) and the validation year; never the test year.
    Refuses any (building, candidate) pair outside R3_VALIDATION_APPROVED, and a second run for the
    approved pair, before reading anything."""
    if cand not in R3_CANDIDATES:
        raise ValueError(f"unknown R3 candidate {cand!r}")
    require_approved_validation(building_id, cand)
    marker = validation_marker(building_id, cand)
    if marker.exists():
        raise ApiError("CONFLICT", f"{cand} of '{building_id}' already had its one validation confirmation ({marker.name})")
    with db.connect() as conn:
        info = building_info(conn, building_id)
        crow = registry.get(conn, SERVICE, control_model_id)
        cm = crow["metrics"] or {}
        if cm.get("kind") != ct.KIND or crow["building_id"] != building_id or cm.get("protocol") != "m2.1":
            raise ApiError("VALIDATION_FAILED", f"model {control_model_id} is not an m2.1 control model of '{building_id}'")
        cbundle = registry.load(crow)
        trow = registry.get(conn, SERVICE, cbundle["thermal_model_id"])
        tbundle = registry.load(trow)
        tr_start, tr_end = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        te_start, _ = window(info.split, "test")
        if not (tr_end <= va_start < va_end <= te_start):
            raise AssertionError("validation must lie after training and end before the test year")
        tree_clean = _git_clean()
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"started_at": datetime.now(timezone.utc).isoformat(), "git_commit": _git_commit(),
                                      "git_tree_clean": tree_clean, "control_model_id": crow["model_id"]}) + "\n")
        loaded = load(conn, info, tr_start - LOOKBACK, va_end)
        if len(loaded.grid) and loaded.grid[-1] >= te_start:
            raise AssertionError("validation confirmation loaded data from the test year")
        net, net_source = meter(conn, info, loaded.grid)
    grid = loaded.grid
    train = np.asarray((grid >= tr_start) & (grid < tr_end))
    score = np.asarray((grid >= va_start) & (grid < va_end))
    frames = with_gate_history({z: rc.zone_frame(loaded.weather, loaded.zones[z])
                                for z in cbundle["zones"] if z in loaded.zones}, net)
    result: dict[str, Any] = {
        "meta": {"protocol": PROTOCOL, "stage": "R3", "kind": "validation confirmation (one time)",
                 "protocol_section": "research doc 13.12 (committed before validation data was read)",
                 "candidate": cand, "reference": VAL_REF, "building_id": building_id,
                 "created_at": datetime.now(timezone.utc).isoformat(), "git_commit": _git_commit(),
                 "git_tree_clean": tree_clean,
                 "control_model": {"id": crow["model_id"], "version": crow["version"], "sha256": crow["artefact_sha256"],
                                   "protocol": cm.get("protocol")},
                 "thermal_model": {"id": trow["model_id"], "version": trow["version"], "sha256": trow["artefact_sha256"]},
                 "data_window": [str(grid[0]), str(grid[-1])] if len(grid) else None,
                 "train": [str(tr_start), str(tr_end)], "validation": [str(va_start), str(va_end)],
                 "bootstrap": {"resamples": boot, "seed": SEED, "block": "ISO week"}, "meter": net_source,
                 "gate": {"window_steps": control.GATE_WINDOW, "closed": control.GATE_CLOSED,
                          "meter_min_steps": control.METER_MODE_MIN_STEPS, "meter_quiet_kw": control.METER_MODE_MIN_KW,
                          "false_open_mean": FALSE_OPEN_MEAN},
                 "notes": ["test-year rows are not read",
                           "nothing is fitted on validation; the frozen M2.1 controller is M2.1 fitted on the whole "
                           "training split; the gate fits nothing",
                           "M2.1 structures (instant or lag) were chosen on validation in milestone 2.1, and the "
                           "section 12 diagnostics used validation (research doc 13.7)",
                           "the closure gate is a forecasting heuristic on measured valve history, not a "
                           "plant-availability model; historical forecasting only, never what-if",
                           "fully shut days are labelled from the run itself and used only to group results",
                           "observational prediction errors; no intervention ground truth"]},
        "zones": {}, "comparisons": {},
    }
    zone_losses: dict[str, dict[str, dict[str, Loss]]] = {}
    frozen_ctrls = {z: p["controller"] for z, p in cbundle["zones"].items()}
    cand_ctrls: dict[str, dict[str, float]] = {}
    for z, frozen in sorted(cbundle["zones"].items()):
        if z not in frames:
            result["zones"][z] = {"skipped": "no data"}
            continue
        rec, ls = evaluate_zone_validation(frames[z], score, tbundle["zones"][z], frozen, cand)
        rec["metrics"] = _summaries(ls, seasons=True)
        result["zones"][z], zone_losses[z] = rec, ls
        cand_ctrls[z] = {**frozen["controller"], "closure_gate": R3_CANDIDATES[cand]}
    power_losses: dict[str, dict[str, Loss]] = {}
    if cbundle.get("power") and "hvac_power" in loaded.weather:
        # 'split_refit' here is the frozen power structure refitted on the whole training split (training only)
        prec, power_losses = evaluate_power(loaded, tbundle, cbundle["power"], frames, train, score, frozen_ctrls,
                                            frozen_ctrls, {cand: cand_ctrls})
        prec["metrics"] = _summaries(power_losses, seasons=True)
        result["power"] = prec
    else:
        result["power"] = {"note": "UNAVAILABLE: no power model"}
    losses = {"zones": zone_losses, "power": power_losses}
    for metric in R3_VAL_ZONE_COMPARISONS:
        _compare_once(result, losses, "zones", metric, cand, VAL_REF, boot)
    for metric, c, ref in (("V1", cand, "persistence"), ("V1", VAL_REF, "persistence"), ("T_24h", cand, "persistence"),
                           ("V2", cand, "persistence")):
        _compare_once(result, losses, "zones", metric, c, ref, boot)
    for metric in ("E24_closed_loop", "PEAK24_closed_loop"):
        _compare_once(result, losses, "power", metric, cand, "split_refit", boot)
        _compare_once(result, losses, "power", metric, cand, "yesterday", boot)
    recs = [r["gate"] for r in result["zones"].values() if "gate" in r]
    n = sum(g["fully_shut_runs"] for g in recs)
    models = sorted({m for g in recs for m in g["false_open"]})
    result["r3_false_open"] = {"fully_shut_runs": n,
                               "rate": {m: (sum(g["false_open"].get(m, 0) for g in recs) / n if n else None) for m in models}}
    result["r3_validation_decision"] = r3_validation_decision(result, cand)
    return result


def _compare(result: dict[str, Any], all_losses: dict[str, Any], level: str, metric: str, cand: str, ref: str,
             boot: int) -> None:
    recs, rels = [], []
    for key, d in all_losses.items():
        if level == "zones" and metric == CRITERION:        # every (zone, horizon) weighted equally
            hs = [f"T_{h}" for h in rc.HORIZONS]
            ok = {z: ls for z, ls in d["zones"].items() if all(h in ls and cand in ls[h] and ref in ls[h] for h in hs)}
            c = {f"{z}|{h}": ls[h][cand] for z, ls in ok.items() for h in hs}
            r = {f"{z}|{h}": ls[h][ref] for z, ls in ok.items() for h in hs}
        elif level == "zones":
            c = {z: ls[metric][cand] for z, ls in d["zones"].items() if metric in ls and cand in ls[metric]}
            r = {z: ls[metric][ref] for z, ls in d["zones"].items() if metric in ls and ref in ls[metric]}
        else:
            ls = d["power"]
            c = {"building": ls[metric][cand]} if metric in ls and cand in ls[metric] else {}
            r = {"building": ls[metric][ref]} if metric in ls and ref in ls[metric] else {}
        rec, _, rel = boot_compare(c, r, B=boot)
        recs.append(rec)
        rels.append(rel)
    if all(r.get("zones", 0) == 0 for r in recs):
        return
    name = f"{metric}: {cand} vs {ref}"
    result["comparisons"][name] = {"level": "building mean of zones" if level == "zones" else "building meter",
                                   "metric": metric, "candidate": cand, "reference": ref,
                                   "directions": dict(zip(all_losses.keys(), recs)),
                                   "average": average_directions(recs, rels)}


def save(result: dict[str, Any], tag: str = "cv") -> Path:
    """JSON under <artefact root>/evaluations/<module>/<building>/, with its SHA-256 next to it.
    tag: 'cv' (cross-validation) or 'val' (validation confirmation)."""
    root = get_settings().artefact_root / "evaluations" / SERVICE / result["meta"]["building_id"]
    root.mkdir(parents=True, exist_ok=True)
    name = f"{result['meta']['stage'].lower()}-{tag}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:8]}.json"
    path = root / name
    text = json.dumps(result, indent=1, sort_keys=True, default=_json)
    path.write_text(text)
    (root / f"{name}.sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "\n")
    return path


def _json(x: Any) -> Any:
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.isoformat()
    return str(x)

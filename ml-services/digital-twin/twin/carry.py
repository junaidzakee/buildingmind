"""Carrying the model's recent error forward in the reported room temperature (research doc 13.22, remedy E5).

The frozen room model is replayed over the 24 h before the start with the measured valve. The error it ends with
(measured minus replayed, K) usually has a cause that lasts, such as people, a door or the sun on another wall. Part of it is
added to the predicted temperature t steps after the start:  k (1 - exp(-t / tau)) error,  0 <= k <= 1.

Only the reported temperature changes, by the same amount with and without the actions: valves, energy and every
difference between the two stay the twin's own. Uses the past only. Fitted per room on the training split.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from twin import control, rc

DAY = 96
TAU_STEPS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
FIT_STRIDE = 24


def errors_at(frame: pd.DataFrame, thermal: dict[str, Any], rows: np.ndarray | None = None) -> np.ndarray:
    """Per row: the error (K) of the 24-h replay that ends there; NaN where history or measurement is missing."""
    seg = rc.segments(frame, np.ones(len(frame), dtype=bool) if rows is None else rows, DAY, 1, thermal["kind"])
    out = np.full(len(frame), np.nan)
    if len(seg):
        out[seg.starts + DAY] = seg.Y[:, -1] - rc.simulate(thermal["structure"], thermal["params"], seg)[:, -1]
    return out


def correction(error: np.ndarray, k: float, tau: float, steps: int) -> np.ndarray:
    """What is added to the temperature after each step [S, steps]; a missing error adds nothing."""
    growth = 1.0 - np.exp(-np.arange(1, steps + 1) / tau)
    return np.nan_to_num(np.atleast_1d(error))[:, None] * k * growth


def fit(frame: pd.DataFrame, rows: np.ndarray, thermal: dict[str, Any]) -> dict[str, float]:
    """k and tau by least squares on 24-h runs of the rows. The errors come from data up to the last of these rows."""
    known = np.arange(len(frame)) <= np.flatnonzero(rows)[-1]
    seg = rc.segments(frame, rows, DAY, FIT_STRIDE, thermal["kind"])
    left = seg.Y - rc.simulate(thermal["structure"], thermal["params"], seg)
    error, seen = errors_at(frame, thermal, known)[seg.starts], np.isfinite(left)
    best: tuple[float, float, float] | None = None
    for tau in TAU_STEPS:
        x = correction(error, 1.0, tau, DAY)
        k = float(np.clip((x * np.where(seen, left, 0.0)).sum() / max((x * x * seen).sum(), 1e-9), 0.0, 1.0))
        cost = float(((left - k * x)[seen] ** 2).sum())
        if best is None or cost < best[0]:
            best = (cost, k, tau)
    return {"k": best[1], "tau_steps": best[2]}


def score(frame: pd.DataFrame, rows: np.ndarray, thermal: dict[str, Any], ctrl: dict[str, float],
          carry: dict[str, float]) -> dict[str, float]:
    """Closed-loop temperature RMSE per horizon with the correction (the plain one is control_training.score_zone's)."""
    error, out = errors_at(frame, thermal), {}
    for name, H in rc.HORIZONS.items():
        r = control.runs(frame, rows, H, rc.EVAL_STRIDE, thermal["kind"])
        T = control.closed_loop(thermal["structure"], thermal["params"], thermal["kind"], ctrl, r)[0]
        out[name] = rc.errors((T + correction(error[r.seg.starts], carry["k"], carry["tau_steps"], H))[:, -1], r.seg)["rmse"]
    return out

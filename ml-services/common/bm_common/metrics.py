"""Evaluation metrics shared by the modules (ARCHITECTURE section 5). Inputs are aligned
arrays; NaNs in either are ignored pairwise."""

from __future__ import annotations

import numpy as np


def _clean(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(t) & np.isfinite(p)
    return t[ok], p[ok]


def mae(y_true, y_pred) -> float:
    t, p = _clean(y_true, y_pred)
    return float(np.mean(np.abs(t - p))) if len(t) else float("nan")


def rmse(y_true, y_pred) -> float:
    t, p = _clean(y_true, y_pred)
    return float(np.sqrt(np.mean((t - p) ** 2))) if len(t) else float("nan")


def mape(y_true, y_pred, min_abs: float = 0.05) -> float:
    """Mean absolute percentage error (%), over points where |y_true| >= min_abs only:
    near-zero or negative-crossing loads (net power with PV) make plain MAPE meaningless."""
    t, p = _clean(y_true, y_pred)
    keep = np.abs(t) >= min_abs
    return float(np.mean(np.abs((t[keep] - p[keep]) / t[keep])) * 100) if keep.any() else float("nan")


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE (%), bounded 0..200; points where both are zero are skipped."""
    t, p = _clean(y_true, y_pred)
    denom = (np.abs(t) + np.abs(p)) / 2
    keep = denom > 0
    return float(np.mean(np.abs(t[keep] - p[keep]) / denom[keep]) * 100) if keep.any() else float("nan")


def mase(y_true, y_pred, y_naive) -> float:
    """MAE scaled by the MAE of a naive forecast on the same points (<1 beats naive)."""
    t, p = _clean(y_true, y_pred)
    t2, n = _clean(y_true, y_naive)
    base = np.mean(np.abs(t2 - n)) if len(t2) else float("nan")
    return float(np.mean(np.abs(t - p)) / base) if len(t) and base > 0 else float("nan")


def cv_rmse(y_true, y_pred) -> float:
    """Coefficient of variation of RMSE (%), as in ASHRAE Guideline 14."""
    t, p = _clean(y_true, y_pred)
    m = np.mean(t) if len(t) else 0.0
    return float(rmse(t, p) / abs(m) * 100) if len(t) and m != 0 else float("nan")


def r2(y_true, y_pred) -> float:
    t, p = _clean(y_true, y_pred)
    ss_tot = np.sum((t - np.mean(t)) ** 2) if len(t) else 0.0
    return float(1 - np.sum((t - p) ** 2) / ss_tot) if ss_tot > 0 else float("nan")


def regression_report(y_true, y_pred, y_naive=None) -> dict[str, float]:
    out = {"mae": mae(y_true, y_pred), "rmse": rmse(y_true, y_pred), "mape": mape(y_true, y_pred),
           "smape": smape(y_true, y_pred), "cv_rmse": cv_rmse(y_true, y_pred), "r2": r2(y_true, y_pred),
           "n": int(len(_clean(y_true, y_pred)[0]))}
    if y_naive is not None:
        out["mase"] = mase(y_true, y_pred, y_naive)
    return {k: (round(v, 6) if isinstance(v, float) and np.isfinite(v) else v) for k, v in out.items()}

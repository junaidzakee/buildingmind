"""90% prediction intervals (review finding H3).

Static: 5% and 95% quantiles of validation residuals, fixed after training. On SolAce the
day-ahead static interval covered 79% of the test year: the test year's load is higher and
more variable (std 0.133 vs 0.103 kW), and the misses fall in daytime hours and above the
interval. Calibrating on one half of the validation year and scoring the other half already
gave 84% day-ahead, so the 90% measured on validation was in-sample by construction.

Rolling (default): quantiles of the residuals of the last ROLLING_DAYS days whose target time
has already passed at the issue time, so only data available at the issue time is used. The
window was chosen on the validation year alone (calibrate Jul-Dec 2021, score Jan-Jun 2022):
day-ahead, 56 days gave 87-89% for all nine SolAce models, against 83-85% static, 83-84% with
hour-of-day quantiles and 85-87% with 14 or 28 days (docs/research/S1_FORECASTING.md).
Residuals from the training period are excluded because they are in-sample. With less than half a window of usable residuals the static interval is
used, and the response says which one was used.
"""

from __future__ import annotations

import pandas as pd

from forecasting import STEP_MIN

LEVEL = 0.9
Q_LOW, Q_HIGH = (1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2
ROLLING_DAYS = 56
STEPS_PER_DAY = 24 * 60 // STEP_MIN


def history_days(horizon_min: int) -> pd.Timedelta:
    """How far before the first issue time residual history is needed."""
    return pd.Timedelta(days=ROLLING_DAYS) + pd.Timedelta(minutes=horizon_min)


def rolling(residuals: pd.Series, horizon_min: int, fit_end: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    """Lower and upper offsets at each issue time of a regular 15-min UTC grid.

    residuals: y - prediction, indexed by issue time (NaN where unknown). The residual of
    issue time s is known once its target time s + h has passed, so at issue time t only
    residuals with s <= t - h are used. Residuals with issue time before fit_end are dropped
    (in-sample). Result is NaN where fewer than half a window is available."""
    r = residuals.copy()
    r[r.index < fit_end] = float("nan")
    known = r.shift(horizon_min // STEP_MIN)
    window = ROLLING_DAYS * STEPS_PER_DAY
    roll = known.rolling(window, min_periods=window // 2)
    return roll.quantile(Q_LOW), roll.quantile(Q_HIGH)


def with_fallback(lo: pd.Series, hi: pd.Series, static: tuple[float, float]) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Rolling offsets where available, else static; plus a boolean 'is_rolling' series."""
    is_rolling = lo.notna() & hi.notna()
    return lo.where(is_rolling, static[0]), hi.where(is_rolling, static[1]), is_rolling

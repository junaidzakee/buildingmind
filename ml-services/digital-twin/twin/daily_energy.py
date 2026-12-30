"""Expected HVAC thermal energy of the next 24 h, starting from yesterday's meter (research doc 13.21, amendment 9).

    kWh = w_twin E_twin + w_yesterday E_yesterday + w_temperature dB + w_solar dI + constant      (never below 0)

E_twin is the twin's simulated energy of the 24 h without any action, E_yesterday the metered energy of the 24 h
before the start, dB the change from yesterday in |mean outdoor temperature - 15 degC| and dI the change in mean
solar irradiance (kW/m2). w_twin and w_yesterday are >= 0. The weights are fitted on the training split only.

It estimates the untouched day. It is not used for the effect of actions, which stays the twin's own difference.
Pure: arrays in, arrays out.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import lsq_linear

STEPS = 96
BALANCE_DEGC = 15.0
WEIGHTS = ("twin", "yesterday", "temperature_kwh_per_k", "solar_kwh_per_kw_m2", "constant_kwh")


def weather_change(To: np.ndarray, solar: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """[dB, dI] per start: the 24 h from the start against the 24 h before (NaN where a value is missing)."""
    day = np.arange(STEPS)
    after, before = np.asarray(starts)[:, None] + day, np.asarray(starts)[:, None] - STEPS + day

    def distance(rows: np.ndarray) -> np.ndarray:
        return np.abs(To[rows].mean(axis=1) - BALANCE_DEGC)

    return np.column_stack([distance(after) - distance(before), solar[after].mean(axis=1) - solar[before].mean(axis=1)])


def _design(twin: np.ndarray, yesterday: np.ndarray, change: np.ndarray) -> np.ndarray:
    return np.column_stack([twin, yesterday, change, np.ones(len(twin))])


def fit(twin: np.ndarray, yesterday: np.ndarray, change: np.ndarray, metered: np.ndarray) -> dict[str, Any]:
    A = _design(twin, yesterday, change)
    ok = np.isfinite(A).all(axis=1) & np.isfinite(metered)
    lo = np.array([0.0, 0.0, -np.inf, -np.inf, -np.inf])
    w = lsq_linear(A[ok], metered[ok], bounds=(lo, np.full(len(lo), np.inf))).x
    return {"weights": [float(x) for x in w], "runs": float(ok.sum())}


def estimate(weights: Sequence[float], twin: np.ndarray, yesterday: np.ndarray, change: np.ndarray) -> np.ndarray:
    return np.clip(_design(twin, yesterday, change) @ np.asarray(weights, dtype=float), 0.0, None)

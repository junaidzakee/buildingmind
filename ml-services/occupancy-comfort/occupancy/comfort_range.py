"""Which air temperatures keep people comfortable, and how many people would not be satisfied.

The allowed range is where PMV stays within +-0.5 and the zone's temperature band (constraints.py) is
respected. The two can contradict each other, because the band is fixed all year and PMV depends on
clothing, humidity and air speed. If they do not overlap there is no range, and the reason says so.

This range follows from the comfort formula. It does not say how the building will respond to a
setpoint change, or how much energy is saved: that is S4's task.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
from pythermalcomfort.models import adaptive_en

from occupancy import constraints
from occupancy.comfort import PMV_LIMIT, Inputs, pmv_ppd

SEARCH = (-10.0, 50.0)   # degC; PMV crosses +-0.5 inside for any clothing and activity a request may give
STEPS = 40


def comfortable_temperatures(x: Inputs, standard: str = "ISO7730_PMV") -> tuple[np.ndarray, np.ndarray]:
    """For each item of x, the lowest and highest air temperature that is within the comfort limits, with
    the other inputs as they are and mean radiant temperature equal to air temperature. PMV rises with
    temperature, so bisection finds both ends. NaN where no end lies in SEARCH."""
    n = len(x.ta)
    if standard == "ADAPTIVE_EN16798":   # its own band instead of PMV
        a = adaptive_en(tdb=x.ta, tr=x.tr, t_running_mean=x.t_out, v=x.v, limit_inputs=False, round_output=False)
        return np.broadcast_to(np.asarray(a.tmp_cmf_cat_ii_low, dtype=float), n), np.broadcast_to(np.asarray(a.tmp_cmf_cat_ii_up, dtype=float), n)

    def pmv(t: np.ndarray) -> np.ndarray:
        return pmv_ppd(replace(x, ta=t, tr=t), standard)[0]

    ends = []
    for limit in (-PMV_LIMIT, PMV_LIMIT):
        low, high = np.full(n, SEARCH[0]), np.full(n, SEARCH[1])
        found = (pmv(low) <= limit) & (pmv(high) >= limit)
        for _ in range(STEPS):
            middle = (low + high) / 2
            below = pmv(middle) < limit
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        ends.append(np.where(found, high if limit < 0 else low, np.nan))   # the side that is within the limit
    return ends[0], ends[1]


def temperature_range(limits: dict[str, Any], temperature: float, comfortable: tuple[float, float]) -> dict[str, Any]:
    """limits: a result of constraints.py; comfortable: one zone's ends from comfortable_temperatures.
    Room to move is given in both directions; which one applies is not decided here."""
    band = limits["t_min_degc"], limits["t_max_degc"]
    low, high = band
    if limits["strictness"] == "UNOCCUPIED":
        reason = f"nobody expected; setback band {band[0]:g} to {band[1]:g} degC"
    else:
        cold, warm = comfortable
        if math.isnan(cold) or math.isnan(warm):
            return _none(f"no temperature between {SEARCH[0]:g} and {SEARCH[1]:g} degC is comfortable with these inputs")
        low, high = max(cold, band[0]), min(warm, band[1])
        if low > high:
            return _none(f"comfortable at {cold:.1f} to {warm:.1f} degC, but the {limits['strictness']} band is "
                         f"{band[0]:g} to {band[1]:g} degC; they do not overlap")
        reason = (f"lower end from the {'comfort limit' if cold >= band[0] else 'temperature band'}, "
                  f"upper end from the {'comfort limit' if warm <= band[1] else 'temperature band'}")
    low, high = math.ceil(low * 100 - 1e-6) / 100, math.floor(high * 100 + 1e-6) / 100   # rounded inwards
    if low > high:
        return _none(f"the comfortable range and the {limits['strictness']} band meet in less than 0.01 K")
    return {"t_min_degc": low, "t_max_degc": high,
            "position": "BELOW" if temperature < low else "ABOVE" if temperature > high else "INSIDE",
            "room_to_raise_k": round(max(0.0, high - temperature), 2), "room_to_lower_k": round(max(0.0, temperature - low), 2),
            "reason": reason}


def _none(reason: str) -> dict[str, Any]:
    return {"t_min_degc": None, "t_max_degc": None, "position": None, "room_to_raise_k": None, "room_to_lower_k": None,
            "reason": reason}


def expected_dissatisfied(count: float | None, presence_prob: float | None, ppd: float) -> tuple[float | None, str | None]:
    """People expected to be dissatisfied, count x PPD / 100, or None and why it is not known."""
    if count is None:
        return None, "no count is known for this zone"
    if constraints.uncounted(count, presence_prob):
        return None, f"presence is likely (presence_prob={presence_prob:g}) but the predicted count is 0"
    return round(count * ppd / 100, 2), None

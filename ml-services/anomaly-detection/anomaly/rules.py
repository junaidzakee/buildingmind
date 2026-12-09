"""Deterministic waste, HVAC and sensor checks on one scope (step masks).

These run next to the detectors and do not need a model. Each rule only uses signals the scope
really has; a rule whose inputs are missing never fires (it is not assumed false or true).

| rule                    | type               | condition (per 15-min step)                                         | min. duration |
| empty_load              | EMPTY_ROOM_LOAD    | measured occupancy 0 and load above the 95th pct of training empty load | 30 min    |
| simultaneous_heat_cool  | HVAC_INEFFICIENCY  | heating and cooling both > 0.1 kW (or both valves > 5 %)             | 1 h           |
| setpoint_unmet          | HVAC_INEFFICIENCY  | a zone's valve >= 95 % open, temperature > 1.5 K from setpoint, and   | 2 h          |
|                         |                    | no setpoint change in the last 2 h (recovery after a setback)         |              |
| season_mismatch         | HVAC_INEFFICIENCY  | heating with outdoor >= 22 degC, or cooling with outdoor <= 10 degC  | 1 h           |
| negative_or_implausible | SENSOR_FAULT       | a non-negative meter < -0.05 kW, or zone temperature outside 5..40 degC | 15 min      |
| flatline                | SENSOR_FAULT       | an energy signal repeats the same value above 0.1 kW for >= 6 h       | 6 h           |

Signed and net meters are never "negative": electric_power_total is net of PV on NEST units and
hvac_power is signed (cooling negative) on DFAB, as their dataset mappings state. Idle readings
(a meter at 0.001 kW for days) are "off", not frozen, so flatline ignores values up to 0.1 kW.

Valves count as heating or cooling valves only where the point type says so (heating_valve_position,
cooling_valve_position). A plain valve_position serves whichever medium the zone gets (DFAB: one
valve for heating and cooling), so it feeds setpoint_unmet but never the heat/cool rules.

Synthetic occupancy schedules never drive empty_load: only measured occupancy says a room is empty.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

RULES: dict[str, dict[str, Any]] = {
    "empty_load": {"type": "EMPTY_ROOM_LOAD", "min_steps": 2,
                   "effect": "load above the usual empty-room load while measured occupancy is zero"},
    "simultaneous_heat_cool": {"type": "HVAC_INEFFICIENCY", "min_steps": 4, "effect": "heating and cooling at the same time"},
    "setpoint_unmet": {"type": "HVAC_INEFFICIENCY", "min_steps": 8,
                       "effect": "valve saturated but zone temperature more than 1.5 K from setpoint"},
    "season_mismatch": {"type": "HVAC_INEFFICIENCY", "min_steps": 4,
                        "effect": "heating in warm weather or cooling in cold weather"},
    "negative_or_implausible": {"type": "SENSOR_FAULT", "min_steps": 1,
                                "effect": "physically implausible reading (negative consumption or zone temperature outside 5-40 degC)"},
    "flatline": {"type": "SENSOR_FAULT", "min_steps": 24, "effect": "energy reading frozen at one non-zero value"},
}
FLATLINE_STEPS = 24
ON_KW = 0.1
# meters that cannot be negative by definition (the coil power of the LBNL benchmark is computed >= 0)
NON_NEGATIVE = ("electric_power_gross", "heating_power", "cooling_power", "lighting_power", "plug_power", "fan_power",
                "zone_load", "coil_thermal_power")


def training_stats(frame: pd.DataFrame, targets: list[str], train: np.ndarray) -> dict[str, Any]:
    """Per-scope reference values from training rows only."""
    f = frame[train]
    # absolute load: on net-of-PV or signed meters the plain mean is near zero and meaningless as a scale
    load_scale = float(np.nanmean(np.abs(f["load"]))) if f["load"].notna().any() else None
    stats: dict[str, Any] = {"daily_kwh": None if load_scale is None else load_scale * 24, "load_scale": load_scale,
                             "target_std": {t: float(np.nanstd(f[t])) for t in targets},
                             # share of negative training load: > 1 % marks a net meter (e.g. net of PV), whose
                             # "waste" cannot separate extra consumption from lower on-site generation
                             "negative_share": float((f["load"] < 0).mean()) if f["load"].notna().any() else 0.0}
    if "occupied" in f:
        empty = f.loc[f["occupied"] == 0, "load"].dropna()
        if len(empty) >= 50:
            stats["empty_median_kw"] = float(empty.median())
            stats["empty_p95_kw"] = float(empty.quantile(0.95))
    return stats


def _col(frame: pd.DataFrame, name: str) -> pd.Series | None:
    return frame[name] if name in frame and frame[name].notna().any() else None


def masks(frame: pd.DataFrame, targets: list[str], stats: dict[str, Any], primary: str) -> dict[str, np.ndarray]:
    """primary: the point type the 'load' column holds (decides whether it can be negative)."""
    n = len(frame)
    out: dict[str, np.ndarray] = {}
    occ = _col(frame, "occupied")
    if occ is not None and "empty_p95_kw" in stats:
        out["empty_load"] = ((occ == 0) & (frame["load"] > stats["empty_p95_kw"])).to_numpy()
    heat, cool = _col(frame, "heating_power"), _col(frame, "cooling_power")
    hv, cv = _col(frame, "heating_valve"), _col(frame, "cooling_valve")
    if heat is not None and cool is not None:
        out["simultaneous_heat_cool"] = ((heat > ON_KW) & (cool > ON_KW)).to_numpy()
    elif hv is not None and cv is not None:
        out["simultaneous_heat_cool"] = ((hv > 0.05) & (cv > 0.05)).to_numpy()
    unmet = _col(frame, "setpoint_unmet_zones")
    if unmet is not None:
        out["setpoint_unmet"] = (unmet >= 1).to_numpy()
    t_out = _col(frame, "outdoor_temperature")
    if t_out is not None:
        m = np.zeros(n, bool)
        heating = heat if heat is not None else (hv > 0.05 if hv is not None else None)
        cooling = cool if cool is not None else (cv > 0.05 if cv is not None else None)
        if heating is not None:
            m |= ((heating > ON_KW) if heat is not None else heating).to_numpy() & (t_out >= 22).to_numpy()
        if cooling is not None:
            m |= ((cooling > ON_KW) if cool is not None else cooling).to_numpy() & (t_out <= 10).to_numpy()
        if heating is not None or cooling is not None:
            out["season_mismatch"] = m
    bad = np.zeros(n, bool)
    for t in targets:
        if (primary if t == "load" else t) in NON_NEGATIVE:
            bad |= (frame[t] < -0.05).to_numpy()
    zt = _col(frame, "zone_temperature")
    if zt is not None:
        bad |= ((zt < 5) | (zt > 40)).to_numpy()
    out["negative_or_implausible"] = bad
    flat = np.zeros(n, bool)
    for t in targets:
        if stats["target_std"].get(t, 0) > 1e-6:
            s = frame[t]
            same = (s == s.shift(1)) & (s.abs() > ON_KW)
            run = same.groupby((~same).cumsum()).cumsum()
            ends = np.flatnonzero((run >= FLATLINE_STEPS - 1).to_numpy())
            for e in ends:
                flat[max(0, e - FLATLINE_STEPS + 1):e + 1] = True
    out["flatline"] = flat
    return {k: np.nan_to_num(v.astype(float), nan=0.0).astype(bool) for k, v in out.items()}

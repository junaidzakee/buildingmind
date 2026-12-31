"""Feature construction for direct multi-horizon forecasting.

A row describes issue time t and predicts the target at t + h. Everything used is known
at t, with one documented assumption: for the weather context, the observed weather at
t + h stands in for a weather forecast (a "perfect forecast" proxy; real forecasts would
be less accurate). Occupancy uses what is measured at t; a synthetic occupancy series is
a fixed schedule, so its value at t + h is known in advance and may be used as an input
(never as a target, CLAUDE.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from bm_common.problems import ApiError
from forecasting import HVAC_CONTEXTS, STEP_MIN

WEATHER = ("outdoor_temperature", "solar_irradiance", "outdoor_humidity")
HVAC_POWER = ("heating_power", "cooling_power", "hvac_power")     # hvac_power is signed: cooling negative
HVAC_VALVES = ("zone_valve_mean", "zone_valve_open_share")
HVAC_ON_KW = 0.1
STEPS_PER_DAY = 24 * 60 // STEP_MIN
STEPS_PER_WEEK = 7 * STEPS_PER_DAY


@dataclass
class FeatureSet:
    X: pd.DataFrame
    y: pd.Series              # target at t + h, indexed by issue time t
    naive: pd.Series          # seasonal-naive forecast of the same target (value one day earlier)
    occupancy_source: str | None = None
    assumptions: list[dict] = field(default_factory=list)


def occupancy_source(frame: pd.DataFrame) -> str | None:
    if "occupancy_presence" in frame and frame["occupancy_presence"].notna().any():
        return "MEASURED_PRESENCE"
    if "occupancy_count" in frame and frame["occupancy_count"].notna().any():
        return "MEASURED_COUNT"
    if "occupancy_synthetic" in frame and frame["occupancy_synthetic"].notna().any():
        return "SYNTHETIC_SCHEDULE"
    return None


def hvac_status(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """The HVAC status up to each issue time: every signal the building has, now and averaged over the
    last hour and day, and whether the HVAC runs. The target itself is left out: its history is there
    already."""
    power = [c for c in HVAC_POWER if c != target and c in frame and frame[c].notna().any()]
    valves = [c for c in HVAC_VALVES if c in frame and frame[c].notna().any()]
    if not power and not valves:
        raise ApiError("CAPABILITY_MISSING", "no HVAC data for the HVAC context", missing=["hvac_power"])
    out = {}
    for c in (*power, *valves):
        out[f"{c}_now"] = frame[c]
        out[f"{c}_mean_1h"] = frame[c].rolling(4, min_periods=1).mean()
        out[f"{c}_mean_24h"] = frame[c].rolling(STEPS_PER_DAY, min_periods=STEPS_PER_DAY // 2).mean()
    signs = pd.concat([(frame[c].abs() > HVAC_ON_KW).where(frame[c].notna()).astype(float) for c in power]
                      + [(frame[c] > 0).where(frame[c].notna()).astype(float) for c in valves if c == "zone_valve_open_share"],
                      axis=1)
    out["hvac_running"] = signs.max(axis=1)        # unknown only where no signal is known
    return pd.DataFrame(out, index=frame.index)


def build(frame: pd.DataFrame, target: str, horizon_min: int, context_set: str, timezone: str,
          holidays: set[date], sequence_steps: int = 0) -> FeatureSet:
    """sequence_steps > 0 adds the window of recent load the deep models read: seq_lag_000 is the
    load at the issue time, seq_lag_001 the step before, and so on (all known at the issue time)."""
    if target not in frame:
        raise ApiError("CAPABILITY_MISSING", f"no '{target}' data in range", missing=[target])
    h = horizon_min // STEP_MIN
    y_now = frame[target]
    X = pd.DataFrame(index=frame.index)
    for k in range(4):
        X[f"lag_{k}"] = y_now.shift(k)
    X["same_time_yesterday"] = y_now.shift(STEPS_PER_DAY - h) if h <= STEPS_PER_DAY else np.nan
    X["same_time_last_week"] = y_now.shift(STEPS_PER_WEEK - h)
    X["roll_mean_1h"] = y_now.rolling(4, min_periods=2).mean()
    X["roll_mean_24h"] = y_now.rolling(STEPS_PER_DAY, min_periods=STEPS_PER_DAY // 2).mean()

    when = (frame.index + pd.Timedelta(minutes=horizon_min)).tz_convert(timezone)
    hour = when.hour + when.minute / 60.0
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    X["dow_sin"] = np.sin(2 * np.pi * when.day_of_week / 7)
    X["dow_cos"] = np.cos(2 * np.pi * when.day_of_week / 7)
    X["is_weekend"] = (when.day_of_week >= 5).astype(float)
    X["is_holiday"] = np.array([d in holidays for d in when.date], dtype=float)
    X["doy_sin"] = np.sin(2 * np.pi * when.day_of_year / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * when.day_of_year / 365.25)

    fs_assumptions: list[dict] = []
    if context_set in ("ENERGY_WEATHER", "ENERGY_WEATHER_OCCUPANCY"):
        found = [w for w in WEATHER if w in frame and frame[w].notna().any()]
        if not found:
            raise ApiError("CAPABILITY_MISSING", "no weather data for the weather context",
                           missing=["outdoor_temperature"])
        for w in found:
            X[f"{w}_at_target"] = frame[w].shift(-h)
            X[f"{w}_now"] = frame[w]
        fs_assumptions.append({"field": "weather", "value": None, "unit": None,
                               "reason": "observed weather at the target time is used as a perfect weather forecast"})
        for w in sorted(set(WEATHER) - set(found)):
            fs_assumptions.append({"field": w, "value": None, "unit": None, "reason": "not available for this building"})

    if context_set in ("ENERGY_WEATHER_KNOWN", *HVAC_CONTEXTS):
        # Weather observed up to the issue time only: no forecast, so nothing after t is used.
        # The lower bound of what weather can add (ENERGY_WEATHER, with observed weather at the
        # target time, is the upper bound); a real weather forecast lies in between.
        found = [w for w in WEATHER if w in frame and frame[w].notna().any()]
        if not found:
            raise ApiError("CAPABILITY_MISSING", "no weather data for the weather context",
                           missing=["outdoor_temperature"])
        for w in found:
            X[f"{w}_now"] = frame[w]
            X[f"{w}_mean_24h"] = frame[w].rolling(STEPS_PER_DAY, min_periods=STEPS_PER_DAY // 2).mean()
            if h < STEPS_PER_DAY:   # value one day before the target time, already observed at t
                X[f"{w}_target_time_yesterday"] = frame[w].shift(STEPS_PER_DAY - h)
        fs_assumptions.append({"field": "weather", "value": None, "unit": None,
                               "reason": "only weather observed up to the issue time is used (no weather forecast)"})
        for w in sorted(set(WEATHER) - set(found)):
            fs_assumptions.append({"field": w, "value": None, "unit": None, "reason": "not available for this building"})

    if context_set in HVAC_CONTEXTS:
        X = pd.concat([X, hvac_status(frame, target)], axis=1)
        fs_assumptions.append({"field": "hvac", "value": None, "unit": None,
                               "reason": "HVAC status measured up to the issue time is used; its future operation is not known"})

    source = None
    if context_set == "ENERGY_WEATHER_OCCUPANCY":
        source = occupancy_source(frame)
        if source is None:
            raise ApiError("CAPABILITY_MISSING", "no occupancy data for the occupancy context",
                           missing=["occupancy_presence", "occupancy_measured"])
        if "occupancy_presence" in frame and frame["occupancy_presence"].notna().any():
            X["presence_now"] = frame["occupancy_presence"]
            X["presence_last_1h"] = frame["occupancy_presence"].rolling(4, min_periods=1).mean()
            X["presence_same_time_yesterday"] = frame["occupancy_presence"].shift(STEPS_PER_DAY - h) \
                if h <= STEPS_PER_DAY else np.nan
        if "occupancy_count" in frame and frame["occupancy_count"].notna().any():
            X["count_now"] = frame["occupancy_count"]
        if "occupancy_synthetic" in frame and frame["occupancy_synthetic"].notna().any():
            X["schedule_at_target"] = frame["occupancy_synthetic"].shift(-h)
            fs_assumptions.append({"field": "occupancy_synthetic", "value": None, "unit": "count",
                                   "reason": "synthetic occupancy used only as a known schedule input"})

    if sequence_steps:
        X = pd.concat([X, pd.DataFrame({f"seq_lag_{k:03d}": y_now.shift(k) for k in range(sequence_steps)},
                                       index=X.index)], axis=1)

    y = y_now.shift(-h)
    naive = y_now.shift(STEPS_PER_DAY - h) if h <= STEPS_PER_DAY else y_now.shift(STEPS_PER_WEEK - h)
    return FeatureSet(X=X, y=y, naive=naive, occupancy_source=source, assumptions=fs_assumptions)

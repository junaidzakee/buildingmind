"""Detector inputs for one scope, and the context baseline that gives expected consumption.

Two feature sets (the context ablation the specification asks for):
- ENERGY_ONLY (context_aware = false): each energy signal, its 15-min change, and its 1-h mean
  and standard deviation. Nothing about weather, time or occupancy.
- CONTEXT (context_aware = true): the above, plus each signal's residual against the context
  baseline, plus weather, local calendar, occupancy and HVAC state.

Ablation input sets (experiments only, never served; the API has context_aware true/false):
- CONTEXT_NO_HVAC: energy + residual + weather, calendar, occupancy and schedule (no HVAC state);
- HVAC_NO_CONTEXT: energy + HVAC state (no residual, weather, calendar, occupancy or schedule).
They separate the effect of context (what the building does not control) from that of extra HVAC
sensor channels, which CONTEXT adds at the same time.

Context baseline: expected consumption given only what the building does not control - weather,
local time, occupancy (or the operating schedule: setpoints, equipment mode). HVAC state
(valves, temperatures) is deliberately not a baseline input, so HVAC waste is not explained
away. One gradient-boosted regressor per energy signal, fitted on training rows only.
More measured people never lower the expected load (MORE_PEOPLE_NEVER_LESS): with few
training days the unconstrained fit learned the opposite in one ROBOD room, so a crowded room looked more
anomalous than an empty one. Synthetic schedules are not constrained: they are not people.

Scaling: robust (median, IQR floored at half the standard deviation) from training rows,
clipped to +-50; missing context inputs are
set to the training median (0 after scaling). A row is scored only if its primary signal
('load') is present.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

WEATHER = ("outdoor_temperature", "solar_irradiance", "dew_point_temperature", "outdoor_humidity")
OCCUPANCY = ("occupancy_count", "occupied", "occupancy_schedule")
SCHEDULE = ("zone_heating_setpoint", "zone_cooling_setpoint", "equipment_mode")
HVAC_STATE = ("zone_temperature", "valve_mean", "cooling_valve", "heating_valve", "window_open", "supply_air_temperature",
              "mixed_air_temperature", "fan_speed", "damper_position", "setpoint_error", "supply_air_flow",
              "outdoor_air_flow")
CALENDAR = ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend")
MORE_PEOPLE_NEVER_LESS = ("occupancy_count", "occupied")
PEOPLE_MAY_LOWER = ("heating_power", "hvac_power")   # people heat a room; hvac_power is signed on DFAB
CLIP = 50.0
# input set -> (residual against the baseline, weather/calendar/occupancy/schedule, HVAC state)
INPUT_SETS = {"CONTEXT": (True, True, True), "ENERGY_ONLY": (False, False, False),
              "CONTEXT_NO_HVAC": (True, True, False), "HVAC_NO_CONTEXT": (False, False, True)}


def calendar(index: pd.DatetimeIndex, timezone: str) -> pd.DataFrame:
    local = index.tz_convert(timezone)
    hour = local.hour + local.minute / 60
    return pd.DataFrame({"hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
                         "dow_sin": np.sin(2 * np.pi * local.day_of_week / 7),
                         "dow_cos": np.cos(2 * np.pi * local.day_of_week / 7),
                         "is_weekend": (local.day_of_week >= 5).astype(float)}, index=index)


def fit_baseline(B: pd.DataFrame, target: str, y: pd.Series) -> HistGradientBoostingRegressor:
    """Expected value of one energy signal from context (people constraint: module docstring)."""
    limit = [int(target not in PEOPLE_MAY_LOWER and c in MORE_PEOPLE_NEVER_LESS) for c in B.columns]
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=40,
                                         random_state=42, monotonic_cst=limit if any(limit) else None,
                                         ).fit(B.to_numpy(dtype=float), y.to_numpy(dtype=float))


def _energy(frame: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    cols = {}
    for t in targets:
        s = frame[t]
        cols[t] = s
        cols[f"{t}_diff"] = s - s.shift(1)
        cols[f"{t}_mean_1h"] = s.rolling(4, min_periods=2).mean()
        cols[f"{t}_std_1h"] = s.rolling(4, min_periods=2).std()
    return pd.DataFrame(cols, index=frame.index)


@dataclass
class Prepared:
    X: np.ndarray            # scaled detector inputs, rows = frame index
    raw: pd.DataFrame        # unscaled detector inputs (for explanations)
    expected: pd.DataFrame   # expected value of each target (context baseline)
    valid: np.ndarray        # rows that can be scored


class FeatureBuilder:
    """Fitted on a scope's training rows; stores only numpy arrays, lists and sklearn models."""

    def __init__(self, targets: list[str], context_aware: bool, timezone: str, inputs: str | None = None):
        self.targets, self.context_aware, self.timezone = list(targets), bool(context_aware), timezone
        self.inputs = inputs or ("CONTEXT" if context_aware else "ENERGY_ONLY")
        if self.inputs not in INPUT_SETS:
            raise ValueError(f"unknown input set {self.inputs}")
        self.baseline_inputs: list[str] = []
        self.baselines: dict[str, Any] = {}
        self.context_columns: list[str] = []
        self.columns: list[str] = []
        self.median: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.residual_scale: dict[str, float] = {}

    def _base_inputs(self, frame: pd.DataFrame) -> pd.DataFrame:
        cal = calendar(frame.index, self.timezone)
        cols = {c: frame[c] for c in (*WEATHER, *OCCUPANCY, *SCHEDULE) if c in frame}
        return pd.concat([pd.DataFrame(cols, index=frame.index), cal], axis=1)

    def expected(self, frame: pd.DataFrame) -> pd.DataFrame:
        B = self._base_inputs(frame).reindex(columns=self.baseline_inputs)
        return pd.DataFrame({t: self.baselines[t].predict(B.to_numpy(dtype=float)) for t in self.targets},
                            index=frame.index)

    def _sets(self) -> tuple[bool, bool, bool]:
        # models saved before input sets existed carry only context_aware
        return INPUT_SETS[getattr(self, "inputs", None) or ("CONTEXT" if self.context_aware else "ENERGY_ONLY")]

    def _raw(self, frame: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
        residual, context, _ = self._sets()
        parts = [_energy(frame, self.targets)]
        if residual:
            parts.append(pd.DataFrame({f"{t}_resid": frame[t] - expected[t] for t in self.targets}, index=frame.index))
        names = [c for c in self.context_columns if c not in CALENDAR]
        if names:
            parts.append(pd.DataFrame({c: frame[c] for c in names if c in frame}, index=frame.index).reindex(columns=names))
        if context:
            parts.append(calendar(frame.index, self.timezone))
        return pd.concat(parts, axis=1)

    def fit(self, frame: pd.DataFrame, train: np.ndarray) -> FeatureBuilder:
        B = self._base_inputs(frame)
        self.baseline_inputs = [c for c in B.columns if B.loc[train, c].notna().any()]
        for t in self.targets:
            rows = train & frame[t].notna().to_numpy()
            if rows.sum() < 100:
                raise ValueError(f"too few training rows with {t}: {int(rows.sum())}")
            self.baselines[t] = fit_baseline(B.loc[rows, self.baseline_inputs], t, frame.loc[rows, t])
        _, context, hvac = self._sets()
        groups = (*((WEATHER, OCCUPANCY, SCHEDULE) if context else ()), *((HVAC_STATE,) if hvac else ()))
        self.context_columns = [c for g in groups for c in g if c in frame and frame.loc[train, c].notna().any()] + (
            list(CALENDAR) if context else [])
        expected = self.expected(frame)
        raw = self._raw(frame, expected)
        self.columns = list(raw.columns)
        R = raw.loc[train].to_numpy(dtype=float)
        self.median = np.nanmedian(R, axis=0)
        q75, q25 = np.nanpercentile(R, 75, axis=0), np.nanpercentile(R, 25, axis=0)
        iqr = (q75 - q25) / 1.349
        std = np.nanstd(R, axis=0)
        # floor at half the standard deviation: sparse signals (mostly zero, e.g. coil power) have a
        # near-zero IQR, which would push most non-zero rows to the clip and make scores tie
        self.scale = np.where(np.maximum(iqr, 0.5 * std) > 1e-9, np.maximum(iqr, 0.5 * std), 1.0)
        self.median = np.where(np.isnan(self.median), 0.0, self.median)
        for t in self.targets:
            r = (frame[t] - expected[t]).to_numpy()[train]
            r = r[~np.isnan(r)]
            mad = 1.4826 * np.median(np.abs(r - np.median(r))) if len(r) else 0.0
            self.residual_scale[t] = float(mad if mad > 1e-9 else (np.std(r) if len(r) and np.std(r) > 1e-9 else 1.0))
        return self

    def transform(self, frame: pd.DataFrame) -> Prepared:
        expected = self.expected(frame)
        raw = self._raw(frame, expected).reindex(columns=self.columns)
        X = (raw.to_numpy(dtype=float) - self.median) / self.scale
        X = np.clip(np.nan_to_num(X, nan=0.0), -CLIP, CLIP)
        valid = frame["load"].notna().to_numpy() & raw[f"{self.targets[0]}_diff"].notna().to_numpy()
        return Prepared(X.astype(np.float32), raw, expected, valid)

    def threshold_columns(self) -> list[int]:
        """Columns the statistical threshold watches: residuals (context) or levels (energy only)."""
        names = [f"{t}_resid" for t in self.targets] if self._sets()[0] else list(self.targets)
        return [self.columns.index(n) for n in names]

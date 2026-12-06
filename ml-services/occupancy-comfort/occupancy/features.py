"""Features for direct multi-horizon zone occupancy prediction, pooled over the zones of one
building (a zone indicator tells them apart).

For issue time t and horizon h (k = h / 15 steps) the targets are presence and count at t + h.
Inputs are known at t: the zone's occupancy now and in the last 45 minutes, its value at the
target's time of day yesterday and last week, its rolling means, the calendar at the target
time (building's local time), and, for WITH_SENSORS, live sensor readings and their change over
the last hour. A target counts only if it was measured (quality 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bm_common.problems import ApiError
from occupancy import SENSOR_TYPES, STEP_MIN

DAY = 24 * 60 // STEP_MIN
WEEK = 7 * DAY


@dataclass
class FeatureSet:
    X: pd.DataFrame            # one row per (zone, issue time)
    meta: pd.DataFrame         # zone, issue, target_time
    presence: pd.Series        # target presence (0/1, NaN when not measured)
    count: pd.Series           # target count (NaN when not measured or no count capability)
    persistence: pd.DataFrame  # naive baselines: value now, value at the target's time yesterday


def _presence(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    if "occupancy_presence" in frame and frame["occupancy_presence"].notna().any():
        return (frame["occupancy_presence"] > 0.5).astype(float).where(frame["occupancy_presence"].notna()), \
            frame["occupancy_presence_measured"]
    count = frame.get("occupancy_count", pd.Series(np.nan, index=frame.index))
    return (count > 0).astype(float).where(count.notna()), frame["occupancy_count_measured"]


def _calendar(index: pd.DatetimeIndex, timezone: str) -> pd.DataFrame:
    local = index.tz_convert(timezone)
    hour = local.hour + local.minute / 60
    return pd.DataFrame({"hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
                         "dow_sin": np.sin(2 * np.pi * local.day_of_week / 7),
                         "dow_cos": np.cos(2 * np.pi * local.day_of_week / 7),
                         "is_weekend": (local.day_of_week >= 5).astype(float)}, index=index)


def _history(s: pd.Series, name: str, k: int) -> dict[str, pd.Series]:
    out = {f"{name}_lag_{i}": s.shift(i) for i in range(4)}
    out[f"{name}_roll_1h"] = s.rolling(4, min_periods=1).mean()
    out[f"{name}_roll_24h"] = s.rolling(DAY, min_periods=DAY // 4).mean()
    if k <= DAY:
        out[f"{name}_same_time_yesterday"] = s.shift(DAY - k)
    out[f"{name}_same_time_last_week"] = s.shift(WEEK - k)
    return out


def build(frames: dict[str, pd.DataFrame], zones: list[str], horizon_min: int, feature_set: str, timezone: str,
          has_count: bool, sensors: list[str] | None = None) -> FeatureSet:
    """frames: zone -> 15-min frame from data.load_zones; zones: the model's zone order."""
    k = horizon_min // STEP_MIN
    sensors = [s for s in (sensors if sensors is not None else SENSOR_TYPES)
               if any(s in f and f[s].notna().any() for f in frames.values())]
    if feature_set == "WITH_SENSORS" and not sensors:
        raise ApiError("CAPABILITY_MISSING", "no occupancy-related indoor sensors for the WITH_SENSORS feature set",
                       missing=list(SENSOR_TYPES))
    parts, metas, presences, counts, naive = [], [], [], [], []
    for zone, frame in frames.items():
        presence, presence_measured = _presence(frame)
        cols = _history(presence, "presence", k)
        count = frame.get("occupancy_count", pd.Series(np.nan, index=frame.index)) if has_count else None
        if count is not None:
            cols.update(_history(count, "count", k))
        X = pd.DataFrame(cols, index=frame.index)
        target_index = frame.index + pd.Timedelta(minutes=horizon_min)
        X = X.join(_calendar(target_index, timezone).set_axis(frame.index))
        for z in zones:
            X[f"zone_{z}"] = float(z == zone)
        if feature_set == "WITH_SENSORS":
            for s in sensors:
                v = frame[s] if s in frame else pd.Series(np.nan, index=frame.index)
                X[f"{s}_now"] = v
                X[f"{s}_change_1h"] = v - v.shift(4)
        y_presence = presence.shift(-k).where(presence_measured.shift(-k, fill_value=False).astype(bool))
        y_count = (count.shift(-k).where(frame["occupancy_count_measured"].shift(-k, fill_value=False).astype(bool))
                   if count is not None else pd.Series(np.nan, index=frame.index))
        keep = presence.notna().to_numpy()  # an observation at the issue time is required
        parts.append(X[keep])
        metas.append(pd.DataFrame({"zone": zone, "issue": frame.index[keep], "target_time": target_index[keep]}))
        presences.append(y_presence[keep])
        counts.append(y_count[keep])
        naive.append(pd.DataFrame({
            "presence_now": presence[keep].to_numpy(),
            "presence_yesterday": presence.shift(DAY - k)[keep].to_numpy() if k <= DAY else np.nan,
            "count_now": count[keep].to_numpy() if count is not None else np.nan,
            "count_yesterday": count.shift(DAY - k)[keep].to_numpy() if count is not None and k <= DAY else np.nan}))
    X = pd.concat(parts, ignore_index=True)
    X = X.reindex(columns=sorted(X.columns))
    return FeatureSet(X, pd.concat(metas, ignore_index=True), pd.concat(presences, ignore_index=True),
                      pd.concat(counts, ignore_index=True), pd.concat(naive, ignore_index=True))

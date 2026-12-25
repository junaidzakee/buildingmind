"""Features for direct multi-horizon zone occupancy prediction, pooled over the zones of one
building (a zone indicator tells them apart).

For issue time t and horizon h (k = h / 15 steps) the targets are presence and count at t + h.
Inputs are known at t: the zone's occupancy now and in the last 45 minutes, its value at the
target's time of day yesterday and last week, its rolling means, the calendar at the target
time (building's local time), and, for WITH_SENSORS, live sensor readings and their change over
the last hour. CALENDAR_HOLIDAYS adds whether the target's local date is a public holiday and,
when the training data span a full year, its day of the year; WITH_TEMPERATURE adds indoor and
outdoor temperature up to the issue time (never at the target time: no weather forecast is
assumed); CALENDAR_HOLIDAYS_TEMPERATURE adds both. A target counts only if it was measured (quality 0).

Presence means "anyone in the zone during the 15-min step": count > 0 where a count exists at
that step, else the presence series > 0. Datasets resample counts with max and binary presence
with mean, so both read the same way (ROBOD: occupied 5 of 15 minutes is present, count >= 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from bm_common.problems import ApiError
from bm_common.regions import holiday_region
from occupancy import HOLIDAY_SETS, SENSOR_TYPES, SEQUENCE_STEPS, STEP_MIN, TEMPERATURE_SETS, TEMPERATURE_TYPES

DAY = 24 * 60 // STEP_MIN
WEEK = 7 * DAY
# Occupancy history inputs by cause: suffix of the assumption field -> column endings and wording.
HISTORY_GAPS = {
    "recent": {"lag_0": "gaps in the last 45 min", "lag_1": "gaps in the last 45 min",
               "lag_2": "gaps in the last 45 min", "lag_3": "gaps in the last 45 min",
               "roll_1h": "gaps in the last 45 min", "roll_24h": "under 6 h of values in the last 24 h",
               **{f"seq_{i:03d}": "gaps in the last 45 min" for i in range(4)}},
    "last_8h": {f"seq_{i:03d}": "gaps in the last 8 h" for i in range(4, SEQUENCE_STEPS)},
    "yesterday": {"same_time_yesterday": "no value one day before the target time"},
    "last_week": {"same_time_last_week": "no value one week before the target time"},
}


@dataclass
class FeatureSet:
    X: pd.DataFrame            # one row per (zone, issue time)
    meta: pd.DataFrame         # zone, issue, target_time
    presence: pd.Series        # target presence (0/1, NaN when not measured)
    count: pd.Series           # target count (NaN when not measured or no count capability)
    persistence: pd.DataFrame  # naive baselines: value now, value at the target's time yesterday


def occupied(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Per step: presence (1/0, NaN when unknown) and whether it was measured (quality 0).
    The count decides where it exists; the presence series fills the other steps."""
    nan = pd.Series(np.nan, index=frame.index)
    no = pd.Series(False, index=frame.index)
    count = frame["occupancy_count"] if "occupancy_count" in frame else nan
    flag = frame["occupancy_presence"] if "occupancy_presence" in frame else nan
    use_count = count.notna()
    presence = (count > 0).astype(float).where(use_count, (flag > 0).astype(float).where(flag.notna()))
    measured = frame.get("occupancy_count_measured", no).where(use_count, frame.get("occupancy_presence_measured", no))
    return presence, measured.fillna(False).astype(bool)


def _calendar(index: pd.DatetimeIndex, timezone: str) -> pd.DataFrame:
    local = index.tz_convert(timezone)
    hour = local.hour + local.minute / 60
    return pd.DataFrame({"hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
                         "dow_sin": np.sin(2 * np.pi * local.day_of_week / 7),
                         "dow_cos": np.cos(2 * np.pi * local.day_of_week / 7),
                         "is_weekend": (local.day_of_week >= 5).astype(float)}, index=index)


def _holidays_and_season(index: pd.DatetimeIndex, timezone: str, inputs: dict[str, Any],
                         holidays: set[date]) -> pd.DataFrame:
    """For the target times. In a year without any known holiday the calendar is missing, not empty."""
    local = index.tz_convert(timezone)
    out = pd.DataFrame(index=index)
    if inputs.get("holiday"):
        days = pd.DatetimeIndex(sorted(holidays)) if holidays else pd.DatetimeIndex([])
        flag = local.tz_localize(None).normalize().isin(days).astype(float)
        out["is_holiday"] = np.where(local.year.isin(days.year), flag, np.nan)
    if inputs.get("season"):
        out["doy_sin"] = np.sin(2 * np.pi * local.day_of_year / 365.25)
        out["doy_cos"] = np.cos(2 * np.pi * local.day_of_year / 365.25)
    return out


def calendar_inputs(feature_set: str, frames: dict[str, pd.DataFrame], holidays: set[date],
                    timezone: str) -> tuple[dict[str, bool], dict[str, str]]:
    """Training only: which calendar additions the model uses, and why the others are left out.
    frames: the training period only. The model keeps the answer."""
    if feature_set not in HOLIDAY_SETS:
        return {}, {}
    left_out: dict[str, str] = {}
    known = [occupied(f)[0].dropna().index for f in frames.values()]
    known = [i for i in known if len(i)]
    if not known:
        raise ApiError("CAPABILITY_MISSING", "no occupancy data in the training period", missing=["occupancy_presence"])
    first, last = min(i.min() for i in known), max(i.max() for i in known) + pd.Timedelta(minutes=STEP_MIN)
    region = holiday_region(timezone)
    if region is None:
        left_out["holiday"] = f"no holiday region is known for timezone {timezone}"
    elif not {d.year for d in holidays} & set(range(first.tz_convert(timezone).year, last.tz_convert(timezone).year + 1)):
        left_out["holiday"] = f"no {region} holidays loaded for the training period"
    if last - first < pd.Timedelta(days=365):
        left_out["season"] = f"the training data span {(last - first).days} days; a season input needs a full year"
    if len(left_out) == 2:
        raise ApiError("CAPABILITY_MISSING", f"{feature_set} adds nothing here: {'; '.join(left_out.values())}",
                       missing=["public_holidays"])
    return {k: k not in left_out for k in ("holiday", "season")}, left_out


def _history(s: pd.Series, name: str, k: int) -> dict[str, pd.Series]:
    out = {f"{name}_lag_{i}": s.shift(i) for i in range(4)}
    out[f"{name}_roll_1h"] = s.rolling(4, min_periods=1).mean()
    out[f"{name}_roll_24h"] = s.rolling(DAY, min_periods=DAY // 4).mean()
    if k <= DAY:
        out[f"{name}_same_time_yesterday"] = s.shift(DAY - k)
    out[f"{name}_same_time_last_week"] = s.shift(WEEK - k)
    return out


def available_sensors(frames: dict[str, pd.DataFrame], candidates: list[str] | None, feature_set: str) -> list[str]:
    """Training only: the sensors with data in the training frames. The model keeps this list,
    and prediction and evaluation use it as it is (a sensor without data is a missing input)."""
    if feature_set != "WITH_SENSORS":
        return []
    sensors = [s for s in (candidates if candidates is not None else SENSOR_TYPES)
               if any(s in f and f[s].notna().any() for f in frames.values())]
    if not sensors:
        raise ApiError("CAPABILITY_MISSING", "no occupancy-related indoor sensors for the WITH_SENSORS feature set",
                       missing=list(SENSOR_TYPES))
    return sensors


def available_temperatures(feature_set: str, frames: dict[str, pd.DataFrame]) -> tuple[list[str], dict[str, str]]:
    """Training only: the temperatures with data in the training frames, and why others are left out."""
    if feature_set not in TEMPERATURE_SETS:
        return [], {}
    found = [t for t in TEMPERATURE_TYPES if any(t in f and f[t].notna().any() for f in frames.values())]
    if not found:
        raise ApiError("CAPABILITY_MISSING", f"no temperature data for the {feature_set} feature set",
                       missing=list(TEMPERATURE_TYPES))
    return found, {t: "no data in the training period" for t in TEMPERATURE_TYPES if t not in found}


def missing_inputs(missing: set[str], frame: pd.DataFrame, sensors: list[str], lookback_days: int) -> dict[str, str]:
    """Why a zone's model inputs have no value: assumption field -> reason, one entry per cause.
    `missing` holds the names of the columns of `build` that are NaN for the zone; `frame` is the
    zone's frame up to and including the issue time. Presence is derived from the count where one
    exists, so a count gap is only named separately when presence is known without it."""
    no_data = f"no data in the {lookback_days}-day lookback"
    left, out = set(missing), {}

    def empty(point_type: str) -> bool:
        return point_type not in frame or frame[point_type].isna().all()

    for s in (*sensors, *TEMPERATURE_TYPES):
        now, change, mean = (f"{s}_{e}" in left for e in ("now", "change_1h", "mean_24h"))
        if now or change or mean:
            out[s] = (no_data if empty(s) else "no value at the issue time" if now
                      else "no value 1 h before the issue time" if change else "under 6 h of values in the last 24 h")
        left -= {f"{s}_now", f"{s}_change_1h", f"{s}_mean_24h"}
    if "is_holiday" in left:
        out["public_holiday"] = "no holiday calendar for the target's year"
        left -= {"is_holiday"}
    if any(c.startswith("count_") for c in left) and empty("occupancy_count"):
        out["occupancy_count"] = no_data
        left = {c for c in left if not c.startswith("count_")}
    for series, name in (("presence", "occupancy"), ("count", "occupancy_count")):
        for cause, endings in HISTORY_GAPS.items():
            found = [e for e in endings if f"{series}_{e}" in left
                     and not (series == "count" and f"presence_{e}" in missing)]
            if found:
                out[f"{name}_{cause}"] = " and ".join(dict.fromkeys(endings[e] for e in found))
            left -= {f"{series}_{e}" for e in endings}
    out.update({c: "no value" for c in sorted(left)})   # any other input: named as it is, never hidden
    return out


def build(frames: dict[str, pd.DataFrame], zones: list[str], horizon_min: int, feature_set: str, timezone: str,
          has_count: bool, sensors: list[str] | None = None, inputs: dict[str, Any] | None = None,
          holidays: set[date] | None = None) -> FeatureSet:
    """frames: zone -> 15-min frame from data.load_zones; zones: the model's zone order;
    sensors: the model's sensor list (available_sensors at training time); inputs: its calendar
    additions and temperatures (calendar_inputs, available_temperatures at training time); holidays: of the building's region."""
    k = horizon_min // STEP_MIN
    sensors = list(sensors or []) if feature_set == "WITH_SENSORS" else []
    parts, metas, presences, counts, naive = [], [], [], [], []
    for zone, frame in frames.items():
        presence, presence_measured = occupied(frame)
        cols = _history(presence, "presence", k)
        count = frame.get("occupancy_count", pd.Series(np.nan, index=frame.index)) if has_count else None
        if count is not None:
            cols.update(_history(count, "count", k))
        if (inputs or {}).get("sequence"):   # the deep models' window: _seq_000 is the value at the issue time
            for name, series in (("presence", presence), ("count", count)):
                if series is not None:
                    cols.update({f"{name}_seq_{i:03d}": series.shift(i) for i in range(SEQUENCE_STEPS)})
        X = pd.DataFrame(cols, index=frame.index)
        target_index = frame.index + pd.Timedelta(minutes=horizon_min)
        X = X.join(_calendar(target_index, timezone).set_axis(frame.index))
        if feature_set in HOLIDAY_SETS:
            X = X.join(_holidays_and_season(target_index, timezone, inputs or {}, holidays or set()).set_axis(frame.index))
        for z in zones:
            X[f"zone_{z}"] = float(z == zone)
        if feature_set == "WITH_SENSORS":
            for s in sensors:
                v = frame[s] if s in frame else pd.Series(np.nan, index=frame.index)
                X[f"{s}_now"] = v
                X[f"{s}_change_1h"] = v - v.shift(4)
        if feature_set in TEMPERATURE_SETS:
            for t in (inputs or {}).get("temperatures", ()):
                v = frame[t] if t in frame else pd.Series(np.nan, index=frame.index)
                X[f"{t}_now"] = v
                X[f"{t}_change_1h"] = v - v.shift(4)
                X[f"{t}_mean_24h"] = v.rolling(DAY, min_periods=DAY // 4).mean()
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


def for_model(bundle: dict[str, Any], frames: dict[str, pd.DataFrame], horizon_min: int,
              holidays: set[date]) -> FeatureSet:
    """The inputs of a trained model. Models trained before a kind of input existed lack its key."""
    return build(frames, bundle["zones"], horizon_min, bundle["spec"]["feature_set"], bundle["timezone"],
                 bundle["has_count"], bundle["sensors"], bundle.get("inputs"), holidays)

"""Reads a building's canonical series into analysis scopes on a 15-min UTC grid.

A scope is what one detector watches:
- the building (NEST units): its electric load and HVAC energy, with building-wide context;
- a zone with its own power meters (ROBOD rooms): the room's load (lighting + plug + fan +
  cooling), with the room's own occupancy and HVAC state.

Values with quality >= 3 (outlier, out of range) are missing. Synthetic values (quality 2) are
used only for the occupancy schedule, and only as context labelled SYNTHETIC_SCHEDULE: never
as measured occupancy. Power of several meters of one type is summed only where every meter
reports, so a missing meter never looks like a drop in load.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
import psycopg

from anomaly import STEP_MIN
from bm_common.problems import ApiError

POWER_TYPES = ("electric_power_gross", "electric_power_total", "hvac_power", "heating_power", "cooling_power", "lighting_power", "plug_power",
               "fan_power")
# Gross consumption first where a unit has it: net power (electric_power_total on NEST units with PV)
# mixes in PV generation, and waste is about consumption.
BUILDING_PRIMARY = ("electric_power_gross", "electric_power_total", "hvac_power", "heating_power", "cooling_power")
ZONE_LOAD_TYPES = ("lighting_power", "plug_power", "fan_power", "cooling_power")
WEATHER_TYPES = ("outdoor_temperature", "solar_irradiance", "dew_point_temperature", "outdoor_humidity")
# valve_position is a zone valve whose medium the mappings do not state (on DFAB the same valves heat and cool:
# hvac_power is signed), so it is never read as a heating valve; only heating_valve_position and
# cooling_valve_position say which medium they carry.
ZONE_STATE_TYPES = ("zone_air_temperature", "zone_setpoint", "valve_position", "heating_valve_position",
                    "cooling_valve_position", "window_state",
                    "supply_air_temperature", "fan_speed", "damper_position")
OCCUPANCY_TYPES = ("occupancy_count", "occupancy_presence", "occupancy_synthetic")
ALL_TYPES = (*POWER_TYPES, *WEATHER_TYPES, *ZONE_STATE_TYPES, *OCCUPANCY_TYPES)
LOOKBACK = timedelta(days=2)          # rolling features (1 h) and LSTM sequences (4 h), with margin
VALVE_SATURATED, SETPOINT_BAND = 0.95, 1.5
RECOVERY_STEPS = 8   # 2 h after a setpoint change


def not_recovering(err: pd.Series, setpoints: list[pd.Series]) -> pd.Series:
    """True where a setpoint error is not explained by a recent setpoint change (setback end, schedule
    step): no setpoint changed in the last 2 h. With setpoint_unmet's 2-h minimum, a zone is flagged only
    if it is still off setpoint 4 h after a change. (A per-step "no progress in the last hour" test was
    tried and rejected: sensor noise split long runs into more events; research doc section 7.)"""
    if not setpoints:
        return pd.Series(True, index=err.index)
    changed = pd.concat([sp.diff().abs().rolling(RECOVERY_STEPS, min_periods=1).max() for sp in setpoints],
                        axis=1).max(axis=1) > 0.05
    return ~changed


@dataclass
class Scope:
    scope_id: str                  # "building" or the zone id
    zone_id: str | None
    primary: str                   # what "load" is: a point type, or zone_load (sum of the zone's meters)
    targets: list[str]             # power columns, the primary ("load") first
    occupancy_source: str | None   # MEASURED_COUNT, MEASURED_PRESENCE, SYNTHETIC_SCHEDULE or None
    frame: pd.DataFrame = field(repr=False)


@dataclass
class BuildingInfo:
    building_id: str
    timezone: str
    dataset_id: str
    split: dict[str, dict[str, str]] | None
    points: pd.DataFrame = field(repr=False)


def building_info(conn: psycopg.Connection, building_id: str, need_split: bool = True) -> BuildingInfo:
    b = conn.execute("SELECT timezone FROM core.building WHERE id = %s", (building_id,)).fetchone()
    if b is None:
        raise ApiError("NOT_FOUND", f"Building '{building_id}' not found")
    rows = conn.execute("""SELECT p.id, p.zone_id, p.point_type, p.dataset_id, m.mapping -> 'split' AS split
                             FROM core.point p LEFT JOIN core.dataset_mapping m ON m.dataset_id = p.dataset_id
                            WHERE p.building_id = %s AND p.point_type = ANY(%s) ORDER BY p.id""",
                        (building_id, list(ALL_TYPES))).fetchall()
    points = pd.DataFrame(rows, columns=["id", "zone_id", "point_type", "dataset_id", "split"])
    power = points[points["point_type"].isin(POWER_TYPES)]
    if power.empty:
        raise ApiError("CAPABILITY_MISSING", f"Building '{building_id}' has no energy meters", missing=["electric_power"])
    split = next((s for s in power["split"] if s), None)
    if need_split and not split:
        raise ApiError("VALIDATION_FAILED", f"Dataset '{power['dataset_id'].iloc[0]}' declares no train/validation/test split")
    return BuildingInfo(building_id, b["timezone"], power["dataset_id"].iloc[0], split, points.drop(columns="split"))


BUILDING = "__building__"


def _wide(raw: pd.DataFrame, points: pd.DataFrame, grid: pd.DatetimeIndex) -> dict[str | None, pd.DataFrame]:
    """(zone or None) -> frame with one column per point type. Power of several meters is summed
    where all report; other types are averaged."""
    meters = points.assign(zone=points["zone_id"].fillna(BUILDING)).groupby(["zone", "point_type"])["id"].nunique()
    raw = raw.assign(zone=raw["zone_id"].fillna(BUILDING))
    out: dict[str | None, pd.DataFrame] = {}
    for (zone, ptype), g in raw.groupby(["zone", "point_type"]):
        by_ts = g.groupby("ts")["value"]
        if ptype in POWER_TYPES:
            s = by_ts.sum(min_count=1).where(by_ts.count() >= int(meters.get((zone, ptype), 1)))
        else:
            s = by_ts.mean()
        key = None if zone == BUILDING else zone
        out.setdefault(key, pd.DataFrame(index=grid))[ptype] = s.reindex(grid)
    return out


def layout(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The scopes, primaries and meters a fitted model was trained on."""
    return {sid: {"primary": p["primary"], "targets": list(p["targets"])} for sid, p in bundle["scopes"].items()}


def load_scopes(conn: psycopg.Connection, info: BuildingInfo, start: pd.Timestamp, end: pd.Timestamp,
                fixed: dict[str, dict[str, Any]] | None = None) -> list[Scope]:
    """Scopes discovered from the data (training), or, with `fixed` (a model's layout), exactly the
    model's scopes and meters: a meter without data in the window is missing (NaN), never
    replaced by another meter."""
    grid = pd.date_range(start.ceil(f"{STEP_MIN}min"), end, freq=f"{STEP_MIN}min", inclusive="left", tz="UTC")
    rows = conn.execute("""
        SELECT p.id AS point_id, p.zone_id, p.point_type, o.ts,
               CASE WHEN o.quality >= 3 OR (o.quality = 2 AND p.point_type <> 'occupancy_synthetic') THEN NULL
                    ELSE o.value END AS value
          FROM ts.observation o JOIN core.point p ON p.id = o.point_id
         WHERE p.building_id = %s AND p.point_type = ANY(%s) AND o.ts >= %s AND o.ts < %s""",
                        (info.building_id, list(ALL_TYPES), start.to_pydatetime(), end.to_pydatetime())).fetchall()
    raw = pd.DataFrame(rows, columns=["point_id", "zone_id", "point_type", "ts", "value"])
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
    raw["value"] = raw["value"].astype("float64")
    wide = _wide(raw, info.points, grid)
    bldg = wide.get(None, pd.DataFrame(index=grid))
    zones = {z: f for z, f in wide.items() if z is not None}
    weather = pd.DataFrame({t: bldg[t] for t in WEATHER_TYPES if t in bldg}, index=grid)
    if "outdoor_temperature" in weather:
        weather["outdoor_temperature"] = weather["outdoor_temperature"].ffill(limit=4)
    scopes: list[Scope] = []

    def col(frame: pd.DataFrame, name: str) -> pd.Series:
        return frame[name] if name in frame else pd.Series(np.nan, index=grid)

    # Building scope: building meters, weather, building-wide occupancy and zone states.
    if fixed is None:
        targets = [t for t in BUILDING_PRIMARY if t in bldg and bldg[t].notna().any()]
    elif "building" in fixed:
        targets = [fixed["building"]["primary"], *fixed["building"]["targets"][1:]]
    else:
        targets = []
    if targets:
        f = pd.DataFrame({"load": col(bldg, targets[0])}, index=grid)
        for t in targets[1:]:
            f[t] = col(bldg, t)
        f = f.join(weather)
        source = _building_occupancy(f, bldg, zones)
        f = f.join(_zone_summary(zones, grid))
        scopes.append(Scope("building", None, targets[0], ["load", *targets[1:]], source, f))

    # Zone scopes: zones with their own meters (all of the zone's load types must report).
    zone_ids = sorted(zones) if fixed is None else sorted(s for s in fixed if s != "building")
    for zone in zone_ids:
        z = zones.get(zone, pd.DataFrame(index=grid))
        if fixed is None:
            parts = [t for t in ZONE_LOAD_TYPES if t in z and z[t].notna().any()]
        else:
            parts = list(fixed[zone]["targets"][1:])
        if not parts:
            continue
        P = pd.DataFrame({t: col(z, t) for t in parts}, index=grid)
        f = pd.DataFrame({"load": P.sum(axis=1, min_count=len(parts)).where(P.notna().all(axis=1))}, index=grid)
        for t in parts:
            f[t] = P[t]
        f = f.join(weather)
        source = None
        if "occupancy_count" in z and z["occupancy_count"].notna().any():
            f["occupancy_count"], f["occupied"], source = z["occupancy_count"], (z["occupancy_count"] > 0).astype(
                float).where(z["occupancy_count"].notna()), "MEASURED_COUNT"
        elif "occupancy_presence" in z and z["occupancy_presence"].notna().any():
            f["occupied"], source = (z["occupancy_presence"] > 0).astype(float).where(z["occupancy_presence"].notna()), \
                "MEASURED_PRESENCE"
        f = f.join(_zone_summary({zone: z}, grid))
        scopes.append(Scope(zone, zone, "zone_load", ["load", *parts], source, f))
    if not scopes or (fixed is not None and not any(s.frame["load"].notna().any() for s in scopes)):
        raise ApiError("CAPABILITY_MISSING", f"Building '{info.building_id}' has no energy data in the window",
                       missing=["electric_power"])
    return scopes


def _building_occupancy(f: pd.DataFrame, bldg: pd.DataFrame, zones: dict[str, pd.DataFrame]) -> str | None:
    """Measured zone occupancy when zones have it (occupied if any zone is; empty only if every
    reporting zone is empty), else the building's synthetic schedule as context only."""
    counts = [z["occupancy_count"] for z in zones.values() if "occupancy_count" in z and z["occupancy_count"].notna().any()]
    flags = [z["occupancy_presence"] for z in zones.values()
             if "occupancy_presence" in z and z["occupancy_presence"].notna().any()]
    if counts:
        c = pd.concat(counts, axis=1)
        f["occupancy_count"] = c.sum(axis=1, min_count=1)
        f["occupied"] = (f["occupancy_count"] > 0).astype(float).where(f["occupancy_count"].notna())
        return "MEASURED_COUNT"
    if flags:
        p = (pd.concat(flags, axis=1) > 0).astype(float).where(pd.concat(flags, axis=1).notna())
        f["occupied"] = p.max(axis=1, skipna=True).where(p.notna().any(axis=1))
        return "MEASURED_PRESENCE"
    if "occupancy_synthetic" in bldg and bldg["occupancy_synthetic"].notna().any():
        f["occupancy_schedule"] = bldg["occupancy_synthetic"]
        return "SYNTHETIC_SCHEDULE"
    return None


def _zone_summary(zones: dict[str, pd.DataFrame], grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Mean zone temperature, setpoint error, valve opening and window state over the zones, and
    the number of zones whose setpoint is not met with the valve saturated (HVAC rule input)."""
    out = pd.DataFrame(index=grid)

    def mean_of(col: str) -> pd.Series | None:
        cols = [z[col] for z in zones.values() if col in z and z[col].notna().any()]
        return pd.concat(cols, axis=1).mean(axis=1) if cols else None

    for col, name in (("zone_air_temperature", "zone_temperature"), ("valve_position", "valve_mean"),
                      ("heating_valve_position", "heating_valve"), ("cooling_valve_position", "cooling_valve"),
                      ("window_state", "window_open"),
                      ("supply_air_temperature", "supply_air_temperature"), ("fan_speed", "fan_speed"),
                      ("damper_position", "damper_position")):
        s = mean_of(col)
        if s is not None:
            out[name] = s
    errors, unmet = [], []
    for z in zones.values():
        if "zone_air_temperature" in z and "zone_setpoint" in z:
            err = (z["zone_air_temperature"] - z["zone_setpoint"]).abs()
            errors.append(err)
            steady = not_recovering(err, [z["zone_setpoint"]])
            valves = [c for c in ("valve_position", "heating_valve_position", "cooling_valve_position") if c in z]
            valve = z[valves].max(axis=1) if valves else None
            if valve is not None:
                unmet.append(((valve >= VALVE_SATURATED) & (err > SETPOINT_BAND) & steady).astype(float).where(
                    valve.notna() & err.notna()))
    if errors:
        out["setpoint_error"] = pd.concat(errors, axis=1).mean(axis=1)
    if unmet:
        out["setpoint_unmet_zones"] = pd.concat(unmet, axis=1).sum(axis=1, min_count=1)
    return out


def window(split: dict[str, Any], name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(split[name]["start"]), pd.Timestamp(split[name]["end"])

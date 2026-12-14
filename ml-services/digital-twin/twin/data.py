"""Reads a building's canonical zone and weather series onto a 15-min UTC grid for the thermal twin.

Per zone: air temperature, setpoint (read for the controller milestone and for documentation; the
RC models do not use it) and the zone's valve opening. Per building: outdoor temperature, solar
irradiance and, where metered, HVAC power.

Values are dropped (made missing, never replaced) when:
- quality >= 3 (outlier, out of range) or quality 2 (synthetic: never a model input or target);
- they are physically implausible for the point type (PLAUSIBLE, fixed a priori from physics, not
  tuned on any split). Example: UMAR has zone temperatures up to 50 degC and setpoints up to 48 degC.
Every drop is counted per point type and split (`filter_report`) so the filtering is reported, not hidden.

Gap-filled values (quality 1) stay usable as inputs (valve, weather), but the zone temperature also
comes as `Tmeas`, measured values only: the twin's targets, run starts and mass warm-up. The NEST flag marks a whole row as filled
when any of its columns was filled, so some quality-1 temperatures are real readings; they are
excluded as targets anyway, because which ones cannot be told apart.

Several valves of one zone are averaged only where every valve reports, so a missing valve never
looks like a closing valve. valve_position on NEST is mode-agnostic (the same valves heat and cool;
DFAB's hvac_power is signed); cooling_valve_position (ROBOD) carries chilled water only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
import psycopg
from psycopg.rows import tuple_row

from bm_common.problems import ApiError
from twin import STEP_MIN

ZONE_TYPES = ("zone_air_temperature", "zone_setpoint", "valve_position", "heating_valve_position",
              "cooling_valve_position")
VALVE_TYPES = ("valve_position", "heating_valve_position", "cooling_valve_position")
WEATHER_TYPES = ("outdoor_temperature", "solar_irradiance")
BUILDING_TYPES = (*WEATHER_TYPES, "hvac_power")
ALL_TYPES = (*ZONE_TYPES, *BUILDING_TYPES)
# Physically plausible ranges (canonical units). Outside them a reading is a sensor or data fault.
PLAUSIBLE: dict[str, tuple[float, float]] = {
    "zone_air_temperature": (5.0, 40.0),     # an occupied indoor zone; 40+ degC is a sensor fault or sun on the sensor
    "zone_setpoint": (10.0, 35.0),           # comfort setpoints; values like 42-48 degC are codes, not setpoints
    "valve_position": (0.0, 1.0),
    "heating_valve_position": (0.0, 1.0),
    "cooling_valve_position": (0.0, 1.0),
    "outdoor_temperature": (-40.0, 50.0),
    "solar_irradiance": (0.0, 1500.0),       # W/m2, above the solar constant on a horizontal surface is impossible
    "hvac_power": (-1000.0, 1000.0),         # kW, sign carries the mode
}
LOOKBACK = timedelta(days=5)       # 24-h outdoor running mean + 72-h mass warm-up before a split, with margin
WEATHER_FILL = 4                   # hourly weather on a 15-min grid: carry a value forward at most 1 h
RUNNING_MEAN_STEPS = 96            # 24 h


@dataclass
class BuildingInfo:
    building_id: str
    timezone: str
    dataset_id: str
    split: dict[str, dict[str, str]] | None
    points: pd.DataFrame = field(repr=False)

    def zones(self) -> list[str]:
        """Zones with an air-temperature point (the thermal state the twin models)."""
        p = self.points
        return sorted(p.loc[(p["point_type"] == "zone_air_temperature") & p["zone_id"].notna(), "zone_id"].unique())

    def valve_kind(self, zone: str) -> str | None:
        """'mixed' (heats and cools), 'cooling', 'heating' or None (no valve)."""
        types = set(self.points.loc[self.points["zone_id"] == zone, "point_type"])
        if "valve_position" in types:
            return "mixed"
        if "cooling_valve_position" in types and "heating_valve_position" not in types:
            return "cooling"
        if "heating_valve_position" in types and "cooling_valve_position" not in types:
            return "heating"
        if "heating_valve_position" in types:   # both media: modelled as one mixed valve signal
            return "mixed"
        return None


def building_info(conn: psycopg.Connection, building_id: str, need_split: bool = True) -> BuildingInfo:
    b = conn.execute("SELECT timezone FROM core.building WHERE id = %s", (building_id,)).fetchone()
    if b is None:
        raise ApiError("NOT_FOUND", f"Building '{building_id}' not found")
    rows = conn.execute("""SELECT p.id, p.zone_id, p.point_type, p.dataset_id, m.mapping -> 'split' AS split
                             FROM core.point p LEFT JOIN core.dataset_mapping m ON m.dataset_id = p.dataset_id
                            WHERE p.building_id = %s AND p.point_type = ANY(%s) ORDER BY p.id""",
                        (building_id, list(ALL_TYPES))).fetchall()
    points = pd.DataFrame(rows, columns=["id", "zone_id", "point_type", "dataset_id", "split"])
    temps = points[(points["point_type"] == "zone_air_temperature") & points["zone_id"].notna()]
    if temps.empty:
        raise ApiError("CAPABILITY_MISSING", f"Building '{building_id}' has no zone air temperature",
                       missing=["zone_air_temperature"])
    if not (points["point_type"] == "outdoor_temperature").any():
        raise ApiError("CAPABILITY_MISSING", f"Building '{building_id}' has no outdoor temperature",
                       missing=["outdoor_temperature"])
    split = next((s for s in temps["split"] if s), None)
    if need_split and not split:
        raise ApiError("VALIDATION_FAILED", f"Dataset '{temps['dataset_id'].iloc[0]}' declares no train/validation/test split")
    return BuildingInfo(building_id, b["timezone"], temps["dataset_id"].iloc[0], split, points.drop(columns="split"))


def window(split: dict[str, Any], name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(split[name]["start"]), pd.Timestamp(split[name]["end"])


@dataclass
class Loaded:
    grid: pd.DatetimeIndex
    weather: pd.DataFrame                  # To, I, Trm (and hvac_power where metered)
    zones: dict[str, pd.DataFrame]         # zone -> T, sp, u
    filtered: pd.DataFrame                 # point_type, reason, rows dropped


def _status(raw: pd.DataFrame) -> pd.Series:
    lo = raw["point_type"].map(lambda t: PLAUSIBLE[t][0])
    hi = raw["point_type"].map(lambda t: PLAUSIBLE[t][1])
    status = pd.Series("ok", index=raw.index)
    status[raw["value"].isna()] = "null"
    status[(raw["value"] < lo) | (raw["value"] > hi)] = "implausible"
    status[(raw["quality"] >= 3) | (raw["quality"] == 2)] = "quality"
    return status


def load(conn: psycopg.Connection, info: BuildingInfo, start: pd.Timestamp, end: pd.Timestamp) -> Loaded:
    grid = pd.date_range(start.ceil(f"{STEP_MIN}min"), end, freq=f"{STEP_MIN}min", inclusive="left", tz="UTC")
    with conn.cursor(row_factory=tuple_row) as cur:
        cur.execute("""SELECT p.id, p.zone_id, p.point_type, o.ts, o.value, o.quality
                         FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                        WHERE p.building_id = %s AND p.point_type = ANY(%s) AND o.ts >= %s AND o.ts < %s""",
                    (info.building_id, list(ALL_TYPES), grid[0].to_pydatetime() if len(grid) else start.to_pydatetime(),
                     end.to_pydatetime()))
        rows = cur.fetchall()
    raw = pd.DataFrame(rows, columns=["point_id", "zone_id", "point_type", "ts", "value", "quality"])
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
    raw["value"] = raw["value"].astype("float64")
    raw["status"] = _status(raw) if len(raw) else pd.Series(dtype=str)
    filtered = (raw[raw["status"].isin(["quality", "implausible"])].groupby(["point_type", "status"]).size()
                .rename("rows").reset_index().rename(columns={"status": "reason"}))
    ok = raw[raw["status"] == "ok"]

    def series(frame: pd.DataFrame, n_points: int) -> pd.Series:
        """Mean over a group's points at each step, only where all n_points report."""
        g = frame.groupby("ts")["value"]
        return g.mean().where(g.count() >= n_points).reindex(grid)

    pts = info.points
    weather = pd.DataFrame(index=grid)
    for t in BUILDING_TYPES:
        ids = pts.loc[(pts["point_type"] == t) & pts["zone_id"].isna(), "id"]
        if len(ids):
            s = series(ok[ok["point_id"].isin(ids)], len(ids))
            weather[t] = s.ffill(limit=WEATHER_FILL) if t in WEATHER_TYPES else s
    if "outdoor_temperature" not in weather:
        weather["outdoor_temperature"] = np.nan
    if "solar_irradiance" not in weather:
        weather["solar_irradiance"] = np.nan
    weather = weather.rename(columns={"outdoor_temperature": "To", "solar_irradiance": "I"})
    weather["Trm"] = weather["To"].rolling(RUNNING_MEAN_STEPS, min_periods=RUNNING_MEAN_STEPS // 2).mean()

    zones: dict[str, pd.DataFrame] = {}
    for zone in info.zones():
        z = pd.DataFrame(index=grid)
        zp = pts[pts["zone_id"] == zone]
        zok = ok[ok["zone_id"] == zone]
        for t, col in (("zone_air_temperature", "T"), ("zone_setpoint", "sp")):
            ids = zp.loc[zp["point_type"] == t, "id"]
            z[col] = series(zok[zok["point_id"].isin(ids)], len(ids)) if len(ids) else np.nan
        ids = zp.loc[zp["point_type"] == "zone_air_temperature", "id"]
        measured = zok[zok["point_id"].isin(ids) & (zok["quality"] == 0)]
        z["Tmeas"] = series(measured, len(ids))
        valve_ids = zp.loc[zp["point_type"].isin(VALVE_TYPES), "id"]
        z["u"] = series(zok[zok["point_id"].isin(valve_ids)], len(valve_ids)) if len(valve_ids) else np.nan
        zones[zone] = z
    return Loaded(grid, weather, zones, filtered)


def meter(conn: psycopg.Connection, info: BuildingInfo, grid: pd.DatetimeIndex) -> tuple[np.ndarray | None, str | None]:
    """Signed building HVAC meter on the grid (heating > 0, cooling < 0) for the R2 meter mode and
    direction checks: `hvac_power` where it exists, otherwise `heating_power` - `cooling_power`. Quality
    0-1 only, plausible hvac_power range; a step needs every point of a type. Never beyond the grid."""
    if not len(grid):
        return None, None
    with conn.cursor(row_factory=tuple_row) as cur:
        cur.execute("""SELECT p.id, p.point_type, o.ts, o.value FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                        WHERE p.building_id = %s AND p.zone_id IS NULL
                          AND p.point_type IN ('hvac_power', 'heating_power', 'cooling_power')
                          AND o.quality IN (0, 1) AND o.ts >= %s AND o.ts <= %s""",
                    (info.building_id, grid[0].to_pydatetime(), grid[-1].to_pydatetime()))
        raw = pd.DataFrame(cur.fetchall(), columns=["id", "point_type", "ts", "value"])
    if raw.empty:
        return None, None
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
    raw["value"] = raw["value"].astype(float)
    lo, hi = PLAUSIBLE["hvac_power"]
    raw = raw[(raw["value"] >= lo) & (raw["value"] <= hi)]

    def series(t: str) -> pd.Series | None:
        g = raw[raw["point_type"] == t]
        if g.empty:
            return None
        n = g["id"].nunique()
        s = g.groupby("ts")["value"]
        return s.mean().where(s.count() >= n).reindex(grid)
    if (h := series("hvac_power")) is not None:
        return h.to_numpy(float), "hvac_power"
    heat, cool = series("heating_power"), series("cooling_power")
    if heat is None or cool is None:
        return None, None
    return (heat - cool).to_numpy(float), "heating_power - cooling_power"


def filter_report(conn: psycopg.Connection, info: BuildingInfo) -> list[dict[str, Any]]:
    """Rows dropped per point type, reason and split, over the building's whole dataset (documentation)."""
    out: list[dict[str, Any]] = []
    for name in ("train", "validation", "test"):
        start, end = window(info.split, name)
        with conn.cursor(row_factory=tuple_row) as cur:
            cur.execute("""SELECT p.point_type, o.value, o.quality FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                            WHERE p.building_id = %s AND p.point_type = ANY(%s) AND o.ts >= %s AND o.ts < %s""",
                        (info.building_id, list(ALL_TYPES), start.to_pydatetime(), end.to_pydatetime()))
            raw = pd.DataFrame(cur.fetchall(), columns=["point_type", "value", "quality"])
        if raw.empty:
            continue
        raw["value"] = raw["value"].astype("float64")
        raw["status"] = _status(raw)
        for (ptype, status), n in raw.groupby(["point_type", "status"]).size().items():
            out.append({"split": name, "point_type": ptype, "status": status, "rows": int(n),
                        "share": round(float(n) / float((raw["point_type"] == ptype).sum()), 5)})
    return out

"""Reads one building's canonical series onto a regular 15-min UTC grid.

Building-level points are pivoted by point type (several points of one type are
averaged). Zone-level occupancy is aggregated to the building: presence = any zone
occupied (max), count = sum. Values with quality >= 3 (outlier, out of range) are
treated as missing. Hourly weather is carried forward for up to 45 minutes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
import psycopg

from bm_common.problems import ApiError
from bm_common.regions import holiday_region
from forecasting import STEP_MIN

log = logging.getLogger("bm.forecasting")

HOURLY_TYPES = ("outdoor_humidity", "dew_point_temperature", "cloud_cover", "wind_speed")
ZONE_VALVES = ("valve_position", "heating_valve_position", "cooling_valve_position")
VALVE_OPEN = 0.05
ZONE_OCCUPANCY = {"occupancy_presence": "max", "occupancy_count": "sum"}


@dataclass
class BuildingInfo:
    building_id: str
    timezone: str
    target_dataset: str
    split: dict[str, dict[str, str]]
    holidays: set[date]


def building_info(conn: psycopg.Connection, building_id: str, target: str) -> BuildingInfo:
    b = conn.execute("SELECT timezone FROM core.building WHERE id = %s", (building_id,)).fetchone()
    if b is None:
        raise ApiError("NOT_FOUND", f"Building '{building_id}' not found")
    p = conn.execute("""SELECT p.dataset_id, m.mapping -> 'split' AS split
                          FROM core.point p LEFT JOIN core.dataset_mapping m ON m.dataset_id = p.dataset_id
                         WHERE p.building_id = %s AND p.point_type = %s AND p.zone_id IS NULL
                         ORDER BY p.id LIMIT 1""", (building_id, target)).fetchone()
    if p is None:
        raise ApiError("CAPABILITY_MISSING", f"Building '{building_id}' has no building-level '{target}' point",
                       missing=[target] if target in ("electric_power_total", "electric_power_gross", "hvac_power",
                                                      "heating_power", "cooling_power") else [])
    if not p["split"]:
        raise ApiError("VALIDATION_FAILED", f"Dataset '{p['dataset_id']}' declares no train/validation/test split")
    return BuildingInfo(building_id, b["timezone"], p["dataset_id"], p["split"],
                        _holidays(conn, building_id, b["timezone"]))


def _holidays(conn: psycopg.Connection, building_id: str, timezone: str) -> set[date]:
    """The public holidays of the building's own region; none (with a warning) when it has no known region."""
    region = holiday_region(timezone)
    if region is None:
        log.warning("building %s: no holiday region for timezone %s; no holidays are used", building_id, timezone)
        return set()
    return {r["day"] for r in conn.execute("SELECT day FROM ctx.holiday WHERE region = %s", (region,)).fetchall()}


def _valves(conn: psycopg.Connection, building_id: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Mean opening of the building's zone valves and the share of them that is open, per step."""
    rows = conn.execute("""SELECT o.ts, avg(o.value)::float8 AS zone_valve_mean,
                                  avg((o.value > %s)::int)::float8 AS zone_valve_open_share
                             FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                            WHERE p.building_id = %s AND p.zone_id IS NOT NULL AND p.point_type = ANY(%s)
                              AND o.ts >= %s AND o.ts < %s AND o.quality < 3 AND o.value IS NOT NULL
                            GROUP BY o.ts""", (VALVE_OPEN, building_id, list(ZONE_VALVES), start, end)).fetchall()
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).set_index("ts")
    out.index = pd.to_datetime(out.index, utc=True)
    return out


def load_frame(conn: psycopg.Connection, building_id: str, start: datetime, end: datetime,
               hvac: bool = False) -> pd.DataFrame:
    """hvac: also the zone valves, which only the HVAC context sets read."""
    rows = conn.execute("""
        SELECT p.point_type, p.zone_id IS NULL AS building_level, o.ts,
               CASE WHEN o.quality >= 3 THEN NULL ELSE o.value END AS value
          FROM ts.observation o JOIN core.point p ON p.id = o.point_id
         WHERE p.building_id = %s AND o.ts >= %s AND o.ts < %s
           AND (p.zone_id IS NULL OR p.point_type = ANY(%s))""",
                        (building_id, start, end, list(ZONE_OCCUPANCY))).fetchall()
    grid = pd.date_range(pd.Timestamp(start).ceil(f"{STEP_MIN}min"), pd.Timestamp(end), freq=f"{STEP_MIN}min",
                         inclusive="left", tz="UTC")
    if not rows:
        return pd.DataFrame(index=grid)
    raw = pd.DataFrame(rows)
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
    raw["value"] = raw["value"].astype("float64")
    parts = []
    building = raw[raw["building_level"]]
    if not building.empty:
        parts.append(building.pivot_table(index="ts", columns="point_type", values="value", aggfunc="mean"))
    for ptype, how in ZONE_OCCUPANCY.items():
        zone = raw[(~raw["building_level"]) & (raw["point_type"] == ptype)]
        if not zone.empty:
            parts.append(zone.groupby("ts")["value"].agg(how).rename(ptype).to_frame())
    if hvac and not (valves := _valves(conn, building_id, start, end)).empty:
        parts.append(valves)
    frame = pd.concat(parts, axis=1).reindex(grid)
    for col in HOURLY_TYPES:
        if col in frame:
            frame[col] = frame[col].ffill(limit=3)
    return frame


def window(split: dict[str, Any], name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(split[name]["start"]), pd.Timestamp(split[name]["end"])


LOOKBACK = timedelta(days=8)   # lags reach back one week plus a horizon
LOOKAHEAD = timedelta(days=1, minutes=STEP_MIN)


def target_quality(conn: psycopg.Connection, building_id: str, target: str, start: datetime, end: datetime) -> pd.Series:
    """Quality code of the building-level target per 15-min step (worst code where several points)."""
    rows = conn.execute("""SELECT o.ts, max(o.quality) AS quality
                             FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                            WHERE p.building_id = %s AND p.point_type = %s AND p.zone_id IS NULL
                              AND o.ts >= %s AND o.ts < %s GROUP BY o.ts""",
                        (building_id, target, start, end)).fetchall()
    if not rows:
        return pd.Series(dtype="float64")
    return pd.Series([r["quality"] for r in rows], index=pd.to_datetime([r["ts"] for r in rows], utc=True), dtype="float64")

"""Reads zone-level canonical series onto a regular 15-min UTC grid, one frame per zone.

Occupancy comes only from measured points (occupancy_count, occupancy_presence); the synthetic
schedule (occupancy_synthetic) is never read, so it can never become a target. Values with
quality >= 3 (outlier, out of range) are missing. Each occupancy column has a companion
'<type>_measured' flag (quality 0): only measured values are prediction targets; gap-filled
values (quality 1) may still serve as inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd
import psycopg

from bm_common.problems import ApiError
from bm_common.regions import holiday_region
from occupancy import SENSOR_TYPES, STEP_MIN

OCCUPANCY_TYPES = ("occupancy_count", "occupancy_presence")
ZONE_TYPES = (*OCCUPANCY_TYPES, *SENSOR_TYPES, "zone_air_temperature", "indoor_humidity")
BUILDING_TYPES = ("outdoor_temperature",)
LOOKBACK = timedelta(days=8)   # lags reach back one week plus a horizon


@dataclass
class BuildingInfo:
    building_id: str
    timezone: str
    dataset_id: str
    split: dict[str, dict[str, str]] | None
    zones: list[str]
    has_count: bool
    sensors: list[str] = field(default_factory=list)


def building_info(conn: psycopg.Connection, building_id: str, need_split: bool = True) -> BuildingInfo:
    b = conn.execute("SELECT timezone FROM core.building WHERE id = %s", (building_id,)).fetchone()
    if b is None:
        raise ApiError("NOT_FOUND", f"Building '{building_id}' not found")
    rows = conn.execute("""SELECT p.zone_id, p.point_type, p.dataset_id, m.mapping -> 'split' AS split
                             FROM core.point p LEFT JOIN core.dataset_mapping m ON m.dataset_id = p.dataset_id
                            WHERE p.building_id = %s AND p.zone_id IS NOT NULL AND p.point_type = ANY(%s)
                            ORDER BY p.zone_id, p.id""", (building_id, list(ZONE_TYPES))).fetchall()
    occ = [r for r in rows if r["point_type"] in OCCUPANCY_TYPES]
    if not occ:
        raise ApiError("CAPABILITY_MISSING", f"Building '{building_id}' has no measured zone occupancy",
                       missing=["occupancy_measured", "occupancy_presence"])
    split = occ[0]["split"]
    if need_split and not split:
        raise ApiError("VALIDATION_FAILED", f"Dataset '{occ[0]['dataset_id']}' declares no train/validation/test split")
    zones = sorted({r["zone_id"] for r in occ})
    sensors = [s for s in SENSOR_TYPES if any(r["point_type"] == s for r in rows)]
    return BuildingInfo(building_id, b["timezone"], occ[0]["dataset_id"], split, zones,
                        any(r["point_type"] == "occupancy_count" for r in occ), sensors)


def load_holidays(conn: psycopg.Connection, timezone: str) -> set[date]:
    """The public holidays of the building's own region; empty when it has no known region."""
    return {r["day"] for r in conn.execute("SELECT day FROM ctx.holiday WHERE region = %s",
                                           (holiday_region(timezone),)).fetchall()}


def zone_info(conn: psycopg.Connection, zone_id: str) -> dict[str, Any]:
    row = conn.execute("""SELECT z.id, z.building_id, b.timezone FROM core.zone z JOIN core.building b ON b.id = z.building_id
                          WHERE z.id = %s""", (zone_id,)).fetchone()
    if row is None:
        raise ApiError("NOT_FOUND", f"Zone '{zone_id}' not found")
    return row


def load_zones(conn: psycopg.Connection, building_id: str, zone_ids: list[str], start: pd.Timestamp,
               end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    grid = pd.date_range(start.ceil(f"{STEP_MIN}min"), end, freq=f"{STEP_MIN}min", inclusive="left", tz="UTC")
    rows = conn.execute("""
        SELECT p.zone_id, p.point_type, o.ts, o.quality,
               CASE WHEN o.quality >= 3 THEN NULL ELSE o.value END AS value
          FROM ts.observation o JOIN core.point p ON p.id = o.point_id
         WHERE p.building_id = %s AND o.ts >= %s AND o.ts < %s
           AND ((p.zone_id = ANY(%s) AND p.point_type = ANY(%s)) OR (p.zone_id IS NULL AND p.point_type = ANY(%s)))""",
                        (building_id, start.to_pydatetime(), end.to_pydatetime(), zone_ids, list(ZONE_TYPES),
                         list(BUILDING_TYPES))).fetchall()
    raw = pd.DataFrame(rows, columns=["zone_id", "point_type", "ts", "quality", "value"])
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
    raw["value"] = raw["value"].astype("float64")
    building = raw[raw["zone_id"].isna()]
    weather = (building.pivot_table(index="ts", columns="point_type", values="value", aggfunc="mean").reindex(grid)
               if not building.empty else pd.DataFrame(index=grid))
    if "outdoor_temperature" in weather:
        weather["outdoor_temperature"] = weather["outdoor_temperature"].ffill(limit=3)
    out = {}
    for zone in zone_ids:
        z = raw[raw["zone_id"] == zone]
        frame = (z.pivot_table(index="ts", columns="point_type", values="value", aggfunc="mean").reindex(grid)
                 if not z.empty else pd.DataFrame(index=grid))
        for t in OCCUPANCY_TYPES:
            q = z[z["point_type"] == t].groupby("ts")["quality"].max().reindex(grid)
            frame[f"{t}_measured"] = (q == 0) & frame.get(t, pd.Series(index=grid, dtype=float)).notna()
        for col in weather:
            frame[col] = weather[col]
        out[zone] = frame
    return out


def window(split: dict[str, Any], name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(split[name]["start"]), pd.Timestamp(split[name]["end"])

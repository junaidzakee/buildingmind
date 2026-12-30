"""The building state (contract getBuildingState): what the sensors say about a building at one time.

Read from the canonical points only, for any building with indoor temperatures, with or without a twin model.
Every value is the point's last reading within MAX_AGE up to `at`; older means null, never carried further.
Nothing here is model output. Points of one type in one zone are averaged (valves, temperatures), summed
(fans, meters) or combined with "any" (windows). Readings the dataset marks as outliers or out of range
(quality 3, 4) and physically impossible ones (data.PLAUSIBLE) are left out. Gap-filled readings (quality 1)
are used, except for occupancy, where a filled-in guess is not a measurement. The synthetic occupancy
schedule (quality 2) is reported under its own name and only where a building has no measured occupancy.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from typing import Any

import pandas as pd
import psycopg

from bm_common.problems import ApiError
from twin.data import PLAUSIBLE, VALVE_TYPES

MAX_AGE = timedelta(hours=2)
CLOSED = 0.01                      # evaluation.CLOSED: a valve below this counts as closed
MIN_KW = 0.1                       # control.METER_MODE_MIN_KW: below this a meter gives no heating/cooling direction
FAN_MIN = 0.01                     # kW or Hz: a fan above this is running

WEATHER = {"outdoor_temperature": "outdoor_temperature_degc", "outdoor_humidity": "outdoor_humidity_pct",
           "solar_irradiance": "solar_irradiance_wm2", "wind_speed": "wind_speed_ms", "cloud_cover": "cloud_cover_pct"}
METERS = {"electric_power_total": "electric_power_kw", "pv_power": "pv_power_kw", "hvac_power": "hvac_power_kw",
          "electric_power_gross": "electric_power_gross_kw", "heating_power": "heating_power_kw",
          "cooling_power": "cooling_power_kw", "kitchen_power": "kitchen_power_kw", "dhw_power": "dhw_power_kw"}
CORE_METERS = ("electric_power_kw", "pv_power_kw", "hvac_power_kw")      # always present, null if not metered
EQUIPMENT = {"lighting_power": "lighting_power_kw", "plug_power": "plug_power_kw", "fan_power": "fan_power_kw",
             "fan_speed": "fan_speed_hz", "cooling_power": "cooling_power_kw", "damper_position": "damper_position",
             "supply_air_temperature": "supply_air_temperature_degc", "supply_air_flow": "supply_air_flow_m3s",
             "window_state": "window_open", "blind_position": "blind_position"}
SUMMED = {"lighting_power", "plug_power", "fan_power", "cooling_power", "supply_air_flow"}
OCCUPANCY = ("occupancy_count", "occupancy_presence")
ZONE_TYPES = ("zone_air_temperature", "zone_setpoint", *VALVE_TYPES, "indoor_humidity", "co2", "illuminance",
              *OCCUPANCY, *EQUIPMENT)
TYPES = sorted({*ZONE_TYPES, *WEATHER, *METERS, "occupancy_synthetic"})


def _iso(ts: Any) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").isoformat().replace("+00:00", "Z")


def latest(conn: psycopg.Connection, building_id: str) -> pd.Timestamp | None:
    """The time of the building's newest indoor temperature."""
    row = conn.execute("""SELECT max(o.ts) AS ts FROM core.point p CROSS JOIN LATERAL
                            (SELECT ts FROM ts.observation WHERE point_id = p.id ORDER BY ts DESC LIMIT 1) o
                           WHERE p.building_id = %s AND p.point_type = 'zone_air_temperature'""",
                       (building_id,)).fetchone()
    return None if row["ts"] is None else pd.Timestamp(row["ts"]).tz_convert("UTC")


def active_twin(conn: psycopg.Connection, building_id: str) -> dict[str, Any] | None:
    row = conn.execute("""SELECT t.id::text AS id, t.backend, t.version FROM twin.model_pairing p
                            JOIN twin.twin_model t ON t.id = p.thermal_model_id
                           WHERE p.building_id = %s AND p.status = 'ACTIVE'""", (building_id,)).fetchone()
    return None if row is None else dict(row)


class _Values:
    """The readings of one zone, or of the building as a whole."""

    def __init__(self) -> None:
        self.has: set[str] = set()
        self.read: dict[str, list[float]] = defaultdict(list)
        self.points: dict[str, int] = defaultdict(int)

    def get(self, ptype: str) -> float | None:
        values = self.read.get(ptype)
        if not values:
            return None
        if ptype in SUMMED:                                # a sum with a missing part would be too low
            return round(sum(values), 6) if len(values) == self.points[ptype] else None
        return round(sum(values) / len(values), 6)

    def any(self, ptype: str) -> bool | None:
        values = self.read.get(ptype)
        return None if not values else any(v > 0 for v in values)


def _hvac_mode(z: _Values, valve: float | None, building: _Values) -> str | None:
    """OFF, HEATING, COOLING or VENTILATION from the valve, the fan and the meters; null when they do not say."""
    fan = [v for v in (z.get("fan_speed"), z.get("fan_power")) if v is not None]
    idle = "VENTILATION" if any(v > FAN_MIN for v in fan) else "OFF"
    if valve is None:
        cooling = z.get("cooling_power")
        return None if cooling is None else "COOLING" if cooling > MIN_KW else idle
    if valve <= CLOSED:
        return idle
    if "valve_position" not in z.has:
        kinds = z.has & set(VALVE_TYPES)
        if kinds == {"cooling_valve_position"}:
            return "COOLING"
        if kinds == {"heating_valve_position"}:
            return "HEATING"
    net = building.get("hvac_power")
    if net is None and None not in (heat := building.get("heating_power"), cool := building.get("cooling_power")):
        net = heat - cool
    if net is None or abs(net) < MIN_KW:
        return None                                        # the same valve heats and cools: direction unknown
    return "HEATING" if net > 0 else "COOLING"


def _occupancy(z: _Values) -> dict[str, Any] | None:
    count, presence = z.get("occupancy_count"), z.any("occupancy_presence")
    if count is not None:
        return {"count": count, "presence": count > 0 if presence is None else presence, "source": "MEASURED_COUNT"}
    if presence is not None:
        return {"count": None, "presence": presence, "source": "MEASURED_PRESENCE"}
    return None


def _zone(zone_id: str, z: _Values, building: _Values) -> dict[str, Any]:
    valves = [v for t in VALVE_TYPES for v in z.read.get(t, [])]
    complete = valves and len(valves) == sum(z.points[t] for t in VALVE_TYPES)
    valve = round(sum(valves) / len(valves), 6) if complete else None
    out = {"zone_id": zone_id, "air_temperature_degc": z.get("zone_air_temperature"),
           "setpoint_degc": z.get("zone_setpoint"), "hvac_mode": _hvac_mode(z, valve, building),
           "hvac_power_kw": None,                          # no building has a heating/cooling meter that covers a zone's HVAC
           "valve_position": valve, "relative_humidity_pct": z.get("indoor_humidity"), "co2_ppm": z.get("co2"),
           "illuminance_lux": z.get("illuminance"),
           "equipment": {name: z.any(t) if t == "window_state" else z.get(t)
                         for t, name in EQUIPMENT.items() if t in z.has}}
    if (occupancy := _occupancy(z)) is not None:
        out["occupancy"] = occupancy
    return out


def building_state(conn: psycopg.Connection, building_id: str, at: pd.Timestamp | None = None) -> dict[str, Any]:
    if conn.execute("SELECT 1 FROM core.building WHERE id = %s", (building_id,)).fetchone() is None:
        raise ApiError("NOT_FOUND", f"Building '{building_id}' not found")
    if at is None:
        at = latest(conn, building_id)
        if at is None:
            raise ApiError("NOT_FOUND", f"Building '{building_id}' has no indoor temperature measurements")
    rows = conn.execute("""SELECT p.zone_id, p.point_type, o.ts, o.value, o.quality
                             FROM core.point p LEFT JOIN LATERAL
                               (SELECT ts, value, quality FROM ts.observation
                                 WHERE point_id = p.id AND ts > %(from)s AND ts <= %(at)s AND value IS NOT NULL
                                   AND (quality <= 1 OR (quality = 2 AND p.point_type = 'occupancy_synthetic'))
                                 ORDER BY ts DESC LIMIT 1) o ON true
                            WHERE p.building_id = %(b)s AND p.point_type = ANY(%(types)s)
                            ORDER BY p.zone_id NULLS FIRST, p.id""",
                        {"from": (at - MAX_AGE).to_pydatetime(), "at": at.to_pydatetime(), "b": building_id,
                         "types": TYPES}).fetchall()
    building, zones, used = _Values(), defaultdict(_Values), []
    for r in rows:
        t = r["point_type"]
        z = building if r["zone_id"] is None else zones[r["zone_id"]]
        z.has.add(t)
        z.points[t] += 1
        if r["ts"] is None or (t in OCCUPANCY and r["quality"] != 0):
            continue
        lo, hi = PLAUSIBLE.get(t, (float("-inf"), float("inf")))
        if not lo <= r["value"] <= hi:
            continue
        z.read[t].append(float(r["value"]))
        used.append(r["ts"])
    if not used:
        raise ApiError("NOT_FOUND", f"No measurements of building '{building_id}' in the 2 hours up to {_iso(at)}")
    zones = {k: v for k, v in zones.items() if v.has & {"zone_air_temperature", "zone_setpoint", *VALVE_TYPES, *OCCUPANCY}}
    meters = {name: building.get(t) for t, name in METERS.items() if t in building.has or name in CORE_METERS}
    if "occupancy_synthetic" in building.has and not any(z.has & set(OCCUPANCY) for z in zones.values()):
        meters["occupancy_synthetic"] = building.get("occupancy_synthetic")
    return {"building_id": building_id, "at": _iso(at),
            "freshness_s": int((at - pd.Timestamp(min(used)).tz_convert("UTC")).total_seconds()),
            "weather": {name: building.get(t) for t, name in WEATHER.items()},
            "zones": [_zone(k, zones[k], building) for k in sorted(zones)],
            "building": meters, "twin_model": active_twin(conn, building_id)}

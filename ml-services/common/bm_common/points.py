"""Canonical point types, their units and aggregation, unit conversion, and the
capabilities each point type provides (AD-4, AD-10).

Every service reads point types, never dataset column names. Canonical units are SI
except where the field's convention is clearer: degC for temperatures, % for relative
humidity and cloud cover, kW for power.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PointType:
    name: str
    unit: str
    aggregation: str  # resampling: mean | max | min | sum | last
    capability: str | None = None


_TYPES = [
    # power (kW)
    PointType("electric_power_total", "kW", "mean", "electric_power_total"),
    PointType("electric_power_gross", "kW", "mean", "electric_power_gross"),
    PointType("hvac_power", "kW", "mean", "hvac_power"),
    PointType("heating_power", "kW", "mean", "heating_power"),
    PointType("cooling_power", "kW", "mean", "cooling_power"),
    PointType("pv_power", "kW", "mean", "pv_power"),
    PointType("lighting_power", "kW", "mean", "lighting_power"),
    PointType("plug_power", "kW", "mean"),
    PointType("fan_power", "kW", "mean"),
    PointType("kitchen_power", "kW", "mean"),
    PointType("dhw_power", "kW", "mean"),
    PointType("shower_flow", "m3/s", "mean"),
    PointType("dhw_volume", "m3", "sum"),
    # temperatures (degC)
    PointType("zone_air_temperature", "degC", "mean", "zone_air_temperature"),
    PointType("zone_setpoint", "degC", "mean", "zone_setpoint"),
    PointType("zone_cooling_setpoint", "degC", "mean", "zone_setpoint"),
    PointType("zone_heating_setpoint", "degC", "mean", "zone_setpoint"),
    PointType("outdoor_temperature", "degC", "mean", "outdoor_temperature"),
    PointType("dew_point_temperature", "degC", "mean"),
    PointType("supply_air_temperature", "degC", "mean"),
    PointType("mixed_air_temperature", "degC", "mean"),
    PointType("return_air_temperature", "degC", "mean"),
    PointType("chilled_water_supply_temperature", "degC", "mean"),
    PointType("chilled_water_return_temperature", "degC", "mean"),
    PointType("hot_water_supply_temperature", "degC", "mean"),
    PointType("hot_water_return_temperature", "degC", "mean"),
    # fractions 0..1
    PointType("valve_position", "1", "mean", "valve_position"),
    PointType("cooling_valve_position", "1", "mean", "valve_position"),
    PointType("heating_valve_position", "1", "mean", "valve_position"),
    PointType("damper_position", "1", "mean"),
    PointType("blind_position", "1", "mean", "blind_position"),
    PointType("blind_angle", "1", "mean", "blind_position"),
    PointType("window_state", "1", "max", "window_state"),
    PointType("occupancy_presence", "1", "max", "occupancy_presence"),
    PointType("fan_speed_fraction", "1", "mean"),
    PointType("equipment_mode", "1", "last"),
    # occupancy (people)
    PointType("occupancy_count", "count", "mean", "occupancy_measured"),
    PointType("occupancy_synthetic", "count", "mean", "occupancy_synthetic"),
    PointType("wifi_connected_devices", "count", "mean"),
    # air quality and environment
    PointType("indoor_humidity", "%", "mean", "indoor_humidity"),
    PointType("outdoor_humidity", "%", "mean", "outdoor_humidity"),
    PointType("mixed_air_humidity", "%", "mean"),
    PointType("supply_air_humidity", "%", "mean"),
    PointType("return_air_humidity", "%", "mean"),
    PointType("co2", "ppm", "mean", "co2"),
    PointType("outdoor_co2", "ppm", "mean"),
    PointType("voc", "ppb", "mean"),
    PointType("pm25", "ug/m3", "mean"),
    PointType("illuminance", "lux", "mean"),
    PointType("sound_pressure_level", "dBA", "mean"),
    PointType("solar_irradiance", "W/m2", "mean", "solar_irradiance"),
    PointType("cloud_cover", "%", "mean"),
    PointType("wind_speed", "m/s", "mean"),
    PointType("wind_direction", "deg", "mean"),
    PointType("barometric_pressure", "hPa", "mean"),
    # HVAC flows and drives
    PointType("supply_air_flow", "m3/s", "mean"),
    PointType("outdoor_air_flow", "m3/s", "mean"),
    PointType("chilled_water_flow", "m3/s", "mean"),
    PointType("hot_water_flow", "m3/s", "mean"),
    PointType("fan_speed", "Hz", "mean"),
    PointType("supply_air_pressure", "Pa", "mean"),
    PointType("filter_pressure_drop", "Pa", "mean"),
    PointType("supply_air_temperature_setpoint", "degC", "mean"),
]

POINT_TYPES: dict[str, PointType] = {t.name: t for t in _TYPES}

# (from, to) -> function. Identity conversions are implicit.
_CONVERSIONS = {
    ("W", "kW"): lambda v: v / 1000.0,
    ("kW", "W"): lambda v: v * 1000.0,
    ("degF", "degC"): lambda v: (v - 32.0) * 5.0 / 9.0,
    ("K", "degC"): lambda v: v - 273.15,
    ("%", "1"): lambda v: v / 100.0,
    ("1", "%"): lambda v: v * 100.0,
    ("km/h", "m/s"): lambda v: v / 3.6,
    ("GPM", "m3/s"): lambda v: v * 6.30901964e-5,
    ("CFM", "m3/s"): lambda v: v * 4.71947443e-4,
    ("L/s", "m3/s"): lambda v: v / 1000.0,
    ("CMH", "m3/s"): lambda v: v / 3600.0,
    ("m3/h", "m3/s"): lambda v: v / 3600.0,
    ("L", "m3"): lambda v: v / 1000.0,
}
_ALIASES = {"0/1": "1", "°C": "degC", "C": "degC", "°F": "degF", "F": "degF", "W/m^2": "W/m2", "W/m²": "W/m2",
            "people": "count", "number": "count", "Celsius": "degC", "dba": "dBA", "Degree": "deg", "degree": "deg", "binary": "1", "fraction": "1", "μg/m3": "ug/m3", "mu_g/m3": "ug/m3"}
# Energy per sampling interval, e.g. 'kWh/5min' -> kW = value * 60 / 5
_ENERGY_PER_STEP = re.compile(r"^kWh/(\d+)min$")


class UnitError(ValueError):
    pass


def canonical_unit(point_type: str) -> str:
    try:
        return POINT_TYPES[point_type].unit
    except KeyError as exc:
        raise UnitError(f"unknown point type '{point_type}'") from exc


def normalise_unit(unit: str) -> str:
    return _ALIASES.get(unit.strip(), unit.strip())


def can_convert(src: str, point_type: str) -> bool:
    try:
        converter(src, point_type)
        return True
    except UnitError:
        return False


def converter(src: str, point_type: str):
    """Returns a function converting values from the source unit to the point type's canonical unit."""
    dst = canonical_unit(point_type)
    src = normalise_unit(src)
    if src == dst:
        return lambda v: v
    m = _ENERGY_PER_STEP.match(src)
    if m and dst == "kW":
        minutes = int(m.group(1))
        return lambda v: v * 60.0 / minutes
    try:
        return _CONVERSIONS[(src, dst)]
    except KeyError as exc:
        raise UnitError(f"cannot convert '{src}' to '{dst}' for point type '{point_type}'") from exc


def convert(values: pd.Series | np.ndarray, src: str, point_type: str):
    return converter(src, point_type)(values)


def capability_of(point_type: str) -> str | None:
    t = POINT_TYPES.get(point_type)
    return t.capability if t else None

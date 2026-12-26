"""Room model of the simulated energy study (research doc, section 8, design of Phase 4). Research code: no
endpoint uses it, and it says nothing about how a real building responds.

The conductances of the simple hourly method of ISO 13790 (5R1C), with a heat capacity for air and furniture
added, because otherwise the air would follow each control step at once:

    outdoor --Hve-- AIR(Ca) --His-- surface --Hms-- MASS(Cm) --Hem-- outdoor
                                    surface --Hw--- outdoor

Implicit Euler steps. All quantities are per m2 of floor: W/m2, W/m2K, J/m2K. Heat into the room is positive.

FAST equipment gives its heat to the air at once. SLOW equipment (embedded radiant) passes it through a store
with time constant TAU, then half to the air and half to surfaces and mass.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from numba import njit

STEP_S = 900.0                # one control step
SUBSTEPS = 3                  # 5-minute steps
SETBACK, COMFORT, EASE = 0, 1, 2

# ISO 13790, as implemented in RC_BuildingSimulator (ETH Zurich)
A_TOTAL, H_AIR_SURFACE, H_SURFACE_MASS = 4.5, 3.45, 9.1
MASS = {"light": (110e3, 2.5), "medium": (165e3, 2.5), "heavy": (260e3, 3.0)}   # J/m2K, mass area m2/m2
C_AIR = 10e3                  # ISO 52016-1 Table B.17, air and furniture
AIR = 1.2 * 1006 / 3600       # Wh/m3K: heat per m3/h of air and K
TAU = 2 * 3600.0              # s; 95% after 6 h, embedded surface systems take 1 to 9 h (Ning et al. 2017)
COP_COOL, COP_HEAT = 4.0, 3.5
FAN = 1500 / (1.2 * 1006 * 10)   # W per W of heat: 1.5 kW per m3/s (EN 16798-3, SFP 4) at 10 K
PUMP = 0.02
MIN_FLOW = 0.3                # share of design flow while the room is conditioned
OVERSIZE_COOL, OVERSIZE_HEAT = 1.15, 1.25   # ASHRAE 90.1 Appendix G
DESIGN_COOL_C, DESIGN_HEAT_C = 24.0, 22.0
PERSON_W = 75.0               # sensible, ASHRAE Handbook Fundamentals, office work


@dataclass(frozen=True)
class Room:
    """What a room is, apart from its mass and equipment."""
    area_m2: float
    h_opaque: float
    h_window: float
    solar_aperture: float      # gain in W/m2 of floor per W/m2 of horizontal irradiance
    air_m3h_m2: float          # outdoor air always present, after heat recovery
    air_m3h_person: float      # per person present, after heat recovery
    heating: bool


ROBOD_ROOM = Room(area_m2=100.0, h_opaque=0.2 * 0.5, h_window=0.2 * 2.8, solar_aperture=0.2 * 0.4 * 0.5 * 0.6,
                  air_m3h_m2=0.2 * 3.0, air_m3h_person=36.0, heating=False)
SOLACE_AREA = 94.3 / 2


def solace_room(irradiation_kwh_m2_year: float) -> Room:
    """Florio et al., Energies 2022, 15, 793; solar gains of 62.4 kWh/m2 a year spread over the irradiance."""
    return Room(area_m2=SOLACE_AREA, h_opaque=0.41, h_window=0.28, solar_aperture=62.4 / irradiation_kwh_m2_year,
                air_m3h_m2=0.15 + 0.43 * 0.6, air_m3h_person=36.0 * 0.6, heating=True)


class Parameters(NamedTuple):
    """One simulated room, as the compiled code reads it."""
    c_air: float
    c_mass: float
    h_is: float
    h_ms: float
    h_w: float
    h_em: float
    mass_share: float
    surface_share: float
    cool_max: float
    heat_max: float
    slow: bool
    tau: float
    cop_cool: float
    cop_heat: float
    transport: float


def parameters(room: Room, mass: str, equipment: str, cool_max: float, heat_max: float) -> Parameters:
    capacity, mass_area = MASS[mass]
    h_ms = H_SURFACE_MASS * mass_area
    share = mass_area / A_TOTAL
    return Parameters(C_AIR, capacity, H_AIR_SURFACE * A_TOTAL, h_ms, room.h_window, 1 / (1 / room.h_opaque - 1 / h_ms), share,
                      1 - share - room.h_window / (H_SURFACE_MASS * A_TOTAL), cool_max, heat_max if room.heating else 0.0,
                      equipment == "slow", TAU, COP_COOL, COP_HEAT, PUMP if equipment == "slow" else FAN)


@dataclass
class Drivers:
    """What happens to the room, whatever the control does. One value per 15-minute step."""
    outdoor: np.ndarray        # degC
    solar: np.ndarray          # gain, W/m2
    internal: np.ndarray       # sensible gain from people, lights and equipment, W/m2
    h_air: np.ndarray          # outdoor air, W/m2K


def drivers(room: Room, outdoor, irradiance, people, electric_w) -> Drivers:
    """people: number present; electric_w: heat of lights and equipment in the room, W."""
    people = np.asarray(people, dtype=float)
    return Drivers(np.asarray(outdoor, dtype=float), room.solar_aperture * np.asarray(irradiance, dtype=float),
                   (PERSON_W * people + np.asarray(electric_w, dtype=float)) / room.area_m2,
                   AIR * (room.air_m3h_m2 + room.air_m3h_person * people / room.area_m2))


def size(room: Room, d: Drivers) -> tuple[float, float]:
    """Cooling and heating limit: the steady load at design conditions of the given (training) drivers,
    oversized. The same rule for every room and every strategy."""
    def h_total(h_air: float) -> float:
        return room.h_opaque + room.h_window + h_air
    hot, cold = np.quantile(d.outdoor, [0.99, 0.01])
    load = (np.quantile(d.solar, 0.99) + np.quantile(d.internal, 0.99) + h_total(np.quantile(d.h_air, 0.99)) * (hot - DESIGN_COOL_C))
    heat = h_total(np.quantile(d.h_air, 0.99)) * (DESIGN_HEAT_C - cold)
    return OVERSIZE_COOL * max(load, 0.0), OVERSIZE_HEAT * max(heat, 0.0) if room.heating else 0.0


def with_limits(p: Parameters, cool_max: float, heat_max: float) -> Parameters:
    return p._replace(cool_max=cool_max, heat_max=heat_max)


# columns of a trace, one row per control step
AIR_T, OPERATIVE_T, MASS_T, STORE, HEAT_IN, COOL_OUT, ELECTRIC, DELIVERED = range(8)


@njit(cache=True)
def setpoints(state, low, high, margin, setback_low=16.0, setback_high=30.0):
    """Heating and cooling setpoint. The planned setback band is constraints.py's band for an empty zone."""
    if state == SETBACK:
        return setback_low, setback_high
    if state == EASE:
        margin = 0.0
    if high - low < 2 * margin:
        return (low + high) / 2, (low + high) / 2
    return low + margin, high - margin


@njit(cache=True)
def simulate(p, outdoor, solar, internal, h_air, state, low, high, margin, start_c, substeps, setback_low, setback_high):
    """The trace of one room under one series of control states. low and high: ends of the allowed range as
    known when each step's decision is made. Temperatures are means over the step, MASS_T and STORE its end;
    HEAT_IN, COOL_OUT (supplied by the plant), ELECTRIC and DELIVERED (into the room, signed) are mean W/m2."""
    n = len(outdoor)
    out = np.zeros((n, 8))
    dt = STEP_S / substeps
    air, mass, store = start_c, start_c, 0.0
    s = p.h_is + p.h_ms + p.h_w
    ca, cm = p.c_air / dt, p.c_mass / dt
    a12 = p.h_is * p.h_ms / s
    a22 = cm + p.h_ms + p.h_em - p.h_ms ** 2 / s
    design = max(p.cool_max, p.heat_max)
    for i in range(n):
        to = outdoor[i]
        heat_at, cool_at = setpoints(state[i], low[i], high[i], margin, setback_low, setback_high)
        band = min(1.0, max((cool_at - heat_at) / 2, 0.25))
        rest = 0.5 * internal[i] + solar[i]
        a11 = ca + p.h_is + h_air[i] - p.h_is ** 2 / s
        det = a11 * a22 - a12 ** 2
        for _ in range(substeps):
            supply = given = 0.0
            if p.slow:
                heat = p.heat_max * min(max((heat_at + band - air) / band, 0.0), 1.0)
                cool = p.cool_max * min(max((air - cool_at + band) / band, 0.0), 1.0)
                supply = heat - cool
                store = (store + dt * supply) / (1 + dt / p.tau)
                given = store / p.tau
            qa = 0.5 * internal[i] + 0.5 * given
            qs = p.surface_share * rest + (1 - p.mass_share) * 0.5 * given
            qm = p.mass_share * (rest + 0.5 * given)
            b1 = ca * air + h_air[i] * to + qa + p.h_is * (p.h_w * to + qs) / s
            b2 = cm * mass + p.h_em * to + qm + p.h_ms * (p.h_w * to + qs) / s
            new_air = (b1 * a22 + a12 * b2) / det
            if not p.slow:
                gain = a22 / det                       # K per W/m2 given to the air
                if new_air > cool_at:
                    supply = -min(p.cool_max, (new_air - cool_at) / gain)
                elif new_air < heat_at:
                    supply = min(p.heat_max, (heat_at - new_air) / gain)
                given = supply
                new_air += gain * supply
            mass = (b2 + a12 * new_air) / a22
            air = new_air
            surface = (p.h_is * air + p.h_ms * mass + p.h_w * to + qs) / s
            flow = max(abs(supply), MIN_FLOW * design if state[i] != SETBACK else 0.0)
            out[i, AIR_T] += air / substeps
            out[i, OPERATIVE_T] += (0.3 * air + 0.7 * surface) / substeps
            out[i, HEAT_IN] += max(supply, 0.0) / substeps
            out[i, COOL_OUT] += max(-supply, 0.0) / substeps
            out[i, ELECTRIC] += (max(supply, 0.0) / p.cop_heat + max(-supply, 0.0) / p.cop_cool + p.transport * flow) / substeps
            out[i, DELIVERED] += given / substeps
        out[i, MASS_T], out[i, STORE] = mass, store
    return out


def run(p: Parameters, d: Drivers, state, low, high, margin: float = 0.5, start_c: float = 25.0, substeps: int = SUBSTEPS,
        setback: tuple[float, float] = (16.0, 30.0)) -> np.ndarray:
    n = len(d.outdoor)
    return simulate(p, d.outdoor, d.solar, d.internal, d.h_air, np.broadcast_to(np.asarray(state, dtype=np.int8), n).copy(),
                    np.broadcast_to(np.asarray(low, dtype=float), n).copy(), np.broadcast_to(np.asarray(high, dtype=float), n).copy(),
                    float(margin), float(start_c), substeps, float(setback[0]), float(setback[1]))


def insulated(room: Room, factor: float) -> Room:
    return replace(room, h_opaque=room.h_opaque * factor, h_window=room.h_window * factor)

"""The simulator is checked before any strategy is compared (research doc, design of Phase 4)."""

from __future__ import annotations

import numpy as np
import pytest

from occupancy import room_model as rm

SOLACE = rm.solace_room(1300.0)
TYPES = [(m, e) for m in rm.MASS for e in ("fast", "slow")]
N = 96 * 10


def weather(n: int = N, mean: float = 28.0, swing: float = 4.0, sun: float = 800.0):
    hour = np.arange(n) / 4 % 24
    return mean + swing * np.sin((hour - 9) / 24 * 2 * np.pi), sun * np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None)


def office(room, **kw) -> rm.Drivers:
    out, sun = weather(**kw)
    hour = np.arange(len(out)) / 4 % 24
    busy = (hour >= 9) & (hour < 18)
    return rm.drivers(room, out, sun, 6.0 * busy, 1000.0 * busy + 100)


def limited(room, d, mass="medium", equipment="fast") -> rm.Parameters:
    return rm.parameters(room, mass, equipment, *rm.size(room, d))


def day_state(n: int = N) -> np.ndarray:
    hour = np.arange(n) / 4 % 24
    return np.where((hour >= 8) & (hour < 18), rm.COMFORT, rm.SETBACK)


def energy(trace) -> float:
    return float(trace[96 * 3:, rm.ELECTRIC].sum())


CASES = [(rm.ROBOD_ROOM, {}), (SOLACE, {"mean": 2.0, "sun": 200.0}), (SOLACE, {"mean": 24.0})]


@pytest.mark.parametrize("room,kw", CASES)
@pytest.mark.parametrize("mass,equipment", TYPES)
def test_the_energy_balance_closes(room, kw, mass, equipment):
    """Heat stored = heat in - heat out, over the whole run, computed here from temperatures alone."""
    d = office(room, **kw)
    p = limited(room, d, mass, equipment)
    t = rm.run(p, d, day_state(), 22.0, 26.0, substeps=1)            # one step: the trace holds the end temperatures
    air, tm, given = t[:, rm.AIR_T], t[:, rm.MASS_T], t[:, rm.DELIVERED]
    surface = (t[:, rm.OPERATIVE_T] - 0.3 * air) / 0.7
    lost_glass = room.h_window / (rm.H_SURFACE_MASS * rm.A_TOTAL) * (0.5 * d.internal + d.solar)   # ISO 13790: part of the gains leaves at once
    out = d.h_air * (air - d.outdoor) + p.h_w * (surface - d.outdoor) + p.h_em * (tm - d.outdoor)
    net = float(((d.internal + d.solar - lost_glass + given - out) * rm.STEP_S).sum())
    stored = p.c_air * (air[-1] - 25.0) + p.c_mass * (tm[-1] - 25.0)
    turnover = float((np.abs(given) + d.internal + d.solar).sum() * rm.STEP_S)
    assert abs(net - stored) < 1e-9 * turnover
    supplied = float((t[:, rm.HEAT_IN] - t[:, rm.COOL_OUT]).sum() * rm.STEP_S)
    assert supplied == pytest.approx(float(given.sum() * rm.STEP_S) + t[-1, rm.STORE], rel=1e-9)   # nothing is lost in the slow store


def test_a_steady_state_matches_a_hand_calculation():
    """No sun, nobody, 0 degC outside, 20 degC held: heat = (opaque + air + window behind the surface film) x 20 K.
    By hand: 0.41 reaches the surface through 1/22.75 and is given with that part included; so the conductance from
    the surface out is 0.41 + 0.28 = 0.69; in series with 15.525 to the air it is 0.66064; air 0.33533 x 0.408 = 0.13682."""
    n = 96 * 60
    d = rm.drivers(SOLACE, np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n))
    p = rm.parameters(SOLACE, "medium", "fast", 50.0, 50.0)
    t = rm.run(p, d, rm.COMFORT, 20.0, 26.0, margin=0.0, start_c=20.0)
    assert t[-1, rm.AIR_T] == pytest.approx(20.0, abs=1e-6)
    assert t[-1, rm.HEAT_IN] == pytest.approx((0.66064 + 0.13682) * 20, rel=2e-4)
    assert t[-1, rm.ELECTRIC] == pytest.approx(15.949 / 3.5 + 0.12425 * max(15.949, 0.3 * 50), rel=1e-3)


@pytest.mark.parametrize("mass", rm.MASS)
def test_a_free_floating_room_approaches_outdoor_conditions(mass):
    n = 96 * 90
    d = rm.drivers(SOLACE, np.full(n, 12.0), np.zeros(n), np.zeros(n), np.zeros(n))
    t = rm.run(rm.parameters(SOLACE, mass, "fast", 0.0, 0.0), d, rm.SETBACK, 20.0, 26.0, start_c=25.0)[:, rm.AIR_T]
    assert np.all(np.diff(t) <= 1e-12) and t[-1] == pytest.approx(12.0, abs=0.01)
    day = np.argmax(t < 12 + 13 / np.e) / 96     # the time constant is (Cm + Ca) / H: days, and longer for a heavier room
    assert day == pytest.approx((rm.MASS[mass][0] + rm.C_AIR) / 0.80 / 86400, rel=0.12)


@pytest.mark.parametrize("room,kw", CASES)
@pytest.mark.parametrize("mass,equipment", TYPES)
def test_half_the_time_step_changes_energy_by_less_than_one_percent(room, kw, mass, equipment):
    d = office(room, **kw)
    p = limited(room, d, mass, equipment)
    a, b = (energy(rm.run(p, d, day_state(), 22.0, 26.0, substeps=k)) for k in (rm.SUBSTEPS, 2 * rm.SUBSTEPS))
    assert abs(b / a - 1) < 0.01


@pytest.mark.parametrize("equipment", ["fast", "slow"])
@pytest.mark.parametrize("kw", [{"mean": 0.0, "sun": 100.0}, {"mean": 30.0}])
def test_energy_changes_in_the_right_direction(kw, equipment):
    d = office(SOLACE, **kw)
    p = limited(SOLACE, d, equipment=equipment)
    base = energy(rm.run(p, d, day_state(), 22.0, 26.0))
    better = rm.insulated(SOLACE, 0.5)
    q = rm.parameters(better, "medium", equipment, p.cool_max, p.heat_max)
    assert energy(rm.run(q, d, day_state(), 22.0, 26.0)) < base                                       # more insulation
    assert energy(rm.run(p, d, rm.COMFORT, 22.0, 26.0)) > base                                         # no setback
    assert energy(rm.run(p, d, day_state(), 21.0, 27.0)) < base                                       # a wider range
    assert energy(rm.run(p._replace(cop_cool=5.0, cop_heat=5.0), d, day_state(), 22.0, 26.0)) < base   # higher efficiency


@pytest.mark.parametrize("mass,equipment", TYPES)
def test_equipment_never_exceeds_its_limit(mass, equipment):
    d = office(rm.ROBOD_ROOM, mean=32.0)
    for scale in (1.0, 0.4):     # as sized, and far too small
        p = limited(rm.ROBOD_ROOM, d, mass, equipment)
        p = rm.with_limits(p, scale * p.cool_max, p.heat_max)
        t = rm.run(p, d, day_state(), 22.0, 26.0)
        assert t[:, rm.COOL_OUT].max() <= p.cool_max + 1e-9 and t[:, rm.HEAT_IN].max() == 0.0     # ROBOD has no heating
        assert np.abs(t[:, rm.DELIVERED]).max() <= p.cool_max + 1e-9
    assert t[:, rm.COOL_OUT].max() == pytest.approx(p.cool_max) and t[96 * 3:, rm.AIR_T].max() > 27   # too small: it runs at the limit, and the room gets warm


def recovery(equipment: str, mass: str, scale: float = 1.0) -> int:
    """Steps until a room at 30 degC is back at 26 degC."""
    d = office(rm.ROBOD_ROOM, mean=30.0, swing=0.0, sun=0.0)
    p = limited(rm.ROBOD_ROOM, d, mass, equipment)
    return int(np.argmax(rm.run(rm.with_limits(p, scale * p.cool_max, 0.0), d, rm.COMFORT, 22.0, 26.0, start_c=30.0)[:, rm.AIR_T] <= 26.0))


def test_recovery_takes_longer_with_slow_equipment_a_heavier_room_and_less_power():
    for mass in rm.MASS:
        assert recovery("slow", mass) > recovery("fast", mass) >= 1
        assert recovery("fast", mass, 0.6) > recovery("fast", mass)
    assert recovery("fast", "heavy") > recovery("fast", "light")


def test_the_same_inputs_give_the_same_output():
    d = office(SOLACE)
    p = limited(SOLACE, d, "light", "slow")
    assert np.array_equal(rm.run(p, d, day_state(), 22.0, 26.0), rm.run(p, d, day_state(), 22.0, 26.0))


def test_setpoints():
    assert rm.setpoints(rm.SETBACK, 22.0, 26.0, 0.5) == (16.0, 30.0)
    assert rm.setpoints(rm.COMFORT, 22.0, 26.0, 0.5) == (22.5, 25.5)
    assert rm.setpoints(rm.EASE, 22.0, 26.0, 0.5) == (22.0, 26.0)
    assert rm.setpoints(rm.COMFORT, 25.0, 26.0, 1.0) == (25.5, 25.5)
    from occupancy.constraints import BANDS
    assert rm.setpoints(rm.SETBACK, 0, 0, 0) == (BANDS["UNOCCUPIED"]["t_min_degc"], BANDS["UNOCCUPIED"]["t_max_degc"])

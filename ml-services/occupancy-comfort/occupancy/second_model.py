"""Independent check of the energy study: a second, deliberately simpler room model, written separately from
room_model.py (it imports nothing from it but the names of the control states). If it ranks the strategies
differently, the conclusion of the study is not robust.

One temperature for air and mass together, explicit 1-minute steps, on/off equipment at full power with a
hysteresis of 0.5 K around the setpoint, a fan or pump that runs only with the equipment. Slow equipment
passes its heat through a 2-hour store. Units: W, J and K per m2 of floor. Comfort is scored directly with
S2's PMV function, not with the table of the main model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from occupancy import comfort, control_study as cs
from occupancy.room_model import EASE

CAPACITY = {"light": 120e3, "medium": 175e3, "heavy": 270e3}    # air, furniture and mass in one
HALF_BAND = 0.25


@njit(cache=True)
def temperatures(outdoor, gain, conductance, comfort_state, margin, low, high, cool_power, heat_power, capacity, store_s, start):
    """Mean room temperature, cooling and heating (W/m2) and running share of each 15-minute step."""
    n = len(outdoor)
    out = np.zeros((n, 4))
    t, cooling, heating, store = start, False, False, 0.0
    for i in range(n):
        if comfort_state[i]:
            heat_at, cool_at = low[i] + margin[i], high[i] - margin[i]
            if heat_at > cool_at:
                heat_at = cool_at = 0.5 * (low[i] + high[i])
        else:
            heat_at, cool_at = 16.0, 30.0
        for _ in range(15):
            cooling = t > cool_at + (-HALF_BAND if cooling else HALF_BAND)
            heating = (not cooling) and t < heat_at + (HALF_BAND if heating else -HALF_BAND)
            power = heat_power if heating else -cool_power if cooling else 0.0
            into_room = power
            if store_s > 0:
                store += 60.0 * (power - store / store_s)
                into_room = store / store_s
            t += 60.0 / capacity * (gain[i] + conductance[i] * (outdoor[i] - t) + into_room)
            out[i, 0] += t / 15
            out[i, 1] += (cool_power if cooling else 0.0) / 15
            out[i, 2] += (heat_power if heating else 0.0) / 15
            out[i, 3] += (cooling or heating) / 15
    return out


def run(s: cs.Scene, case: str, strategy: cs.Strategy, low: np.ndarray, high: np.ndarray, mass: str, equipment: str) -> pd.DataFrame:
    """One row per scored day: electricity, hours too warm and too cool, person-hours of discomfort."""
    state = cs.decide(s, strategy)
    cool, heat = s.limits
    r = temperatures(s.drivers.outdoor, s.drivers.solar + s.drivers.internal, s.room.h_opaque + s.room.h_window + s.drivers.h_air,
                     state != 0, np.where(state == EASE, 0.0, cs.MARGIN) * (state != 0), low, high, cool, heat, CAPACITY[mass],
                     7200.0 if equipment == "slow" else 0.0, 25.0)
    moved = 0.02 if equipment == "slow" else 0.124            # pump or fan, W per W at full power
    watts = r[:, 1] / 4.0 + r[:, 2] / 3.5 + moved * max(cool, heat) * r[:, 3]
    k = s.scored & s.present
    pmv, ppd = np.zeros(len(state)), np.zeros(len(state))
    if k.any():
        pmv[k], ppd[k] = comfort.pmv_ppd(cs.person(s.building_id, case, s.drivers.outdoor[k], r[k, 0], s.moisture[k]), "ISO7730_PMV")
    people = np.where(np.isnan(s.count), 1.0, s.people)
    d = pd.DataFrame({"electric_kwh": watts * s.room.area_m2 / 4000, "warm_h": 0.25 * (pmv > 0.5), "cool_h": 0.25 * (pmv < -0.5),
                      "discomfort_h": 0.25 * people * ppd / 100, "occupied_h": 0.25 * k})
    return d[s.scored].groupby(np.asarray(s.days)[s.scored]).sum()


def ranking(scenes: list[cs.Scene], case: str, mass: str, equipment: str) -> pd.DataFrame:
    """Totals per strategy over all scenes."""
    rows: dict[str, pd.Series] = {}
    for s in scenes:
        low, high = cs.allowed(s, case)
        for st in cs.strategies(s.building_id):
            total = run(s, case, st, low, high, mass, equipment).sum()
            rows[st.name] = rows[st.name] + total if st.name in rows else total
    d = pd.DataFrame(rows).T
    return d.assign(violation_h=d["warm_h"] + d["cool_h"])


def agreement(a: pd.Series, b: pd.Series, tolerance: float) -> dict[str, object]:
    """Pairs of strategies that two models put in the opposite order, ignoring pairs that either model
    separates by no more than the tolerance (a share of the larger value)."""
    names, reversed_, compared = list(a.index), [], 0
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            da, db = a[x] - a[y], b[x] - b[y]
            if abs(da) <= tolerance * max(a[x], a[y]) or abs(db) <= tolerance * max(b[x], b[y]):
                continue
            compared += 1
            if da * db < 0:
                reversed_.append([x, y])
    return {"kendall_tau": float(a.corr(b.reindex(a.index), method="kendall")), "pairs_compared": compared, "reversed": reversed_}

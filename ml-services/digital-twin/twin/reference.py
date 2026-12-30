"""Scenario accuracy on a simulated reference building with known physics (validation SIMULATED_REFERENCE).

Why. No building in the datasets ever had a controlled intervention, so how well the twin answers "what if" cannot
be measured on real data. Here the truth is known: a small simulated building is run twice from the same state, with
and without an action, and the twin, fitted only on that building's noisy sensor data, must predict the difference.

The reference building is deliberately richer than the twin's model: three zones with three heat stores each (air,
inner mass, outer wall), wind-driven infiltration, orientation-dependent sun, internal gains the twin never sees, a
non-linear valve whose heat depends on the room temperature, supply water from a heat pump, and a PI controller with a
deadband and a slow actuator. All constants are plausible values chosen by hand before any result was seen; none is
taken from, or fitted to, a real building.

The twin is fitted with the real recipe (training.fit_zone, control_training.fit_zone and fit_power, protocol m2.1) on
the first part, selected on the second, and scored on the third, which it has never seen.

What the result says: how well this modelling method answers what-if questions in a building whose behaviour it only
approximates. What it does not say: how accurate the twins of DFAB, SolAce or UMAR are. No database access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from twin import control, control_training, rc, training
from twin.data import RUNNING_MEAN_STEPS, Loaded
from twin.scenario_kpis import NEAR_ZERO_BASELINE_KWH
from twin.scenario_timeline import Timeline, simulate_timeline

SEED = 20261230
DAYS = {"warm-up": 6, "train": 90, "validation": 30, "scored": 40}
SUBSTEPS = 3                                    # 5-minute physics inside a 15-minute step
HORIZON = 16                                    # 4 h
START_EVERY = 77                                # steps between scored starts: a different time of day each time
# zones: three rooms of different size and orientation
AIR_KWH_K = np.array([0.5, 0.8, 0.6])
MASS_KWH_K = np.array([7.0, 11.0, 8.0])
WALL_KWH_K = np.array([4.0, 6.0, 5.0])
WINDOW_KW_K = np.array([0.030, 0.045, 0.035])
AIR_MASS_KW_K = np.array([0.45, 0.70, 0.50])
AIR_WALL_KW_K = np.array([0.20, 0.30, 0.25])
WALL_OUT_KW_K = np.array([0.050, 0.070, 0.060])
LEAK_KW_K = np.array([0.008, 0.012, 0.010])       # times (1 + 0.25 wind)
SUN_M2 = np.array([1.6, 2.4, 1.8])
SUN_PEAK_H = np.array([10.0, 13.0, 16.0])
GAIN_KW = np.array([0.25, 0.45, 0.30])
EMITTER_KW_K = np.array([0.16, 0.24, 0.18])
TO_AIR = 0.35                                   # share of the HVAC heat into the air, the rest into the mass
SUPPLY_HEATING, SUPPLY_COOLING, COOLING_ABOVE = 34.0, 17.0, 14.0
KP, KI, DEADBAND, ACTUATOR = 0.5, 0.08, 0.2, 0.4

CANDIDATES: dict[str, dict[str, Any]] = {
    "setpoint_minus_2k": {"sp": -2.0}, "setpoint_minus_1k": {"sp": -1.0}, "setpoint_plus_1k": {"sp": 1.0},
    "setpoint_plus_2k": {"sp": 2.0}, "reduce_half_30min": {"keep": 0.5, "steps": 2},
    "off_60min": {"keep": 0.0, "steps": 4}, "off_120min": {"keep": 0.0, "steps": 8}}


@dataclass
class State:
    air: np.ndarray
    mass: np.ndarray
    wall: np.ndarray
    integral: np.ndarray
    valve: np.ndarray

    def copy(self) -> State:
        return State(*(x.copy() for x in (self.air, self.mass, self.wall, self.integral, self.valve)))


@dataclass
class Weather:
    outdoor: np.ndarray
    solar: np.ndarray                 # W/m2
    wind: np.ndarray
    slow_mean: np.ndarray             # 48-h mean: the plant's switch between heating and cooling
    hour: np.ndarray
    gains: np.ndarray                 # [n, zones] kW, unknown to the twin


def weather(n: int, rng: np.random.Generator) -> Weather:
    day, hour = np.arange(n) / 96, (np.arange(n) % 96) / 4
    drift = pd.Series(rng.normal(0, 1, n)).ewm(halflife=96).mean().to_numpy() * 12
    outdoor = 13 + 11 * np.sin(2 * np.pi * day / 55) + 4.5 * np.sin(2 * np.pi * (hour - 9) / 24) + drift
    cloud = np.clip(0.55 + pd.Series(rng.normal(0, 1, n)).ewm(halflife=24).mean().to_numpy() * 2.5, 0.1, 1.0)
    solar = np.clip(820 * np.sin(np.pi * (hour - 6) / 12), 0, None) * cloud
    wind = np.clip(2.5 + pd.Series(rng.normal(0, 1, n)).ewm(halflife=12).mean().to_numpy() * 6, 0, None)
    people = ((hour >= 8) & (hour < 18) & (day.astype(int) % 7 < 5)).astype(float)
    level = np.repeat(rng.uniform(0.2, 1.6, (n // 4 + 1, 3)), 4, axis=0)[:n]
    slow = pd.Series(outdoor).rolling(192, min_periods=1).mean().to_numpy()
    return Weather(outdoor, solar, wind, slow, hour, GAIN_KW * (0.15 + people[:, None] * level))


def setpoints(n: int, rng: np.random.Generator) -> np.ndarray:
    """Day and night setpoints, plus a level people change every few days: [n, zones]."""
    hour = (np.arange(n) % 96) / 4
    out = np.empty((n, 3))
    for z in range(3):
        level, k = np.zeros(n), 0
        while k < n:
            step = int(rng.integers(24, 400))
            level[k:k + step] = rng.choice([-1.5, -1.0, 0.0, 0.0, 0.5, 1.0, 1.5])
            k += step
        out[:, z] = np.where((hour >= 6) & (hour < 20), 22.0, 20.5) + level
    return out


def advance(s: State, w: Weather, k: int, setpoint: np.ndarray, keep: float) -> float:
    """One 15-minute step of the true building; returns the mean HVAC heat (kW, heating positive)."""
    heating = w.slow_mean[k] < COOLING_ABOVE
    sign, supply = (1.0, SUPPLY_HEATING) if heating else (-1.0, SUPPLY_COOLING)
    error = sign * (setpoint - s.air)
    error = np.sign(error) * np.clip(np.abs(error) - DEADBAND, 0, None)
    command = np.clip(KP * error + KI * s.integral, 0, 1)
    s.integral = np.clip(s.integral + np.where((command < 1) | (error < 0), error * 0.25, 0.0), 0.0, 1 / KI)
    s.valve = s.valve + ACTUATOR * (command - s.valve)
    sun = SUN_M2 * w.solar[k] / 1000 * np.clip(np.cos(np.pi * (w.hour[k] - SUN_PEAK_H) / 14), 0.15, None)
    dt, total = 0.25 / SUBSTEPS, 0.0
    for _ in range(SUBSTEPS):
        heat = keep * EMITTER_KW_K * s.valve ** 0.8 * (supply - s.air)
        heat = np.clip(heat, 0, None) if heating else np.clip(heat, None, 0)
        to_mass, to_wall = AIR_MASS_KW_K * (s.mass - s.air), AIR_WALL_KW_K * (s.wall - s.air)
        out = (WINDOW_KW_K + LEAK_KW_K * (1 + 0.25 * w.wind[k])) * (w.outdoor[k] - s.air)
        air = s.air + dt * (to_mass + to_wall + out + 0.4 * sun + w.gains[k] + TO_AIR * heat) / AIR_KWH_K
        s.mass = s.mass + dt * (-to_mass + 0.6 * sun + (1 - TO_AIR) * heat) / MASS_KWH_K
        s.wall = s.wall + dt * (-to_wall + WALL_OUT_KW_K * (w.outdoor[k] - s.wall)) / WALL_KWH_K
        s.air = air
        total += float(heat.sum()) / SUBSTEPS
    return total


def operate(w: Weather, sp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[State]]:
    """The building's normal operation: air temperature at each step's start, delivered valve, HVAC heat, states."""
    n = len(sp)
    s = State(np.full(3, 21.0), np.full(3, 21.0), np.full(3, 16.0), np.zeros(3), np.zeros(3))
    T, u, P, states = np.empty((n, 3)), np.empty((n, 3)), np.empty(n), []
    for k in range(n):
        T[k] = s.air
        states.append(s.copy())
        P[k] = advance(s, w, k, sp[k], 1.0)
        u[k] = s.valve
    return T, u, P, states


def truth(w: Weather, sp: np.ndarray, state: State, start: int, action: dict[str, Any] | None) -> tuple[np.ndarray, float]:
    """True air temperatures [H, zones] and thermal energy (kWh) from a state, with or without an action."""
    s, T, P = state.copy(), np.empty((HORIZON, 3)), np.empty(HORIZON)
    a = action or {}
    for h in range(HORIZON):
        active = h < a.get("steps", HORIZON)
        P[h] = advance(s, w, start + h, sp[start + h] + (a.get("sp", 0.0) if active else 0.0),
                       a.get("keep", 1.0) if active else 1.0)
        T[h] = s.air
    return T, float(control.thermal_energy_kwh(P[None])[0])


def sensors(w: Weather, sp: np.ndarray, T: np.ndarray, u: np.ndarray, P: np.ndarray, rng: np.random.Generator) -> Loaded:
    """What the twin gets to see: noisy, rounded sensor data in the loader's own form."""
    n = len(sp)
    grid = pd.date_range("2020-01-01", periods=n, freq="15min", tz="UTC")
    frame = pd.DataFrame({"To": w.outdoor + rng.normal(0, 0.2, n), "I": np.clip(w.solar + rng.normal(0, 8, n), 0, None),
                          "hvac_power": P + rng.normal(0, 0.05, n)}, index=grid)
    frame["Trm"] = frame["To"].rolling(RUNNING_MEAN_STEPS, min_periods=RUNNING_MEAN_STEPS // 2).mean()
    zones = {}
    for z in range(3):
        t = np.round(T[:, z] + rng.normal(0, 0.05, n), 1)
        zones[f"ref-{z + 1}"] = pd.DataFrame({"T": t, "sp": sp[:, z], "Tmeas": t,
                                              "u": np.clip(np.round(u[:, z], 2), 0, 1)}, index=grid)
    return Loaded(grid, frame, zones, pd.DataFrame())


def fit(loaded: Loaded, train: np.ndarray, val: np.ndarray) -> tuple[dict, dict, dict, dict]:
    """The real recipe: thermal model, controller and power model."""
    frames = {z: rc.zone_frame(loaded.weather, f) for z, f in loaded.zones.items()}
    thermal = {z: training.fit_zone(f, "mixed", train, val, list(rc.STRUCTURES)) for z, f in frames.items()}
    ctrl = {z: control_training.fit_zone(f, train, val, thermal[z], list(control.STRUCTURES), "m2.1") for z, f in frames.items()}
    power = control_training.fit_power(loaded, train, val, {"zones": thermal}, "m2.1")
    return frames, thermal, ctrl, power


def twin_answers(frames: dict, thermal: dict, ctrl: dict, power: dict, rows: np.ndarray,
                 starts: np.ndarray) -> tuple[np.ndarray, dict[str | None, tuple[np.ndarray, np.ndarray]]]:
    """Per action (None: baseline): predicted temperatures [S, H, zones] and energy [S], with the engine's simulator."""
    runs = {z: control.runs(f, rows, HORIZON, 1, "mixed") for z, f in frames.items()}
    common = np.array(sorted(set(starts.tolist()).intersection(*(r.seg.starts.tolist() for r in runs.values()))), dtype=int)
    runs = {z: control.subset(r, np.isin(r.seg.starts, common)) for z, r in runs.items()}
    S, out = len(common), {}
    for name in (None, *CANDIDATES):
        a = CANDIDATES.get(name, {}) if name else {}
        active = np.arange(HORIZON) < a.get("steps", HORIZON)
        keep = a.get("keep", 1.0)
        shape = lambda x: np.repeat(x[None], S, axis=0)
        timeline = Timeline(sp_delta=shape(np.where(active, a.get("sp", 0.0), 0.0)),
                            u_scale=shape(np.where(active, keep, 1.0)) if keep > 0 else np.ones((S, HORIZON)),
                            valve_off=shape(active & (keep == 0.0)))
        Ts, qs = [], []
        for z in frames:
            tp, cp = thermal[z], ctrl[z]
            r = simulate_timeline(tp["structure"], tp["params"], "mixed", cp["controller"], runs[z], timeline,
                                  controller_structure=cp["structure"])
            Ts.append(r.T)
            qs.append(r.u * (tp["params"]["c"] + tp["params"]["d"] * runs[z].seg.Trm))
        q = np.stack(qs, axis=-1)
        fit_ = power["fits"][power["structure"]]
        P = control.predict_power(fit_, q.reshape(-1, len(frames)), power["structure"]).reshape(S, HORIZON)
        out[name] = (np.stack(Ts, axis=-1), control.thermal_energy_kwh(P))
    return common, out


def _rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def score(true: dict, twin: dict) -> dict[str, Any]:
    """Errors of the predicted change, next to assuming that no action changes anything."""
    T0, E0 = true[None]
    P0, F0 = twin[None]
    dE = np.stack([true[c][1] - E0 for c in CANDIDATES])                    # [candidates, starts]
    dF = np.stack([twin[c][1] - F0 for c in CANDIDATES])
    end = lambda a, b: (a[:, -1] - b[:, -1])
    actions = {}
    for i, c in enumerate(CANDIDATES):
        dT, dU = end(true[c][0], T0), end(twin[c][0], P0)
        clear = np.abs(dE[i]) >= NEAR_ZERO_BASELINE_KWH
        actions[c] = {"true_energy_change_kwh": float(dE[i].mean()), "twin_energy_change_kwh": float(dF[i].mean()),
                      "energy_change_rmse_kwh": _rmse(dF[i] - dE[i]), "energy_change_rmse_if_no_effect_kwh": _rmse(dE[i]),
                      "energy_direction_right_share": float(np.mean(np.sign(dF[i][clear]) == np.sign(dE[i][clear]))) if clear.any() else None,
                      "energy_direction_cases": int(clear.sum()),
                      "true_final_temperature_change_k": float(dT.mean()), "twin_final_temperature_change_k": float(dU.mean()),
                      "final_temperature_change_rmse_k": _rmse(dU - dT), "final_temperature_change_rmse_if_no_effect_k": _rmse(dT)}
    pairs = right = 0
    for i in range(len(CANDIDATES)):
        for j in range(i):
            clear = np.abs(dE[i] - dE[j]) >= NEAR_ZERO_BASELINE_KWH
            pairs += int(clear.sum())
            right += int((np.sign(dF[i] - dF[j]) == np.sign(dE[i] - dE[j]))[clear].sum())
    best, chosen = dE.min(axis=0), dE[dF.argmin(axis=0), np.arange(dE.shape[1])]
    return {"starts": int(dE.shape[1]), "scenarios": int(dE.size),
            "baseline_temperature_rmse_k": _rmse(P0 - T0), "baseline_energy_rmse_kwh": _rmse(F0 - E0),
            "baseline_energy_mean_kwh": float(E0.mean()),
            "energy_change_rmse_kwh": _rmse(dF - dE), "energy_change_rmse_if_no_effect_kwh": _rmse(dE),
            "ranking": {"pairs": pairs, "right_share": right / pairs if pairs else None,
                        "saving_of_best_action_kwh": float(-best.mean()), "saving_of_twins_choice_kwh": float(-chosen.mean())},
            "actions": actions}


def run(seed: int = SEED, days: dict[str, int] | None = None, progress=None) -> dict[str, Any]:
    days = days or DAYS
    report = progress or (lambda f, m: None)
    rng = np.random.default_rng(seed)
    bounds = np.cumsum([0, *(96 * d for d in days.values())])
    n = int(bounds[-1])
    w, sp = weather(n, rng), setpoints(n, rng)
    T, u, P, states = operate(w, sp)
    report(0.2, "reference building simulated")
    loaded = sensors(w, sp, T, u, P, rng)
    part = {name: (np.arange(n) >= a) & (np.arange(n) < b) for name, a, b in zip(days, bounds, bounds[1:])}
    frames, thermal, ctrl, power = fit(loaded, part["train"], part["validation"])
    report(0.8, "twin fitted")
    starts, twin = twin_answers(frames, thermal, ctrl, power, part["scored"], np.arange(bounds[3], n - HORIZON, START_EVERY))
    true = {}
    for name in (None, *CANDIDATES):
        pairs = [truth(w, sp, states[s], s, CANDIDATES[name] if name else None) for s in starts]
        true[name] = (np.stack([p[0] for p in pairs]), np.array([p[1] for p in pairs]))
    return {**score(true, twin), "horizon_h": HORIZON / 4, "seed": seed, "days": days,
            "structures": {z: f"{thermal[z]['structure']} + {ctrl[z]['structure']}" for z in frames},
            "note": "simulated reference building with known physics: scores the method, not the twin of a real building"}

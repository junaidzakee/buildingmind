"""Zone valve controllers, the closed loop with the frozen RC thermal model, and the building HVAC
power model (milestone 2 of S4).

Controller (one per zone; 15-min step, DT_H = 0.25 h). Mode m = +1 heating, -1 cooling: from the
frozen thermal model's switch-over for mixed valves (heating while the 24-h outdoor running mean is
below -c/d), fixed for heating-only or cooling-only valves.
    e[k] = m (sp[k] - T[k])                 control error, positive when the zone needs the valve
    v[k] = u0 + kp e[k] + ki I[k]           unsaturated command
    u[k] = clip(v[k], 0, 1)                 valve opening
    I[k+1] = I[k] + e[k] DT_H               only while unsaturated, or when e drives v back into range
                                            (conditional integration: no windup); |ki I| <= 1; I = 0
                                            after a mode change
Structures: 'p' (ki = 0, bias u0 fitted) and 'pi' (u0 = 0: the integral carries any constant offset;
with both, u0 and the integral state are not identifiable apart, found on synthetic data). Bounds kp in [0, 5] 1/K, ki in [0, 2] 1/(K h), u0 in [0, 1]: the
gain sign is fixed by the physics (a colder room in heating opens the valve), so a gain on its lower
bound means the data do not show the controller, and the model is implausible.

A variant 'constant reference' replaces the measured setpoint by one fitted constant (`ref`). It is
the setpoint-free comparison: if a measured setpoint drives the valve, the setpoint variant must
predict the valve better where the setpoint departs from its usual value. That is empirical
consistency, never confirmation of what the setpoint means.

The integral state at a run's start is read from the measured valve opening at the start (the
controller's state, as the measured air temperature is the zone's); see integral_start.

Fitting (train rows only): valve replay error of 24-h runs every 6 h, driven by the measured air
temperature (not the simulated one), from a screened grid of starting points.

Closed loop: the frozen thermal model and the controller simulated together from the same start
state (measured temperature, mass and integral warm-ups) and with the same weather, setpoint and
internal-gain term as the open-loop run with the measured valve. Only the valve differs.

HVAC power (buildings with a meter only, DFAB): P[k] = sum_z C_z q_z[k] / DT_H + p0, with q_z the
frozen thermal model's valve heat (K per step into its node) and C_z >= 0 an effective heat capacity
(kWh/K) of that node. 'pooled' uses one C for all zones, 'per_zone' one per zone. The result is
thermal power (HVAC_THERMAL): never converted to electricity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import least_squares, lsq_linear

from twin import rc

DT_H = rc.DT_H
STRUCTURES = ("p", "pi")
BOUNDS = {"kp": (0.0, 5.0), "ki": (0.0, 2.0), "u0": (0.0, 1.0), "ref": (10.0, 30.0)}
GRID = [{"kp": kp, "ki": ki, "u0": u0} for kp in (0.1, 0.5, 2.0) for ki in (0.0, 0.05, 0.5) for u0 in (0.05, 0.5)
        if not (ki > 0 and u0 != 0.05)]
REFINE_STARTS = 3
GAIN_MIN = 1e-3                     # kp (or ki) below this: no feedback visible in the data
SETPOINT_DEPARTURE_K = 1.0          # setpoint this far from its training median: an informative step
MIN_DEPARTURE_STEPS = 96            # one day of departure steps needed for a setpoint verdict
EVIDENCE_MARGIN = 0.02


def names(structure: str, variant: str) -> list[str]:
    out = ["kp", "ki"] if structure == "pi" else ["kp", "u0"]
    return out + (["ref"] if variant == "constant_ref" else [])


def full(structure: str, x: np.ndarray, free: list[str]) -> dict[str, float]:
    p = {"kp": 0.0, "ki": 0.0, "u0": 0.0}
    p.update({n: float(v) for n, v in zip(free, x)})
    return p


@dataclass
class Runs:
    """Thermal-model runs (rc.Segments) with what the controller needs: setpoint over the run and the
    warm-up, and the measured air temperature at each run step (for replay)."""
    seg: rc.Segments
    sp: np.ndarray       # [S, H]
    spw: np.ndarray      # [S, WARMUP]
    Tr: np.ndarray       # [S, H] measured T at step k (gaps up to 2 h carried)

    def __len__(self) -> int:
        return len(self.seg)


def subset(runs: Runs, keep: np.ndarray) -> Runs:
    s = runs.seg
    seg = rc.Segments(s.starts[keep], s.T0[keep], s.Tw[keep], s.uw[keep], s.Trmw[keep], s.To[keep], s.I[keep],
                      s.u[keep], s.Trm[keep], s.Y[keep])
    return Runs(seg, runs.sp[keep], runs.spw[keep], runs.Tr[keep])


def runs(frame: pd.DataFrame, rows: np.ndarray, H: int, stride: int, kind: str) -> Runs:
    """rc.segments, restricted to runs whose setpoint is complete over the run and the warm-up and
    whose measured air temperature is available at every run step (gaps up to 2 h carried).
    The warm-up setpoint was needed by an earlier integral warm-up (replaced by integral_start before
    any real-data run); the requirement is kept because the scored milestone-2 results used it."""
    seg = rc.segments(frame, rows, H, stride, kind)
    sp = frame["sp"].to_numpy(float)
    tff = frame["Tff"].to_numpy(float)
    W = rc.WARMUP
    if len(seg) == 0:
        return Runs(seg, np.empty((0, H)), np.empty((0, W)), np.empty((0, H)))
    run_sp = sliding_window_view(sp, H)[seg.starts]
    warm_sp = sliding_window_view(sp, W)[seg.starts - W]
    run_T = sliding_window_view(tff, H)[seg.starts]
    keep = np.isfinite(run_sp).all(axis=1) & np.isfinite(warm_sp).all(axis=1) & np.isfinite(run_T).all(axis=1)
    return subset(Runs(seg, run_sp, warm_sp, run_T), keep)


def switch_over(kind: str, thermal: dict[str, float]) -> float | None:
    if kind == "mixed" and thermal["d"] < 0:
        return -thermal["c"] / thermal["d"]
    return None


def mode(kind: str, thermal: dict[str, float], Trm: np.ndarray) -> np.ndarray:
    if kind == "heating":
        return np.ones_like(Trm)
    if kind == "cooling":
        return -np.ones_like(Trm)
    return np.where(Trm < switch_over(kind, thermal), 1.0, -1.0)


def step(ctrl: dict[str, float], m: np.ndarray, prev_m: np.ndarray, sp: np.ndarray, T: np.ndarray,
         I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One controller step for all runs: valve opening and the next integral state."""
    I = np.where(m != prev_m, 0.0, I)
    e = m * (sp - T)
    v = ctrl["u0"] + ctrl["kp"] * e + ctrl["ki"] * I
    u = np.clip(v, 0.0, 1.0)
    if ctrl["ki"] > 0:
        integrate = ((v > 0) & (v < 1)) | ((v >= 1) & (e < 0)) | ((v <= 0) & (e > 0))
        I = np.where(integrate, I + e * DT_H, I)
        I = np.clip(I, -1.0 / ctrl["ki"], 1.0 / ctrl["ki"])
    return u, I


def _setpoints(ctrl: dict[str, float], r: Runs) -> tuple[np.ndarray, np.ndarray]:
    if "ref" in ctrl:
        return np.full_like(r.sp, ctrl["ref"]), np.full_like(r.spw, ctrl["ref"])
    return r.sp, r.spw


def integral_start(ctrl: dict[str, float], kind: str, thermal: dict[str, float], r: Runs,
                   sp_now: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integral state and mode at each run's start, read from the measured valve at that moment:
    u_start = u0 + kp e0 + ki I0 (clipped to the valve range). A pure integrator never forgets, so
    starting it at zero some hours earlier leaves a lasting offset (found on synthetic data); the
    measured valve at the start is the controller's state, as the measured air temperature is the
    zone's. Only data at the start are used."""
    m0 = mode(kind, thermal, r.seg.Trm[:, 0]) if len(r) else np.zeros(0)
    if ctrl["ki"] <= 0 or not len(r):
        return np.zeros(len(r)), m0
    e0 = m0 * (sp_now - r.Tr[:, 0])
    I0 = (r.seg.u[:, 0] - ctrl["u0"] - ctrl["kp"] * e0) / ctrl["ki"]
    return np.clip(I0, -1.0 / ctrl["ki"], 1.0 / ctrl["ki"]), m0


def replay(ctrl: dict[str, float], kind: str, thermal: dict[str, float], r: Runs) -> np.ndarray:
    """Valve predicted from the measured air temperature and setpoint [S, H] (no thermal model)."""
    sp, spw = _setpoints(ctrl, r)
    I, prev = integral_start(ctrl, kind, thermal, r, sp[:, 0])
    m = mode(kind, thermal, r.seg.Trm)
    out = np.empty_like(sp)
    for k in range(sp.shape[1]):
        out[:, k], I = step(ctrl, m[:, k], prev, sp[:, k], r.Tr[:, k], I)
        prev = m[:, k]
    return out


def closed_loop(structure: str, thermal: dict[str, float], kind: str, ctrl: dict[str, float] | None, r: Runs,
                sp_delta: float | np.ndarray = 0.0, u_scale: float = 1.0, valve_off: bool = False,
                measured_valve: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Simulated air temperature and valve [S, H]. The start state (air temperature, mass warm-up,
    integral warm-up), weather, setpoint and the internal-gain term are those of the open-loop run;
    `measured_valve=True` reproduces rc.simulate exactly. sp_delta (K, scalar or one per run), u_scale
    and valve_off are what-if interventions (extrapolations: the data hold no such interventions)."""
    seg = r.seg
    S, H = seg.To.shape
    p = thermal
    T = seg.T0.astype(float).copy()
    Tm = rc.mass_start(p, seg) if structure == "2r2c" else None
    if not measured_valve:
        sp, spw = _setpoints(ctrl, r)
        I, prev = integral_start(ctrl, kind, p, r, sp[:, 0])        # state from the unchanged start
        sp = sp + np.reshape(np.asarray(sp_delta, dtype=float), (-1, 1))
        m = mode(kind, p, seg.Trm)
    T_out, u_out = np.empty((S, H)), np.empty((S, H))
    for k in range(H):
        if measured_valve:
            u = seg.u[:, k]
        else:
            u, I = step(ctrl, m[:, k], prev, sp[:, k], T, I)
            prev = m[:, k]
            u = np.zeros_like(u) if valve_off else u * u_scale
        q = u * (p["c"] + p["d"] * seg.Trm[:, k])
        if structure == "1r1c":
            T = T + p["a"] * (seg.To[:, k] - T) + p["b"] * seg.I[:, k] + q + p["e"]
        else:
            T_next = T + p["a"] * (seg.To[:, k] - T) + p["f"] * (Tm - T) + p["b"] * seg.I[:, k] + p["e"]
            Tm = Tm + p["g"] * (T - Tm) + q
            T = T_next
        T_out[:, k], u_out[:, k] = T, u
    return T_out, u_out


def fit(structure: str, variant: str, kind: str, thermal: dict[str, float], r: Runs) -> dict[str, Any]:
    """Valve replay fit on training runs. Returns params, training valve RMSE and parameters on a bound."""
    free = names(structure, variant)
    lo = np.array([BOUNDS[n][0] for n in free])
    hi = np.array([BOUNDS[n][1] for n in free])
    target = r.seg.u

    def f(x: np.ndarray) -> np.ndarray:
        return (replay(full(structure, x, free), kind, thermal, r) - target).ravel()

    ref0 = float(np.median(r.sp)) if len(r) else 21.0
    starts = [{**g, "ref": ref0} for g in GRID if structure == "pi" or g["ki"] == 0.0]
    x0s = [np.clip(np.array([s[n] for n in free]), lo + 1e-6, hi - 1e-6) for s in starts]
    costs = [float(np.sum(f(x) ** 2)) for x in x0s]
    best = None
    for i in np.argsort(costs)[:REFINE_STARTS]:
        res = least_squares(f, x0s[i], bounds=(lo, hi), diff_step=1e-3, max_nfev=200)
        if best is None or res.cost < best.cost:
            best = res
    params = full(structure, best.x, free)
    return {"params": params, "train_valve_rmse": float(np.sqrt(2 * best.cost / max(target.size, 1))),
            "at_bounds": [n for n, v, l, h in zip(free, best.x, lo, hi) if min(v - l, h - v) <= 1e-6 * max(1.0, h - l)]}


def closed_loop_matrix(structure: str, thermal: dict[str, float], ctrl: dict[str, float], m: float,
                       Trm: float) -> np.ndarray:
    """Linearised closed loop (unsaturated valve) at a running mean Trm in mode m. State [T, (Tm), (I)]."""
    p = thermal
    gv = p["c"] + p["d"] * Trm
    kp, ki = ctrl["kp"], ctrl["ki"]
    integral = ki > 0
    if structure == "1r1c":
        A = [[1 - p["a"] - gv * kp * m] + ([gv * ki] if integral else [])]
        if integral:
            A.append([-m * DT_H, 1.0])
    else:
        A = [[1 - p["a"] - p["f"], p["f"]] + ([0.0] if integral else []),
             [p["g"] - gv * kp * m, 1 - p["g"]] + ([gv * ki] if integral else [])]
        if integral:
            A.append([-m * DT_H, 0.0, 1.0])
    return np.array(A, dtype=float)


def plausibility(structure: str, kind: str, thermal_structure: str, thermal: dict[str, float],
                 ctrl: dict[str, float], at_bounds: list[str]) -> dict[str, Any]:
    """Checks fixed before fitting: feedback of the right sign is present (gain above GAIN_MIN, not
    on its lower bound), no gain on its upper bound, integral time finite, and the linearised closed
    loop stable in every mode the valve has (heating at Trm 0 degC, cooling at Trm 25 degC)."""
    gain_ok = ctrl["kp"] > GAIN_MIN or (structure == "pi" and ctrl["ki"] > GAIN_MIN)
    upper = [n for n in at_bounds if n in ("kp", "ki") and ctrl[n] >= BOUNDS[n][1] - 1e-6]
    modes = {"mixed": [(1.0, rc.MODE_CHECK_TRM[0]), (-1.0, rc.MODE_CHECK_TRM[1])],
             "heating": [(1.0, rc.MODE_CHECK_TRM[0])], "cooling": [(-1.0, rc.MODE_CHECK_TRM[1])]}[kind]
    radius = {}
    for m, trm in modes:
        lam = np.linalg.eigvals(closed_loop_matrix(thermal_structure, thermal, ctrl, m, trm))
        radius["heating" if m > 0 else "cooling"] = round(float(np.max(np.abs(lam))), 6)
    stable = all(v < 1.0 for v in radius.values())
    out: dict[str, Any] = {"gain_positive": bool(gain_ok), "gains_at_upper_bound": upper,
                           "integral_time_h": round(ctrl["kp"] / ctrl["ki"], 3) if ctrl["ki"] > GAIN_MIN else None,
                           "anti_windup": "conditional integration, |ki I| <= 1, reset on mode change",
                           "closed_loop_spectral_radius": radius, "closed_loop_stable": bool(stable)}
    out["plausible"] = bool(gain_ok and not upper and stable)
    return out


def valve_errors(pred: np.ndarray, actual: np.ndarray, where: np.ndarray | None = None) -> dict[str, float]:
    ok = np.isfinite(pred) & np.isfinite(actual)
    if where is not None:
        ok &= where
    if not ok.any():
        return {"n": 0.0}
    e = pred[ok] - actual[ok]
    return {"n": float(ok.sum()), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2)))}


def saturation(u: np.ndarray) -> dict[str, float]:
    u = u[np.isfinite(u)]
    if not len(u):
        return {}
    return {"closed": float(np.mean(u <= 1e-3)), "open": float(np.mean(u >= 1 - 1e-3))}


def evidence(err_sp: dict[str, float], err_ref: dict[str, float]) -> str:
    """Setpoint evidence from valve replay on setpoint-departure steps (rule fixed before fitting)."""
    if err_sp.get("n", 0) < MIN_DEPARTURE_STEPS or "rmse" not in err_ref:
        return "inconclusive"
    if err_sp["rmse"] < err_ref["rmse"] * (1 - EVIDENCE_MARGIN):
        return "consistent"
    if err_ref["rmse"] < err_sp["rmse"] * (1 - EVIDENCE_MARGIN):
        return "not_consistent"
    return "inconclusive"


# ---------------------------------------------------------------- HVAC thermal power

POWER_STRUCTURES = ("pooled", "per_zone")


def power_design(q: np.ndarray, structure: str) -> np.ndarray:
    """q [n, Z] valve heat (K/step) -> design matrix of P = sum C q / DT + p0."""
    heat = q / DT_H
    cols = heat.sum(axis=1, keepdims=True) if structure == "pooled" else heat
    return np.column_stack([cols, np.ones(len(q))])


def fit_power(q: np.ndarray, P: np.ndarray, structure: str) -> dict[str, Any]:
    X = power_design(q, structure)
    lo = np.r_[np.zeros(X.shape[1] - 1), -np.inf]
    res = lsq_linear(X, P, bounds=(lo, np.full(X.shape[1], np.inf)))
    C = [float(v) for v in res.x[:-1]]
    return {"C_kwh_per_k": C, "p0_kw": float(res.x[-1]),
            "at_zero": [i for i, v in enumerate(C) if v <= 1e-9]}


def predict_power(model: dict[str, Any], q: np.ndarray, structure: str) -> np.ndarray:
    return power_design(q, structure) @ np.array([*model["C_kwh_per_k"], model["p0_kw"]])


def fit_weather_power(X: np.ndarray, P: np.ndarray) -> list[float]:
    coef, *_ = np.linalg.lstsq(np.column_stack([X, np.ones(len(X))]), P, rcond=None)
    return [float(c) for c in coef]


def predict_weather_power(coef: list[float], X: np.ndarray) -> np.ndarray:
    return np.column_stack([X, np.ones(len(X))]) @ np.array(coef)


def power_errors(pred: np.ndarray, P: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(pred) & np.isfinite(P)
    if not ok.any():
        return {"n": 0.0}
    e = pred[ok] - P[ok]
    return {"n": float(ok.sum()), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "bias": float(np.mean(e))}


def thermal_energy_kwh(P: np.ndarray) -> np.ndarray:
    """HVAC_THERMAL energy over each run: heat delivered plus heat removed, sum |P| DT [S, H] -> [S]."""
    return np.abs(P).sum(axis=1) * DT_H

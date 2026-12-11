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

Milestone 2.1 (after the milestone-2 review; the milestone-2 behaviour is unchanged and reproducible):
- Valve lag ('p_lag', 'pi_lag'): the delivered valve follows the controller's command with a first-order
  lag, u[k] = u[k-1] + alpha (clip(v[k], 0, 1) - u[k-1]), alpha in (0, 1], starting from the measured
  valve at the run start (the convention of integral_start and valve persistence). alpha = 1 is the
  instant valve of milestone 2 exactly. The integral's anti-windup acts on the command, as before.
  Interventions scale the delivered heat (HVAC_REDUCE: u_scale x valve; HVAC_OFF: no heat); the valve
  state itself keeps following the controller.
- Power 'split': P = C_heat H_heat + C_cool H_cool with H_heat (H_cool) the summed valve heat of zones
  heating (cooling), per hour, and no constant offset: with every valve closed the model gives 0 kW,
  as the meter does (0.03 kW mean, median 0, on training and validation; milestone-2 review).

Remediation R2 (protocol m2.2, research doc 13.10): a controller with `meter_mode` = 1 takes its mode
from the building meter instead of the switch-over. At a run's start t the meter mode is the sign of the
mean signed meter power over the 96 steps strictly before t, if it is clear (at least 48 steps present,
|mean| >= 0.1 kW, the dominant direction >= 80 % of the summed |P|), and is held over the run; otherwise
(ambiguous: near zero, conflicting or missing) the switch-over mode is used per step, as before. Mixed
valves only. The frozen thermal model (valve heat c + d Trm) is not changed. Controllers without the flag
behave exactly as before.

Remediation R3 (research doc 13.11): a controller with `closure_gate` = 1 (candidate A) or 2 (candidate
B) is an unfitted M2.1 controller whose valve is held at zero over a run when the zone valve was closed
over the whole previous 24 h (A), and the building meter was also quiet (B). The gate reads only data
before the run start, from the frame columns 'Gv' and 'Gm'. It is for historical forecasting only:
closed_loop refuses a gated controller in any what-if run. It is a forecasting heuristic, not a
plant-availability model.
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
LAG_STRUCTURES = ("p_lag", "pi_lag")             # milestone 2.1
BOUNDS = {"kp": (0.0, 5.0), "ki": (0.0, 2.0), "u0": (0.0, 1.0), "ref": (10.0, 30.0),
          "alpha": (0.005, 1.0)}                 # alpha 0.005: valve time constant ~50 h; 1: instant valve
ALPHA_STARTS = (0.03, 0.3, 1.0)
GRID = [{"kp": kp, "ki": ki, "u0": u0} for kp in (0.1, 0.5, 2.0) for ki in (0.0, 0.05, 0.5) for u0 in (0.05, 0.5)
        if not (ki > 0 and u0 != 0.05)]
REFINE_STARTS = 3
GAIN_MIN = 1e-3                     # kp (or ki) below this: no feedback visible in the data
SETPOINT_DEPARTURE_K = 1.0          # setpoint this far from its training median: an informative step
MIN_DEPARTURE_STEPS = 96            # one day of departure steps needed for a setpoint verdict
EVIDENCE_MARGIN = 0.02
METER_MODE_WINDOW = 96              # R2: steps strictly before the run start (24 h)
METER_MODE_MIN_STEPS = 48
METER_MODE_MIN_KW = 0.1
METER_MODE_DOMINANCE = 0.8
GATE_WINDOW = 96                    # R3 closure gate (research doc 13.11): steps strictly before the run start
GATE_CLOSED = 0.01                  # valve readings below this count as closed (evaluation.CLOSED)
GATE_CANDIDATES = {1.0: "A", 2.0: "B"}   # controller flag 'closure_gate': A valve history; B valve history and quiet meter


def base(structure: str) -> str:
    """Controller law without the valve lag: 'p' or 'pi'."""
    return structure.removesuffix("_lag")


def has_lag(structure: str) -> bool:
    return structure.endswith("_lag")


def names(structure: str, variant: str) -> list[str]:
    out = ["kp", "ki"] if base(structure) == "pi" else ["kp", "u0"]
    if has_lag(structure):
        out.append("alpha")
    return out + (["ref"] if variant == "constant_ref" else [])


def lagged(ctrl: dict[str, float], command: np.ndarray, u_prev: np.ndarray) -> np.ndarray:
    """Delivered valve after the first-order lag; the command itself when alpha is 1 or absent."""
    alpha = ctrl.get("alpha", 1.0)
    return command if alpha >= 1.0 else u_prev + alpha * (command - u_prev)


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
    mm: np.ndarray | None = None   # [S] R2 meter mode at the start (+1, -1; 0 ambiguous); None: no meter
    vc: np.ndarray | None = None   # [S] R3: zone valve closed over the whole previous 24 h (complete history)
    mq: np.ndarray | None = None   # [S] R3: building meter quiet over the previous 24 h

    def __len__(self) -> int:
        return len(self.seg)


def subset(runs: Runs, keep: np.ndarray) -> Runs:
    s = runs.seg
    seg = rc.Segments(s.starts[keep], s.T0[keep], s.Tw[keep], s.uw[keep], s.Trmw[keep], s.To[keep], s.I[keep],
                      s.u[keep], s.Trm[keep], s.Y[keep])
    pick = lambda a: None if a is None else a[keep]
    return Runs(seg, runs.sp[keep], runs.spw[keep], runs.Tr[keep], pick(runs.mm), pick(runs.vc), pick(runs.mq))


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
    col = lambda c, t: frame[c].to_numpy(t)[seg.starts] if c in frame else None
    return subset(Runs(seg, run_sp, warm_sp, run_T, col("Mm", float), col("Gv", bool), col("Gm", bool)), keep)


def meter_mode(net: np.ndarray) -> np.ndarray:
    """R2 meter mode at each step t from the signed meter over the METER_MODE_WINDOW steps strictly
    before t: +1 heating, -1 cooling, 0 ambiguous (too few steps, |mean| below METER_MODE_MIN_KW, or the
    dominant direction below METER_MODE_DOMINANCE of the summed |P|). Uses nothing at or after t."""
    x = pd.Series(np.asarray(net, dtype=float))
    W = METER_MODE_WINDOW
    roll = lambda s: s.rolling(W, min_periods=1).sum().shift(1).to_numpy()
    n = roll(x.notna().astype(float))
    pos, neg = roll(x.clip(lower=0).fillna(0.0)), roll((-x.clip(upper=0)).fillna(0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (pos - neg) / n
        dom = np.maximum(pos, neg) / (pos + neg)
    clear = (n >= METER_MODE_MIN_STEPS) & (np.abs(mean) >= METER_MODE_MIN_KW) & (dom >= METER_MODE_DOMINANCE)
    return np.where(clear, np.sign(mean), 0.0)


def valve_closed_history(u: np.ndarray) -> np.ndarray:
    """R3 condition VC at each step t: all GATE_WINDOW valve readings strictly before t are present and
    below GATE_CLOSED. Incomplete history (missing readings, or fewer than GATE_WINDOW earlier steps):
    False. Uses nothing at or after t."""
    x = pd.Series(np.asarray(u, dtype=float))
    W = GATE_WINDOW
    n = x.notna().astype(float).rolling(W, min_periods=W).sum().shift(1).to_numpy()
    hi = x.rolling(W, min_periods=1).max().shift(1).to_numpy()
    with np.errstate(invalid="ignore"):
        return (n == W) & (hi < GATE_CLOSED)


def valve_history_complete(u: np.ndarray) -> np.ndarray:
    """All GATE_WINDOW readings strictly before t are present (for reporting missing history)."""
    x = pd.Series(np.asarray(u, dtype=float))
    n = x.notna().astype(float).rolling(GATE_WINDOW, min_periods=GATE_WINDOW).sum().shift(1).to_numpy()
    return n == GATE_WINDOW


def meter_quiet(net: np.ndarray | None, size: int) -> np.ndarray:
    """R3 condition MQ at each step t: at least METER_MODE_MIN_STEPS meter readings in the GATE_WINDOW
    steps strictly before t and |mean| below METER_MODE_MIN_KW (R2 constants). No meter or too few
    readings: False. Uses nothing at or after t."""
    if net is None:
        return np.zeros(size, bool)
    x = pd.Series(np.asarray(net, dtype=float))
    W = GATE_WINDOW
    n = x.notna().astype(float).rolling(W, min_periods=1).sum().shift(1).to_numpy()
    s = x.fillna(0.0).rolling(W, min_periods=1).sum().shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return (n >= METER_MODE_MIN_STEPS) & (np.abs(s / n) < METER_MODE_MIN_KW)


def gated(ctrl: dict[str, float] | None, r: Runs) -> np.ndarray | None:
    """Runs [S] whose valve an R3 gated controller holds at zero; None for any other controller."""
    flag = (ctrl or {}).get("closure_gate")
    if not flag:
        return None
    if flag not in GATE_CANDIDATES:
        raise ValueError(f"unknown closure gate {flag}")
    if r.vc is None or (flag == 2.0 and r.mq is None):
        raise ValueError("a gated controller needs the gate history columns 'Gv' and 'Gm'")
    return r.vc.copy() if flag == 1.0 else r.vc & r.mq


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


def run_mode(kind: str, thermal: dict[str, float], r: Runs, ctrl: dict[str, float] | None) -> np.ndarray:
    """Mode over each run [S, H]: the switch-over mode, or for an R2 controller (meter_mode) on a mixed
    valve the run's clear meter mode held over the run where there is one."""
    m = mode(kind, thermal, r.seg.Trm)
    if kind != "mixed" or not ctrl or not ctrl.get("meter_mode") or r.mm is None:
        return m
    return np.where((r.mm != 0)[:, None], r.mm[:, None], m)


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
    m0 = run_mode(kind, thermal, r, ctrl)[:, 0] if len(r) else np.zeros(0)
    if ctrl["ki"] <= 0 or not len(r):
        return np.zeros(len(r)), m0
    e0 = m0 * (sp_now - r.Tr[:, 0])
    I0 = (r.seg.u[:, 0] - ctrl["u0"] - ctrl["kp"] * e0) / ctrl["ki"]
    return np.clip(I0, -1.0 / ctrl["ki"], 1.0 / ctrl["ki"]), m0


def replay(ctrl: dict[str, float], kind: str, thermal: dict[str, float], r: Runs) -> np.ndarray:
    """Valve predicted from the measured air temperature and setpoint [S, H] (no thermal model)."""
    sp, spw = _setpoints(ctrl, r)
    I, prev = integral_start(ctrl, kind, thermal, r, sp[:, 0])
    m = run_mode(kind, thermal, r, ctrl)
    out = np.empty_like(sp)
    uv = r.seg.u[:, 0].astype(float).copy() if len(r) else np.zeros(0)
    for k in range(sp.shape[1]):
        cmd, I = step(ctrl, m[:, k], prev, sp[:, k], r.Tr[:, k], I)
        uv = lagged(ctrl, cmd, uv)
        out[:, k] = uv
        prev = m[:, k]
    g = gated(ctrl, r)
    if g is not None:
        out[g] = 0.0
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
    g = None if measured_valve else gated(ctrl, r)
    if g is not None and (np.any(np.asarray(sp_delta) != 0) or u_scale != 1.0 or valve_off):
        raise ValueError("the R3 closure gate reads measured valve history: historical forecasting only, "
                         "never in what-if runs (research doc 13.11)")
    T = seg.T0.astype(float).copy()
    Tm = rc.mass_start(p, seg) if structure == "2r2c" else None
    if not measured_valve:
        sp, spw = _setpoints(ctrl, r)
        I, prev = integral_start(ctrl, kind, p, r, sp[:, 0])        # state from the unchanged start
        sp = sp + np.reshape(np.asarray(sp_delta, dtype=float), (-1, 1))
        m = run_mode(kind, p, r, ctrl)
        uv = seg.u[:, 0].astype(float).copy()                      # valve state (lag) from the start valve
    T_out, u_out = np.empty((S, H)), np.empty((S, H))
    for k in range(H):
        if measured_valve:
            u = seg.u[:, k]
        else:
            cmd, I = step(ctrl, m[:, k], prev, sp[:, k], T, I)
            prev = m[:, k]
            uv = lagged(ctrl, cmd, uv)
            u = np.zeros_like(uv) if valve_off else uv * u_scale
            if g is not None:
                u = np.where(g, 0.0, u)
        q = u * (p["c"] + p["d"] * seg.Trm[:, k])
        if structure == "1r1c":
            T = T + p["a"] * (seg.To[:, k] - T) + p["b"] * seg.I[:, k] + q + p["e"]
        else:
            T_next = T + p["a"] * (seg.To[:, k] - T) + p["f"] * (Tm - T) + p["b"] * seg.I[:, k] + p["e"]
            Tm = Tm + p["g"] * (T - Tm) + q
            T = T_next
        T_out[:, k], u_out[:, k] = T, u
    return T_out, u_out


def fit(structure: str, variant: str, kind: str, thermal: dict[str, float], r: Runs,
        meter_mode: bool = False) -> dict[str, Any]:
    """Valve replay fit on training runs. Returns params, training valve RMSE and parameters on a bound.
    meter_mode: an R2 controller (mode from the meter, runs need `mm`)."""
    flag = {"meter_mode": 1.0} if meter_mode else {}
    free = names(structure, variant)
    lo = np.array([BOUNDS[n][0] for n in free])
    hi = np.array([BOUNDS[n][1] for n in free])
    target = r.seg.u

    def f(x: np.ndarray) -> np.ndarray:
        return (replay({**full(structure, x, free), **flag}, kind, thermal, r) - target).ravel()

    ref0 = float(np.median(r.sp)) if len(r) else 21.0
    alphas = ALPHA_STARTS if has_lag(structure) else (1.0,)
    starts = [{**g, "ref": ref0, "alpha": a} for g in GRID if base(structure) == "pi" or g["ki"] == 0.0 for a in alphas]
    x0s = [np.clip(np.array([s[n] for n in free]), lo + 1e-6, hi - 1e-6) for s in starts]
    costs = [float(np.sum(f(x) ** 2)) for x in x0s]
    best = None
    for i in np.argsort(costs)[:REFINE_STARTS]:
        res = least_squares(f, x0s[i], bounds=(lo, hi), diff_step=1e-3, max_nfev=200)
        if best is None or res.cost < best.cost:
            best = res
    params = {**full(structure, best.x, free), **flag}
    return {"params": params, "train_valve_rmse": float(np.sqrt(2 * best.cost / max(target.size, 1))),
            "at_bounds": [n for n, v, l, h in zip(free, best.x, lo, hi) if min(v - l, h - v) <= 1e-6 * max(1.0, h - l)]}


def closed_loop_matrix(structure: str, thermal: dict[str, float], ctrl: dict[str, float], m: float,
                       Trm: float) -> np.ndarray:
    """Linearised closed loop (unsaturated valve) at a running mean Trm in mode m. State [T, (Tm), (I)],
    plus the delivered valve when the valve lags (alpha < 1)."""
    if ctrl.get("alpha", 1.0) < 1.0:
        return _closed_loop_matrix_lag(structure, thermal, ctrl, m, Trm)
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


def _closed_loop_matrix_lag(structure: str, thermal: dict[str, float], ctrl: dict[str, float], m: float,
                            Trm: float) -> np.ndarray:
    """State [T, (Tm), (I), u_prev] (I only when ki > 0, as in the instant matrix);
    u[k] = (1 - alpha) u[k-1] + alpha (-kp m T + ki I) (+ constants), and q[k] = gv u[k]."""
    p = thermal
    gv = p["c"] + p["d"] * Trm
    kp, ki, al = ctrl["kp"], ctrl["ki"], ctrl["alpha"]
    two = structure != "1r1c"
    integral = ki > 0
    names = ["T"] + (["Tm"] if two else []) + (["I"] if integral else []) + ["u"]
    ix = {n: i for i, n in enumerate(names)}
    A = np.zeros((len(names), len(names)))
    du = {"T": -al * kp * m, "u": 1.0 - al}                       # derivatives of the delivered valve
    if integral:
        du["I"] = al * ki
    heated = "Tm" if two else "T"                                 # the node the valve heat enters
    if two:
        A[ix["T"], ix["T"]] = 1 - p["a"] - p["f"]
        A[ix["T"], ix["Tm"]] = p["f"]
        A[ix["Tm"], ix["T"]] = p["g"]
        A[ix["Tm"], ix["Tm"]] = 1 - p["g"]
    else:
        A[ix["T"], ix["T"]] = 1 - p["a"]
    for n, d in du.items():
        A[ix[heated], ix[n]] += gv * d
        A[ix["u"], ix[n]] += d
    if integral:
        A[ix["I"], ix["T"]] = -m * DT_H
        A[ix["I"], ix["I"]] = 1.0
    return A


def valve_time_constant_h(ctrl: dict[str, float]) -> float:
    """First-order valve time constant (h): -DT / ln(1 - alpha); 0 for an instant valve."""
    alpha = ctrl.get("alpha", 1.0)
    return 0.0 if alpha >= 1.0 else float(-DT_H / np.log(1.0 - alpha))


def plausibility(structure: str, kind: str, thermal_structure: str, thermal: dict[str, float],
                 ctrl: dict[str, float], at_bounds: list[str]) -> dict[str, Any]:
    """Checks fixed before fitting: feedback of the right sign is present (gain above GAIN_MIN, not
    on its lower bound), no gain on its upper bound, integral time finite, and the linearised closed
    loop stable in every mode the valve has (heating at Trm 0 degC, cooling at Trm 25 degC)."""
    gain_ok = ctrl["kp"] > GAIN_MIN or (base(structure) == "pi" and ctrl["ki"] > GAIN_MIN)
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
    plausible = gain_ok and not upper and stable
    if has_lag(structure):
        # a valve lag on its lower bound (time constant ~50 h or more) means the valve is not following
        # the controller at all: no controller is visible in the data
        frozen = ctrl["alpha"] <= BOUNDS["alpha"][0] + 1e-6
        out.update({"valve_alpha": round(float(ctrl["alpha"]), 6), "valve_time_constant_h": round(valve_time_constant_h(ctrl), 3),
                    "valve_frozen": bool(frozen)})
        plausible = plausible and not frozen
    out["plausible"] = bool(plausible)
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

POWER_STRUCTURES = ("pooled", "per_zone")           # milestone 2
POWER_STRUCTURES_M21 = ("split", "pooled")           # milestone 2.1: 'split' first, 'pooled' the comparison
OFFSET_FREE = ("split",)
ZERO_VALVE_KW = 0.1           # milestone 2.1: |power with every valve closed| above this is implausible


def power_design(q: np.ndarray, structure: str) -> np.ndarray:
    """q [n, Z] valve heat (K/step) -> design matrix of P = sum C q / DT + p0 ('split': heating and
    cooling heat in two columns, no offset column)."""
    heat = q / DT_H
    if structure == "split":
        return np.column_stack([np.clip(heat, 0.0, None).sum(axis=1), np.clip(heat, None, 0.0).sum(axis=1)])
    cols = heat.sum(axis=1, keepdims=True) if structure == "pooled" else heat
    return np.column_stack([cols, np.ones(len(q))])


def fit_power(q: np.ndarray, P: np.ndarray, structure: str) -> dict[str, Any]:
    X = power_design(q, structure)
    if structure in OFFSET_FREE:
        res = lsq_linear(X, P, bounds=(np.zeros(X.shape[1]), np.full(X.shape[1], np.inf)))
        C, p0 = [float(v) for v in res.x], 0.0
    else:
        lo = np.r_[np.zeros(X.shape[1] - 1), -np.inf]
        res = lsq_linear(X, P, bounds=(lo, np.full(X.shape[1], np.inf)))
        C, p0 = [float(v) for v in res.x[:-1]], float(res.x[-1])
    out = {"C_kwh_per_k": C, "p0_kw": p0, "at_zero": [i for i, v in enumerate(C) if v <= 1e-9]}
    if structure == "split":
        out["C_labels"] = ["heating", "cooling"]
    return out


def predict_power(model: dict[str, Any], q: np.ndarray, structure: str) -> np.ndarray:
    X = power_design(q, structure)
    if structure in OFFSET_FREE:
        return X @ np.array(model["C_kwh_per_k"])
    return X @ np.array([*model["C_kwh_per_k"], model["p0_kw"]])


def zero_valve_kw(model: dict[str, Any]) -> float:
    """Modelled power with every valve closed (q = 0): the constant offset, 0 for 'split'."""
    return float(model["p0_kw"])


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

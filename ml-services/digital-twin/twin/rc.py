"""Grey-box RC thermal models of one zone, and the baselines they are compared with.

Discrete time, 15-min step (DT_H = 0.25 h). Inputs at step k: outdoor temperature To (degC),
global horizontal irradiance I (kW/m2), valve opening u (0-1) and the 24-h outdoor running mean
Trm (degC, past values only).

1R1C (one air node):
    T[k+1]  = T[k] + a (To - T) + b I + q + e
2R2C (air node and a thermal-mass node Tm; the HVAC heat enters the mass, as for radiant ceilings
and slabs):
    T[k+1]  = T[k] + a (To - T) + f (Tm - T) + b I + e
    Tm[k+1] = Tm[k] + g (T - Tm) + q
HVAC heat per step, by valve kind:
    mixed (NEST: the same valves heat and cool)  q = u (c + d Trm), d <= 0: the valve heats in cold
        weather and cools in warm weather, switching at Trm = -c/d (a heating curve has this form);
    cooling only  q = u c, c <= 0;   heating only  q = u c, c >= 0;   no valve  q = 0.
Bounds: a, f, g in [1e-4, 0.5] (positive conductances, stable for one step); b >= 0 (sun heats);
|e| <= 0.5 K per step (internal gains and bias); d <= 0.

Fitting: parameters minimise the error of 24-h simulations (output error, not one-step error)
started every 6 h on training rows, from several screened starting points. A model used for what-if
runs must be right over a run, not just one step ahead.

The unobserved mass temperature at a run's start is estimated causally: the mass node is run
through the 72 h before the start (WARMUP), driven by the measured air temperature and valve
(Tm <- Tm + g (T_measured - Tm) + q), from Tm = T_measured. Only data before the start is used.
Zone temperatures are measured values only everywhere (targets, starts, warm-up): a gap-filled
temperature fed into the warm-up corrupts the mass state even if it is never scored.
(Starting it at the 24-h mean air temperature was tried on synthetic data and rejected: the true
generating parameters then fitted worse than a wrong model, because a heated or cooled mass is
not at the air temperature.)

Baselines: persistence (T stays as it is); a linear ARX model (same inputs, one-step least squares
without bounds, simulated forward); a direct linear regression per horizon (change of T over the
horizon from the start state and the mean inputs over the horizon).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import least_squares

DT_H = 0.25
STRUCTURES = ("1r1c", "2r2c")
HORIZONS = {"1h": 4, "6h": 24, "24h": 96}
FIT_H, FIT_STRIDE = 96, 24            # 24-h fitting runs, one every 6 h
WARMUP = 288                          # 72 h before a run to estimate the mass temperature
WARMUP_T_FILL = 8                     # measured air temperature may be carried over gaps of up to 2 h
EVAL_STRIDE = 4                       # evaluation runs start every hour
NAMES = {"1r1c": ["a", "b", "c", "d", "e"], "2r2c": ["a", "f", "g", "b", "c", "d", "e"]}
BOUNDS = {"a": (1e-4, 0.5), "f": (1e-4, 0.5), "g": (1e-4, 0.5), "b": (0.0, 5.0), "c": (-3.0, 3.0),
          "d": (-0.3, 0.0), "e": (-0.5, 0.5)}
DEFAULTS = {"a": 0.01, "f": 0.05, "g": 0.01, "b": 0.3, "c": 0.0, "d": -0.005, "e": 0.0}
# Physical plausibility, fixed before fitting: slowest time constant between 2 h and 1000 h.
TAU_RANGE_H = (2.0, 1000.0)
MODE_CHECK_TRM = (0.0, 25.0)          # a mixed valve must heat at Trm 0 degC and cool at Trm 25 degC
REFINE_STARTS = 3


def mass_starts(p1: dict[str, float]) -> list[dict[str, float]]:
    """2R2C starting points around a fitted 1R1C model: a grid over the air-mass coupling f, the mass
    time scale g and the share of the envelope conductance a kept on the air node."""
    return [{**p1, "a": p1["a"] * share, "f": f, "g": g}
            for share in (0.3, 0.7) for f in (0.03, 0.1, 0.3) for g in (0.005, 0.02, 0.08)]


def free_names(structure: str, kind: str | None) -> list[str]:
    names = list(NAMES[structure])
    if kind != "mixed":
        names.remove("d")
    if kind is None:
        names.remove("c")
    return names


def bounds(names: list[str], kind: str | None) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = [], []
    for n in names:
        low, high = BOUNDS[n]
        if n == "c" and kind == "cooling":
            low, high = -3.0, 0.0
        elif n == "c" and kind == "heating":
            low, high = 0.0, 3.0
        lo.append(low)
        hi.append(high)
    return np.array(lo), np.array(hi)


@dataclass
class Segments:
    """Simulation runs: start positions, start temperature, warm-up history [S, WARMUP] (measured air
    temperature, valve, outdoor running mean), inputs [S, H] and measured T after each step [S, H]."""
    starts: np.ndarray
    T0: np.ndarray
    Tw: np.ndarray
    uw: np.ndarray
    Trmw: np.ndarray
    To: np.ndarray
    I: np.ndarray
    u: np.ndarray
    Trm: np.ndarray
    Y: np.ndarray

    def __len__(self) -> int:
        return len(self.starts)


def zone_frame(weather: pd.DataFrame, zone: pd.DataFrame) -> pd.DataFrame:
    f = weather[["To", "I", "Trm"]].join(zone[["T", "u", "sp"]])
    f["Tmeas"] = zone["Tmeas"] if "Tmeas" in zone else zone["T"]      # measured only: targets and run starts
    f["I"] = f["I"] / 1000.0                                           # W/m2 -> kW/m2
    f["Tff"] = f["Tmeas"].ffill(limit=WARMUP_T_FILL)                   # warm-up: measured, gaps up to 2 h carried
    return f


def _windows_complete(x: np.ndarray, H: int) -> np.ndarray:
    """ok[k] = all of x[k:k+H] finite (length n - H + 1)."""
    bad = np.concatenate([[0], np.cumsum(~np.isfinite(x))])
    return (bad[H:] - bad[:-H]) == 0


def segments(frame: pd.DataFrame, rows: np.ndarray, H: int, stride: int, kind: str | None) -> Segments:
    """Runs of H steps starting at rows (one every `stride` steps) whose targets also lie in rows:
    no measured temperature outside the split is ever a target, and targets and the start temperature
    are measured values only (gap-filled ones are never scored). Inputs must be complete over the run
    and the warm-up, the start temperature measured, and the warm-up air temperature measured (gaps up
    to 2 h carried over). The warm-up may lie before the split: it is past data, never a target."""
    T = frame["Tmeas"].to_numpy(float)
    To, I, Trm = (frame[c].to_numpy(float) for c in ("To", "I", "Trm"))
    u = frame["u"].to_numpy(float) if kind is not None else np.zeros(len(frame))
    Tff = frame["Tff"].to_numpy(float)
    n = len(frame)
    idx = np.flatnonzero(rows)
    if len(idx) == 0 or n <= H:
        return _empty(H)
    last = idx[-1]
    cand = idx[::stride]
    cand = cand[cand + H <= last]
    ok_in = np.ones(n - H + 1, dtype=bool)
    for x in (To, I, u, Trm):
        ok_in &= _windows_complete(x, H)
    cand = cand[(cand < len(ok_in)) & (cand >= WARMUP)]
    ok_warm = np.ones(n - WARMUP + 1, dtype=bool)
    for x in (Tff, u, Trm):
        ok_warm &= _windows_complete(x, WARMUP)
    cand = cand[ok_in[cand] & np.isfinite(T[cand]) & ok_warm[cand - WARMUP]]
    if len(cand) == 0:
        return _empty(H)

    def hist(x: np.ndarray) -> np.ndarray:
        return sliding_window_view(x, WARMUP)[cand - WARMUP]

    def win(x: np.ndarray, offset: int) -> np.ndarray:
        v = sliding_window_view(x, H)
        return v[cand + offset]

    Y = win(np.append(T, np.nan), 1)
    return Segments(cand, T[cand], hist(Tff), hist(u), hist(Trm), win(To, 0), win(I, 0), win(u, 0), win(Trm, 0), Y)


def _empty(H: int) -> Segments:
    z, w = np.empty((0, H)), np.empty((0, WARMUP))
    return Segments(np.empty(0, dtype=int), np.empty(0), w, w, w, z, z, z, z, z)


def full_params(structure: str, kind: str | None, x: np.ndarray, names: list[str]) -> dict[str, float]:
    p = {n: 0.0 for n in NAMES[structure]}
    p.update({n: float(v) for n, v in zip(names, x)})
    return p


def simulate(structure: str, p: dict[str, float], seg: Segments) -> np.ndarray:
    """Predicted T after each step [S, H]."""
    S, H = seg.To.shape
    a, b, c, d, e = p["a"], p["b"], p["c"], p["d"], p["e"]
    T = seg.T0.astype(float).copy()
    Tm = mass_start(p, seg) if structure == "2r2c" else None
    out = np.empty((S, H))
    for k in range(H):
        q = seg.u[:, k] * (c + d * seg.Trm[:, k])
        if structure == "1r1c":
            T = T + a * (seg.To[:, k] - T) + b * seg.I[:, k] + q + e
        else:
            T_next = T + a * (seg.To[:, k] - T) + p["f"] * (Tm - T) + b * seg.I[:, k] + e
            Tm = Tm + p["g"] * (T - Tm) + q
            T = T_next
        out[:, k] = T
    return out


def mass_start(p: dict[str, float], seg: Segments) -> np.ndarray:
    """Mass temperature at each run's start, from the warm-up driven by measured air temperature."""
    Tm = seg.Tw[:, 0].astype(float).copy()
    for j in range(seg.Tw.shape[1]):
        Tm = Tm + p["g"] * (seg.Tw[:, j] - Tm) + seg.uw[:, j] * (p["c"] + p["d"] * seg.Trmw[:, j])
    return Tm


def _residuals(structure: str, kind: str | None, names: list[str], seg: Segments):
    observed = np.isfinite(seg.Y)
    Y = np.where(observed, seg.Y, 0.0)

    def f(x: np.ndarray) -> np.ndarray:
        pred = simulate(structure, full_params(structure, kind, x, names), seg)
        r = np.where(observed, pred - Y, 0.0)
        return np.nan_to_num(r, nan=1e3, posinf=1e3, neginf=-1e3).ravel()
    return f


def fit(structure: str, kind: str | None, seg: Segments, starts: list[dict[str, float]] | None = None) -> dict[str, Any]:
    """Output-error fit on training runs. Returns params and the training RMSE over all run steps."""
    names = free_names(structure, kind)
    lo, hi = bounds(names, kind)
    f = _residuals(structure, kind, names, seg)
    candidates = [DEFAULTS, *(starts or [])]
    if kind == "cooling":
        candidates = [{**c, "c": -abs(c.get("c", 0.1)) or -0.1} for c in candidates]
    elif kind == "heating":
        candidates = [{**c, "c": abs(c.get("c", 0.1)) or 0.1} for c in candidates]
    # Output-error surfaces have local minima (the 2R2C mass coupling especially): screen every start
    # by its initial cost and refine the best few.
    x0s = [np.clip(np.array([c.get(n, DEFAULTS[n]) for n in names]), lo + 1e-9, hi - 1e-9) for c in candidates]
    costs = [float(np.sum(f(x) ** 2)) for x in x0s]
    best = None
    for i in np.argsort(costs)[:REFINE_STARTS]:
        res = least_squares(f, x0s[i], bounds=(lo, hi), x_scale="jac", max_nfev=300)
        if best is None or res.cost < best.cost:
            best = res
    n_obs = int(np.isfinite(seg.Y).sum())
    params = full_params(structure, kind, best.x, names)
    return {"params": params, "train_rmse": float(np.sqrt(2 * best.cost / n_obs)) if n_obs else None,
            "at_bounds": [n for n, v, l, h in zip(names, best.x, lo, hi) if min(v - l, h - v) <= 1e-6 * max(1.0, h - l)]}


def one_step_init(frame: pd.DataFrame, rows: np.ndarray, kind: str | None) -> dict[str, float]:
    """Unconstrained one-step least squares of the 1R1C form (also the ARX baseline)."""
    T = frame["T"].to_numpy(float)
    dT = np.append(T[1:] - T[:-1], np.nan)
    cols = [frame["To"].to_numpy(float) - T, frame["I"].to_numpy(float)]
    names = ["a", "b"]
    if kind is not None:
        u = frame["u"].to_numpy(float)
        cols.append(u)
        names.append("c")
        if kind == "mixed":
            cols.append(u * frame["Trm"].to_numpy(float))
            names.append("d")
    cols.append(np.ones(len(T)))
    names.append("e")
    X = np.column_stack(cols)
    ok = rows & np.isfinite(X).all(axis=1) & np.isfinite(dT)
    ok[-1] = False
    out = {n: 0.0 for n in NAMES["1r1c"]}
    if ok.sum() > len(names):
        coef, *_ = np.linalg.lstsq(X[ok], dT[ok], rcond=None)
        out.update(dict(zip(names, map(float, coef))))
    return out


DIRECT_FEATURES = 6


def direct_features(seg: Segments) -> np.ndarray:
    return np.column_stack([seg.To[:, 0] - seg.T0, seg.To.mean(axis=1) - seg.T0, seg.I.mean(axis=1), seg.u.mean(axis=1),
                            (seg.u * seg.Trm).mean(axis=1), np.ones(len(seg))])


def fit_direct(seg: Segments) -> list[float] | None:
    end = seg.Y[:, -1]
    ok = np.isfinite(end)
    if ok.sum() <= DIRECT_FEATURES:
        return None
    coef, *_ = np.linalg.lstsq(direct_features(seg)[ok], (end - seg.T0)[ok], rcond=None)
    return [float(c) for c in coef]


def predict_end(model: str, seg: Segments, part: dict[str, Any], horizon: str) -> np.ndarray:
    """Predicted T at the end of each run for a twin structure or a baseline."""
    if model == "persistence":
        return seg.T0.copy()
    if model == "arx":
        return simulate("1r1c", part["arx"], seg)[:, -1]
    if model == "direct":
        coef = part["direct"].get(horizon)
        if coef is None:
            return np.full(len(seg), np.nan)
        return seg.T0 + direct_features(seg) @ np.array(coef)
    return simulate(model, part["fits"][model]["params"], seg)[:, -1]


def errors(pred: np.ndarray, seg: Segments) -> dict[str, float]:
    y = seg.Y[:, -1]
    ok = np.isfinite(y) & np.isfinite(pred)
    if not ok.any():
        return {"n": 0.0}
    e = pred[ok] - y[ok]
    return {"n": float(ok.sum()), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "bias": float(np.mean(e))}


def plausibility(structure: str, kind: str | None, p: dict[str, float], at_bounds: list[str]) -> dict[str, Any]:
    """Checks fixed before fitting: stable, slowest time constant in TAU_RANGE_H, sun heats (b > 0),
    the valve acts in the right direction, and no parameter sits on a bound."""
    if structure == "1r1c":
        lam = np.array([1 - p["a"]])
    else:
        lam = np.linalg.eigvals(np.array([[1 - p["a"] - p["f"], p["f"]], [p["g"], 1 - p["g"]]]))
    mod = np.abs(lam)
    stable = bool(np.all(mod < 1) and np.all(np.isreal(lam) | (mod < 1)))
    taus = sorted(float(-DT_H / np.log(m)) for m in mod if 0 < m < 1)
    out: dict[str, Any] = {"stable": stable, "time_constants_h": [round(t, 2) for t in taus],
                           "solar_gain_positive": p["b"] > 1e-6, "at_bounds": at_bounds}
    if kind == "mixed":
        heat_cold = p["c"] + p["d"] * MODE_CHECK_TRM[0]
        heat_warm = p["c"] + p["d"] * MODE_CHECK_TRM[1]
        out["valve_heats_when_cold"] = heat_cold > 0
        out["valve_cools_when_warm"] = heat_warm < 0
        out["switch_over_trm_degc"] = round(-p["c"] / p["d"], 2) if p["d"] < 0 else None
        valve_ok = out["valve_heats_when_cold"] and out["valve_cools_when_warm"]
    elif kind == "cooling":
        valve_ok = p["c"] < 0
        out["valve_cools"] = valve_ok
    elif kind == "heating":
        valve_ok = p["c"] > 0
        out["valve_heats"] = valve_ok
    else:
        valve_ok = True
        out["no_valve"] = True
    tau_ok = bool(taus) and TAU_RANGE_H[0] <= taus[-1] <= TAU_RANGE_H[1]
    out["plausible"] = bool(stable and tau_ok and out["solar_gain_positive"] and valve_ok and not at_bounds)
    return out


def hvac_heat(structure: str, kind: str | None, p: dict[str, float], u: np.ndarray, Trm: np.ndarray) -> np.ndarray:
    """Model HVAC heat per step (K/step into its node); sign gives heating (+) or cooling (-)."""
    if kind is None:
        return np.zeros_like(u)
    return u * (p["c"] + p["d"] * Trm)

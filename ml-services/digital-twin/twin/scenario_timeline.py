"""Pure timeline simulator (milestone 3, stage 2b.1; research doc 13.14).

simulate_timeline runs the frozen thermal model and zone controller in closed loop, exactly as
control.closed_loop does, but with the three what-if inputs given per run and per step instead of once
per run:

    sp_delta[s, k]   setpoint shift (K) added to the measured setpoint at run step k
    u_scale[s, k]    factor on the delivered valve at step k
    valve_off[s, k]  no delivered valve at step k (takes precedence over u_scale)

Equivalence. For a constant timeline the result is byte-identical to control.closed_loop with the same
scalar (or per-run sp_delta) arguments. The step loop below is closed_loop's, operation for operation:
the controller law, valve lag, mode, integral start and mass warm-up are the public helpers of control.py
and rc.py themselves (control.step, control.lagged, control.run_mode, control.integral_start,
rc.mass_start); only the loop body (delivered valve, valve heat, thermal update) is copied, in the same
order. Nothing in control.py or rc.py is changed.

State continuity. As in closed_loop, u_scale and valve_off act on the delivered heat only: the valve
state (lag) and the controller's integral keep following the controller across every change in the
timeline. The integral is reset only where the controller's mode changes (control.step), never by the
timeline. The setpoint shift applies from run step 0; the integral start is read from the unshifted
setpoint at the run start (control.integral_start), as in closed_loop.

Scope. A timeline carries resolved per-step arrays only: what an action means (SET_SETPOINT,
HVAC_REDUCE, time windows) and which values are admissible are decided elsewhere (stage 2b.2, decision
D5), so u_scale has no range here, only finiteness. The warm-up (72 h before each run) is history and
never part of a timeline. Supported configurations are those a validated scenario bundle can hold
(bundle_validation._thermal_params, _control_zone and _controller): thermal structures rc.STRUCTURES
with parameters within rc.bounds for the valve kind and d = 0 on a single-mode valve; controller
structures control.STRUCTURES + control.LAG_STRUCTURES, named by the caller; valve kinds mixed, heating,
cooling. Refused: the constant-reference variant ('ref', evidence only), the research flags 'meter_mode'
(R2, m2.2) and 'closure_gate' (R3, historical forecasting only), a controller whose keys, bounds or
unfitted parameter do not match its named structure, thermal parameters outside their bounds or a
non-zero unfitted d, and a mixed valve without a switch-over (control.switch_over is None; closed_loop
cannot run it). Plausibility and pairing admission are not decided here.

Pure: no database, file, network or model access. Inputs are never modified; results are read-only.
This is software, not evidence: equal outputs show that the simulator computes what closed_loop
computes, nothing about how well either predicts an intervention (none is validated).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np

from twin import control, rc

SUPPORTED_KINDS = ("mixed", "heating", "cooling")                 # bundle_validation.VALVE_KINDS
CONTROLLER_STRUCTURES = control.STRUCTURES + control.LAG_STRUCTURES
_CONTROLLER_BASE = frozenset({"kp", "ki", "u0"})                  # control.full always writes these
REFUSED_CONTROLLER_KEYS = frozenset({"ref", "meter_mode", "closure_gate"})


@dataclass(frozen=True, slots=True)
class Timeline:
    """Per-step what-if inputs for S runs of H steps; index k is run step k (seg.To[:, k]).

    Fields must be numpy arrays of shape [S, H] (H >= 1): sp_delta and u_scale of an integer or
    floating dtype with finite values (stored as float64), valve_off of dtype bool. Each array is
    copied and stored read-only."""

    sp_delta: np.ndarray
    u_scale: np.ndarray
    valve_off: np.ndarray

    def __post_init__(self) -> None:
        sp = _real_array("sp_delta", self.sp_delta)
        scale = _real_array("u_scale", self.u_scale)
        if type(self.valve_off) is not np.ndarray:
            raise TypeError("valve_off must be a numpy.ndarray")
        if self.valve_off.dtype != np.bool_:
            raise TypeError("valve_off must have dtype bool")
        off = np.array(self.valve_off, dtype=bool, copy=True)
        for name, a in (("sp_delta", sp), ("u_scale", scale), ("valve_off", off)):
            if a.ndim != 2:
                raise ValueError(f"{name} must be two-dimensional [runs, steps]")
        if not sp.shape == scale.shape == off.shape:
            raise ValueError("sp_delta, u_scale and valve_off must have the same shape")
        if sp.shape[1] < 1:
            raise ValueError("a timeline needs at least one step")
        for name, a in (("sp_delta", sp), ("u_scale", scale)):
            if not np.isfinite(a).all():
                raise ValueError(f"{name} must be finite")
        for name, a in (("sp_delta", sp), ("u_scale", scale), ("valve_off", off)):
            a.flags.writeable = False
            object.__setattr__(self, name, a)

    @property
    def shape(self) -> tuple[int, int]:
        return self.sp_delta.shape

    @classmethod
    def constant(cls, runs: int, steps: int, sp_delta: object = 0.0, u_scale: object = 1.0,
                 valve_off: object = False) -> Timeline:
        """The timeline of control.closed_loop's arguments: sp_delta a number or one per run (an array of
        shape [runs]), u_scale a number, valve_off a bool; each held over every step."""
        if type(runs) is not int or type(steps) is not int:
            raise TypeError("runs and steps must be int")
        if runs < 0 or steps < 1:
            raise ValueError("runs must be >= 0 and steps >= 1")
        if isinstance(sp_delta, np.ndarray):
            if sp_delta.shape != (runs,):
                raise ValueError("a per-run sp_delta must have shape [runs]")
            delta = _real_array("sp_delta", sp_delta)
        else:
            delta = np.asarray(_real_number("sp_delta", sp_delta), dtype=float)
        scale = _real_number("u_scale", u_scale)
        if type(valve_off) is not bool:
            raise TypeError("valve_off must be a bool")
        sp = np.broadcast_to(np.reshape(delta, (-1, 1)), (runs, steps))      # closed_loop's reshape
        return cls(sp_delta=np.array(sp, dtype=float), u_scale=np.full((runs, steps), scale, dtype=float),
                   valve_off=np.full((runs, steps), valve_off, dtype=bool))


@dataclass(frozen=True, slots=True)
class TimelineResult:
    """Simulated air temperature after each step and the delivered valve, both read-only float64
    [S, H]: what control.closed_loop returns as (T, u)."""

    T: np.ndarray
    u: np.ndarray


def simulate_timeline(structure: str, thermal: Mapping[str, float], kind: str, ctrl: Mapping[str, float],
                      r: control.Runs, timeline: Timeline, *, controller_structure: str) -> TimelineResult:
    """control.closed_loop(structure, thermal, kind, ctrl, r, ...) with per-step what-if inputs.

    structure is the thermal structure (rc.STRUCTURES), kind the valve kind, ctrl the controller of the
    named controller_structure. Raises TypeError or ValueError, before any computation, for anything
    outside the supported configurations or a timeline not aligned with the runs."""
    _check_thermal(structure, thermal, kind)
    _check_controller(ctrl, controller_structure)
    _check_runs(structure, r)
    if type(timeline) is not Timeline:
        raise TypeError("timeline must be a Timeline")
    if timeline.shape != r.seg.To.shape:
        raise ValueError("the timeline must have the runs' shape [runs, steps]")
    T, u, _ = _loop(structure, thermal, kind, ctrl, r, timeline, trace=False)
    T.flags.writeable = False
    u.flags.writeable = False
    return TimelineResult(T=T, u=u)


def _loop(structure: str, thermal: Mapping[str, float], kind: str, ctrl: Mapping[str, float], r: control.Runs,
          timeline: Timeline, trace: bool) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    """control.closed_loop's computation, step for step (control.py, closed_loop). With trace, the
    delivered-valve state and the integral after each step are recorded as well (tests only); recording
    copies values and changes no arithmetic."""
    seg = r.seg
    S, H = seg.To.shape
    p = thermal
    T = seg.T0.astype(float).copy()
    Tm = rc.mass_start(p, seg) if structure == "2r2c" else None
    sp = r.sp                                                       # control._setpoints without 'ref'
    I, prev = control.integral_start(ctrl, kind, p, r, sp[:, 0])   # state from the unchanged start
    sp = sp + timeline.sp_delta
    m = control.run_mode(kind, p, r, ctrl)
    uv = seg.u[:, 0].astype(float).copy()                           # valve state (lag) from the start valve
    T_out, u_out = np.empty((S, H)), np.empty((S, H))
    v_out, i_out = (np.empty((S, H)), np.empty((S, H))) if trace else (None, None)
    for k in range(H):
        cmd, I = control.step(ctrl, m[:, k], prev, sp[:, k], T, I)
        prev = m[:, k]
        uv = control.lagged(ctrl, cmd, uv)
        u = np.where(timeline.valve_off[:, k], 0.0, uv * timeline.u_scale[:, k])
        q = u * (p["c"] + p["d"] * seg.Trm[:, k])
        if structure == "1r1c":
            T = T + p["a"] * (seg.To[:, k] - T) + p["b"] * seg.I[:, k] + q + p["e"]
        else:
            T_next = T + p["a"] * (seg.To[:, k] - T) + p["f"] * (Tm - T) + p["b"] * seg.I[:, k] + p["e"]
            Tm = Tm + p["g"] * (T - Tm) + q
            T = T_next
        T_out[:, k], u_out[:, k] = T, u
        if trace:
            v_out[:, k], i_out[:, k] = uv, I
    return T_out, u_out, ((v_out, i_out) if trace else None)


# ---------------------------------------------------------------- preconditions

def _real_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
    return x


def _float(name: str, value: object) -> float:
    """A model parameter as bundle_validation._real admits it: a Python float, finite."""
    if type(value) is not float:
        raise TypeError(f"{name} must be a float")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _real_array(name: str, value: object) -> np.ndarray:
    """A float64 copy of an integer or floating numpy array that converts exactly."""
    if type(value) is not np.ndarray:
        raise TypeError(f"{name} must be a numpy.ndarray")
    if value.dtype.kind not in "iuf" or (value.dtype.kind == "f" and value.dtype.itemsize > 8):
        raise TypeError(f"{name} must have an integer or floating dtype (at most 64-bit)")
    out = np.array(value, dtype=np.float64, copy=True)
    if value.dtype.kind in "iu" and not np.array_equal(out.astype(value.dtype), value):
        raise ValueError(f"{name} does not convert exactly to float64")
    return out


def _check_thermal(structure: object, thermal: object, kind: object) -> None:
    """bundle_validation._thermal_params' rules: exact keys, Python float values within
    rc.bounds(rc.NAMES[structure], kind) (inclusive; c in [0, 3] for heating, [-3, 0] for cooling), and the
    unfitted parameter exactly 0 (d of a heating-only or cooling-only valve, rc.free_names); and a mixed
    valve needs a switch-over."""
    if structure not in rc.STRUCTURES:
        raise ValueError("unknown thermal structure")
    if not isinstance(thermal, Mapping):
        raise TypeError("thermal parameters must be a mapping")
    if set(thermal) != set(rc.NAMES[structure]):
        raise ValueError("thermal parameters do not match the thermal structure")
    names = rc.NAMES[structure]
    for key in names:
        _float("thermal parameter", thermal[key])
    if kind not in SUPPORTED_KINDS:
        raise ValueError("unsupported valve kind")
    lo, hi = rc.bounds(names, kind)                      # as bundle_validation._thermal_params: c narrowed per kind
    for i, key in enumerate(names):
        if not float(lo[i]) <= thermal[key] <= float(hi[i]):
            raise ValueError("thermal parameter out of bounds")
    unfitted = [n for n in ("c", "d") if n not in rc.free_names(structure, kind)]    # d on a single-mode valve
    if any(thermal[n] != 0.0 for n in unfitted):          # rc.full_params writes 0.0 for unfitted names
        raise ValueError("unfitted thermal parameter must be 0")
    if kind == "mixed" and control.switch_over(kind, thermal) is None:
        raise ValueError("a mixed valve needs a switch-over (thermal d < 0)")


def _check_controller(ctrl: object, controller_structure: object) -> None:
    """bundle_validation._controller's rules for a named structure: no research flag, exact keys, Python
    float values within control.BOUNDS (inclusive), and the unfitted parameter (ki of 'p', u0 of 'pi')
    exactly 0."""
    if controller_structure not in CONTROLLER_STRUCTURES:
        raise ValueError("unknown controller structure")
    if not isinstance(ctrl, Mapping):
        raise TypeError("the controller must be a mapping")
    if REFUSED_CONTROLLER_KEYS & set(ctrl):
        raise ValueError("research or evidence-only controller (ref, meter_mode or closure_gate)")
    if set(ctrl) != _CONTROLLER_BASE | set(control.names(controller_structure, "setpoint")):
        raise ValueError("controller parameters do not match the controller structure")
    for key, value in ctrl.items():
        x = _float("controller parameter", value)
        lo, hi = control.BOUNDS[key]
        if not lo <= x <= hi:
            raise ValueError("controller parameter out of bounds")
    unfitted = "ki" if control.base(controller_structure) == "p" else "u0"
    if ctrl[unfitted] != 0.0:
        raise ValueError("the unfitted controller parameter must be 0")


def _check_runs(structure: str, r: object) -> None:
    if type(r) is not control.Runs or type(r.seg) is not rc.Segments:
        raise TypeError("r must be control.Runs")
    seg = r.seg
    arrays = {"To": seg.To, "I": seg.I, "Trm": seg.Trm, "u": seg.u, "sp": r.sp, "Tr": r.Tr}
    if any(type(a) is not np.ndarray for a in (*arrays.values(), seg.T0, seg.Tw, seg.uw, seg.Trmw)):
        raise TypeError("run arrays must be numpy arrays")
    if seg.To.ndim != 2 or seg.To.shape[1] < 1:
        raise ValueError("runs must be [runs, steps] with at least one step")
    S, H = seg.To.shape
    if any(a.shape != (S, H) for a in arrays.values()) or seg.T0.shape != (S,):
        raise ValueError("run arrays are not aligned")
    needed = [seg.T0, seg.To, seg.I, seg.Trm, seg.u[:, 0], r.sp, r.Tr[:, 0]]
    if structure == "2r2c":
        warm = (seg.Tw, seg.uw, seg.Trmw)
        if any(a.ndim != 2 or a.shape[0] != S or a.shape != seg.Tw.shape for a in warm):
            raise ValueError("warm-up arrays are not aligned")
        needed.extend(warm)
    if not all(np.isfinite(np.asarray(a, dtype=float)).all() for a in needed):
        raise ValueError("run inputs must be finite")

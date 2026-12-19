"""M3 stage 2b.1: the pure timeline simulator (twin.scenario_timeline).

Synthetic data only: the 1R1C mixed-valve zone of tests/test_control.py (_zone, driven by the
controller law itself), run through the frozen thermal and controller code. No database, files, network
or model artefacts.

Exactness: every comparison with control.closed_loop is byte-for-byte (np.array_equal and tobytes on
float64 arrays of equal shape); no tolerance is used anywhere. A mismatch means the order of operations
differs and is a defect, not a rounding question.

References for changing timelines, where closed_loop takes only constant inputs:
  * setpoint timelines with sp_delta[:, 0] == 0 equal closed_loop on the runs with the setpoint shifted
    (closed_loop reads the integral start from the unshifted setpoint at step 0, control.integral_start);
  * causality: steps before a change equal closed_loop with the inputs held before the change;
  * an independent per-run scalar loop (_reference) written from the documented equations (control.py
    module docstring, rc.py), with its own valve-lag and integral states, which no timeline change ever
    resets.
These tests show that the simulator computes what the frozen model computes. They say nothing about how
well the model predicts an intervention (none is validated; research doc 13.13-13.14).
"""

from __future__ import annotations

import builtins
import copy
import dataclasses
import io
import json
import os
import socket
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from tests.test_control import THERMAL, TRUE_P_LAG, TRUE_PI, _zone
from twin import control, rc
from twin import scenario_timeline as stl
from twin.scenario_timeline import Timeline, TimelineResult, simulate_timeline

TWO = {"a": 0.006, "f": 0.12, "g": 0.03, "b": 0.3, "c": 0.12, "d": -0.008, "e": 0.004}   # test_control 2R2C
THERMALS = {"1r1c": THERMAL, "2r2c": TWO}


def _thermal(st: str, kind: str) -> dict:
    """Parameters a validated bundle can hold for the valve kind (bundle_validation._thermal_params):
    rc.bounds narrows c to [0, 3] for heating and [-3, 0] for cooling, and a single-mode valve has no
    fitted outdoor dependence (rc.free_names drops d, written as 0.0)."""
    p = THERMALS[st]
    if kind == "heating":
        return {**p, "d": 0.0}
    if kind == "cooling":
        return {**p, "c": -p["c"], "d": 0.0}
    return p

TRUE_P = {"kp": 0.5, "ki": 0.0, "u0": 0.1}
CONTROLLERS = {                                              # (controller structure, ctrl)
    "p": ("p", TRUE_P),
    "pi": ("pi", TRUE_PI),
    "p_lag": ("p_lag", TRUE_P_LAG),                          # alpha 0.08
    "pi_lag": ("pi_lag", {**TRUE_PI, "alpha": 0.08}),
    "p_lag_a1": ("p_lag", {**TRUE_P_LAG, "alpha": 1.0}),     # lag structure at the instant-valve bound
    "pi_lag_a1": ("pi_lag", {**TRUE_PI, "alpha": 1.0}),
}
KINDS = ("mixed", "heating", "cooling")
H = 96
CONFIGS = [(st, cn, kind) for st in THERMALS for cn in CONTROLLERS for kind in KINDS]


@lru_cache(maxsize=None)
def _frame():
    return _zone(20)


@lru_cache(maxsize=None)
def _runs(kind: str) -> control.Runs:
    f = _frame()
    rows = np.zeros(len(f), dtype=bool)
    rows[400:] = True
    return control.runs(f, rows, H, 8, kind)


def _config(st: str, cn: str, kind: str):
    cs, ctrl = CONTROLLERS[cn]
    return st, _thermal(st, kind), kind, ctrl, cs, _runs(kind)


def _same(a: np.ndarray, b: np.ndarray) -> None:
    assert a.dtype == b.dtype == np.float64
    assert a.shape == b.shape
    assert np.array_equal(a, b)
    assert a.tobytes() == b.tobytes()


def _sim(st, p, kind, ctrl, cs, r, tl) -> TimelineResult:
    return simulate_timeline(st, p, kind, ctrl, r, tl, controller_structure=cs)


def _per_run_delta(kind, p, ctrl, r):
    return -control.run_mode(kind, p, r, ctrl)[:, 0]          # as control_training.whatif_zone: -m0


INTERVENTIONS = {
    "none": {},
    "sp_up": {"sp_delta": 1.0},
    "sp_down": {"sp_delta": -1.0},
    "sp_per_run": {"sp_delta": "per_run"},
    "scale_0": {"u_scale": 0.0},
    "scale_half": {"u_scale": 0.5},
    "scale_1": {"u_scale": 1.0},
    "off": {"valve_off": True},
    "sp_and_scale": {"sp_delta": -1.0, "u_scale": 0.5},
    "sp_and_off": {"sp_delta": 1.0, "valve_off": True},
    "scale_above_1": {"u_scale": 1.5},       # mechanical equivalence only: no meaning is implied (D5, 2b.2)
    "scale_negative": {"u_scale": -0.5},     # likewise
}


def _resolve(kw, kind, p, ctrl, r):
    if kw.get("sp_delta") == "per_run":
        return {**kw, "sp_delta": _per_run_delta(kind, p, ctrl, r)}
    return kw


# ---------------------------------------------------------------- independent scalar reference

def _reference(structure, p, kind, ctrl, r, tl):
    """Per run, plain Python floats, from the documented equations (control.py module docstring; rc.py):
    mode m = +1 heating / -1 cooling (mixed: +1 below the switch-over Trm* = -c/d, else -1); the integral
    resets when the mode changes; e = m (sp + delta - T); v = u0 + kp e + ki I; command = clip(v, 0, 1);
    conditional integration I += e dt (dt = 0.25 h) while unsaturated or unwinding, |ki I| <= 1; the
    delivered valve state follows u = u + alpha (command - u) (alpha absent or >= 1: u = command) from the
    measured start valve, and the integral starts from the measured start valve and the unshifted start
    setpoint. Delivered heat q = (0 if off else u_state * scale) (c + d Trm); 1R1C:
    T += a(To - T) + b I_sol + q + e; 2R2C: the valve heat enters the mass node, which starts from the
    72-h warm-up. Returns T, the delivered valve, the valve state and the integral after each step."""
    seg = r.seg
    S, Hh = seg.To.shape
    kp, ki, u0 = ctrl["kp"], ctrl["ki"], ctrl["u0"]
    alpha = ctrl.get("alpha", 1.0)
    out = {name: np.empty((S, Hh)) for name in ("T", "u", "valve", "I")}

    def mode_of(trm: float) -> float:
        if kind == "heating":
            return 1.0
        if kind == "cooling":
            return -1.0
        return 1.0 if trm < -p["c"] / p["d"] else -1.0

    def clip(x: float, lo: float, hi: float) -> float:
        return lo if x < lo else hi if x > hi else x

    for s in range(S):
        T = float(seg.T0[s])
        Tm = None
        if structure == "2r2c":
            Tm = float(seg.Tw[s, 0])
            for j in range(seg.Tw.shape[1]):
                Tm = Tm + p["g"] * (float(seg.Tw[s, j]) - Tm) + float(seg.uw[s, j]) * (
                    p["c"] + p["d"] * float(seg.Trmw[s, j]))
        m_prev = mode_of(float(seg.Trm[s, 0]))
        I = 0.0
        if ki > 0:
            e0 = m_prev * (float(r.sp[s, 0]) - float(r.Tr[s, 0]))
            I = clip((float(seg.u[s, 0]) - u0 - kp * e0) / ki, -1.0 / ki, 1.0 / ki)
        state = float(seg.u[s, 0])
        for k in range(Hh):
            m = mode_of(float(seg.Trm[s, k]))
            if m != m_prev:
                I = 0.0
            m_prev = m
            e = m * ((float(r.sp[s, k]) + float(tl.sp_delta[s, k])) - T)
            v = u0 + kp * e + ki * I
            command = clip(v, 0.0, 1.0)
            if ki > 0:
                if (0 < v < 1) or (v >= 1 and e < 0) or (v <= 0 and e > 0):
                    I = I + e * 0.25
                I = clip(I, -1.0 / ki, 1.0 / ki)
            state = command if alpha >= 1.0 else state + alpha * (command - state)
            u = 0.0 if tl.valve_off[s, k] else state * float(tl.u_scale[s, k])
            q = u * (p["c"] + p["d"] * float(seg.Trm[s, k]))
            if structure == "1r1c":
                T = T + p["a"] * (float(seg.To[s, k]) - T) + p["b"] * float(seg.I[s, k]) + q + p["e"]
            else:
                T_next = T + p["a"] * (float(seg.To[s, k]) - T) + p["f"] * (Tm - T) + p["b"] * float(seg.I[s, k]) \
                    + p["e"]
                Tm = Tm + p["g"] * (T - Tm) + q
                T = T_next
            out["T"][s, k], out["u"][s, k], out["valve"][s, k], out["I"][s, k] = T, u, state, I
    return out


def _changing(S: int, Hh: int, seed: int = 11) -> Timeline:
    """Several changes per run over one horizon: setpoint steps (also at step 0), scale changes and
    off windows of different lengths, including windows at the first and last step."""
    rng = np.random.default_rng(seed)
    sp = np.zeros((S, Hh))
    scale = np.ones((S, Hh))
    off = np.zeros((S, Hh), dtype=bool)
    for s in range(S):
        for a, b, d in ((0, 10, 0.5), (30, 50, -1.5), (70, Hh, 1.0)):
            sp[s, a:b] = d
        cuts = np.sort(rng.choice(np.arange(1, Hh), size=4, replace=False))
        for i, (a, b) in enumerate(zip([0, *cuts], [*cuts, Hh])):
            scale[s, a:b] = (1.0, 0.5, 0.25, 0.75, 0.0)[i]
        w = int(rng.integers(1, 12))
        start = int(rng.integers(0, Hh - w))
        off[s, start:start + w] = True
    off[:, 0] = off[:, 0] | (np.arange(S) % 5 == 0)
    off[:, Hh - 1] = off[:, Hh - 1] | (np.arange(S) % 7 == 0)
    return Timeline(sp_delta=sp, u_scale=scale, valve_off=off)


# ---------------------------------------------------------------- A: exact equivalence with closed_loop

@pytest.mark.parametrize("name", list(INTERVENTIONS))
@pytest.mark.parametrize("st,cn,kind", CONFIGS)
def test_a_constant_timeline_is_byte_identical_to_closed_loop(st, cn, kind, name):
    st, p, kind, ctrl, cs, r = _config(st, cn, kind)
    kw = _resolve(INTERVENTIONS[name], kind, p, ctrl, r)
    S, Hh = r.seg.To.shape
    T_cl, u_cl = control.closed_loop(st, p, kind, ctrl, r, **kw)
    res = _sim(st, p, kind, ctrl, cs, r, Timeline.constant(S, Hh, **kw))
    _same(res.T, T_cl)
    _same(res.u, u_cl)


def test_a_the_fixture_exercises_what_equivalence_must_cover():
    """The synthetic runs cross the mixed switch-over within runs (integral resets), saturate the valve,
    and the lagged and instant valves differ: the equivalence cases are not vacuous."""
    r = _runs("mixed")
    m = control.run_mode("mixed", THERMAL, r, TRUE_PI)
    assert len(r) > 100 and (m[:, 1:] != m[:, :-1]).any() and (m == 1).any() and (m == -1).any()
    _, u_pi = control.closed_loop("1r1c", THERMAL, "mixed", TRUE_PI, r)
    assert (u_pi == 0).any() and (u_pi == 1).any() and ((u_pi > 0) & (u_pi < 1)).any()
    _, u_lag = control.closed_loop("1r1c", THERMAL, "mixed", TRUE_P_LAG, r)
    _, u_inst = control.closed_loop("1r1c", THERMAL, "mixed", TRUE_P, r)
    assert not np.array_equal(u_lag, u_inst)


@pytest.mark.parametrize("st", list(THERMALS))
def test_a_read_only_mappings_give_the_same_bytes(st):
    """Bundle views hold parameters as read-only mappings (bundle_validation._frozen)."""
    p = THERMALS[st]
    r = _runs("mixed")
    S, Hh = r.seg.To.shape
    for cs, ctrl in CONTROLLERS.values():
        tl = Timeline.constant(S, Hh, sp_delta=-1.0, u_scale=0.5)
        a = _sim(st, p, "mixed", ctrl, cs, r, tl)
        b = _sim(st, MappingProxyType(dict(p)), "mixed", MappingProxyType(dict(ctrl)), cs, r, tl)
        T_cl, u_cl = control.closed_loop(st, p, "mixed", ctrl, r, sp_delta=-1.0, u_scale=0.5)
        _same(a.T, b.T)
        _same(a.u, b.u)
        _same(b.T, T_cl)
        _same(b.u, u_cl)


@pytest.mark.parametrize("st", list(THERMALS))
def test_a_no_runs_gives_empty_results_like_closed_loop(st):
    r = control.subset(_runs("mixed"), np.zeros(len(_runs("mixed")), dtype=bool))
    assert len(r) == 0
    T_cl, u_cl = control.closed_loop(st, THERMALS[st], "mixed", TRUE_PI, r, sp_delta=1.0)
    res = _sim(st, THERMALS[st], "mixed", TRUE_PI, "pi", r, Timeline.constant(0, H, sp_delta=1.0))
    assert res.T.shape == res.u.shape == (0, H)
    _same(res.T, T_cl)
    _same(res.u, u_cl)


# ---------------------------------------------------------------- B: timeline validation

def _arrays(S=3, Hh=4):
    return {"sp_delta": np.zeros((S, Hh)), "u_scale": np.ones((S, Hh)), "valve_off": np.zeros((S, Hh), dtype=bool)}


def test_b_valid_timeline_is_copied_float64_and_read_only():
    src = _arrays()
    src["sp_delta"] = np.arange(12, dtype=np.int64).reshape(3, 4)
    src["u_scale"] = np.full((3, 4), 0.5, dtype=np.float32)
    tl = Timeline(**src)
    assert tl.shape == (3, 4)
    assert tl.sp_delta.dtype == tl.u_scale.dtype == np.float64 and tl.valve_off.dtype == np.bool_
    for name in ("sp_delta", "u_scale", "valve_off"):
        a = getattr(tl, name)
        assert not a.flags.writeable and not np.shares_memory(a, src[name])
        with pytest.raises(ValueError):
            a[0, 0] = 1
    src["sp_delta"][0, 0] = 99
    src["valve_off"][0, 0] = True
    assert tl.sp_delta[0, 0] == 0.0 and not tl.valve_off[0, 0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        tl.u_scale = np.zeros((3, 4))


def test_b_u_scale_has_no_range_only_finiteness():
    """2b.1 settles no action semantics: any finite factor is accepted (range and meaning: D5, 2b.2)."""
    for value in (-3.0, 0.0, 1.0, 2.5, 1e6):
        a = _arrays()
        a["u_scale"] = np.full((3, 4), value)
        assert Timeline(**a).u_scale[0, 0] == value


@pytest.mark.parametrize("field", ["sp_delta", "u_scale"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_b_non_finite_values_are_refused(field, bad):
    a = _arrays()
    a[field] = a[field].copy()
    a[field][1, 2] = bad
    with pytest.raises(ValueError, match="finite"):
        Timeline(**a)


@pytest.mark.parametrize("field", ["sp_delta", "u_scale", "valve_off"])
@pytest.mark.parametrize("value", [
    [[0.0, 0.0]], 0.0, None, (0.0,), "0",
])
def test_b_non_arrays_are_refused(field, value):
    a = _arrays()
    a[field] = value
    with pytest.raises(TypeError):
        Timeline(**a)


@pytest.mark.parametrize("field", ["sp_delta", "u_scale"])
@pytest.mark.parametrize("dtype", [bool, object, complex, "U3", "datetime64[s]", np.longdouble])
def test_b_non_real_dtypes_are_refused(field, dtype):
    a = _arrays()
    a[field] = np.zeros((3, 4), dtype=dtype)
    if dtype is np.longdouble and np.dtype(np.longdouble).itemsize == 8:
        pytest.skip("longdouble is float64 on this platform")
    with pytest.raises(TypeError):
        Timeline(**a)


@pytest.mark.parametrize("dtype", [np.float64, np.int64, np.uint8, object])
def test_b_valve_off_must_be_bool(dtype):
    a = _arrays()
    a["valve_off"] = np.zeros((3, 4), dtype=dtype)
    with pytest.raises(TypeError, match="bool"):
        Timeline(**a)


def test_b_integers_that_do_not_convert_exactly_are_refused():
    a = _arrays()
    a["sp_delta"] = np.full((3, 4), 2 ** 53 + 1, dtype=np.int64)
    with pytest.raises(ValueError, match="exactly"):
        Timeline(**a)


@pytest.mark.parametrize("shapes", [
    ((3,), (3,), (3,)),                     # 1-D
    ((3, 4, 1), (3, 4, 1), (3, 4, 1)),      # 3-D
    ((3, 0), (3, 0), (3, 0)),               # no steps
    ((3, 4), (3, 5), (3, 4)),               # misaligned fields
    ((3, 4), (3, 4), (2, 4)),
])
def test_b_bad_shapes_are_refused(shapes):
    a = {"sp_delta": np.zeros(shapes[0]), "u_scale": np.ones(shapes[1]), "valve_off": np.zeros(shapes[2], dtype=bool)}
    with pytest.raises(ValueError):
        Timeline(**a)


def test_b_constant_mirrors_closed_loop_arguments_and_refuses_bad_ones():
    tl = Timeline.constant(2, 3, sp_delta=np.array([1.0, -2.0]), u_scale=0.5, valve_off=True)
    _same(tl.sp_delta, np.array([[1.0, 1.0, 1.0], [-2.0, -2.0, -2.0]]))
    _same(tl.u_scale, np.full((2, 3), 0.5))
    assert tl.valve_off.all() and not tl.sp_delta.flags.writeable
    tl0 = Timeline.constant(2, 3)
    assert (tl0.sp_delta == 0).all() and (tl0.u_scale == 1).all() and not tl0.valve_off.any()
    for kw, err in (({"sp_delta": np.zeros(3)}, ValueError), ({"sp_delta": np.zeros((2, 1))}, ValueError),
                    ({"sp_delta": np.nan}, ValueError), ({"u_scale": np.inf}, ValueError),
                    ({"u_scale": True}, TypeError), ({"sp_delta": "1"}, TypeError), ({"valve_off": 1}, TypeError),
                    ({"valve_off": np.bool_(True)}, TypeError), ({"u_scale": np.array([0.5, 0.5])}, TypeError)):
        with pytest.raises(err):
            Timeline.constant(2, 3, **kw)
    for args, err in (((2, 0), ValueError), ((-1, 3), ValueError), ((2.0, 3), TypeError), ((2, True), TypeError)):
        with pytest.raises(err):
            Timeline.constant(*args)


@pytest.mark.parametrize("delta", [(0, 1), (0, -1), (1, 0), (-1, 0)])
def test_b_timeline_must_match_the_runs_exactly(delta):
    r = _runs("mixed")
    S, Hh = r.seg.To.shape
    tl = Timeline.constant(S + delta[0], Hh + delta[1])
    with pytest.raises(ValueError, match="shape"):
        _sim("1r1c", THERMAL, "mixed", TRUE_PI, "pi", r, tl)


def test_b_a_one_run_timeline_is_not_broadcast():
    r = _runs("mixed")
    with pytest.raises(ValueError, match="shape"):
        _sim("1r1c", THERMAL, "mixed", TRUE_PI, "pi", r, Timeline.constant(1, r.seg.To.shape[1]))


@pytest.mark.parametrize("k", [0, -1])
def test_b_changes_at_the_first_and_last_step_apply_there_only(k):
    st, p, kind, ctrl, cs, r = _config("1r1c", "pi", "mixed")
    S, Hh = r.seg.To.shape
    base = _sim(st, p, kind, ctrl, cs, r, Timeline.constant(S, Hh))
    off = np.zeros((S, Hh), dtype=bool)
    off[:, k] = True
    res = _sim(st, p, kind, ctrl, cs, r, Timeline(np.zeros((S, Hh)), np.ones((S, Hh)), off))
    assert (res.u[:, k] == 0).all()
    col = np.arange(Hh)[k]
    _same(res.T[:, :col], base.T[:, :col])
    _same(res.u[:, :col], base.u[:, :col])
    assert not np.array_equal(res.T[:, col], base.T[:, col])


# ---------------------------------------------------------------- C: changing controls

def _sp_timeline(S, Hh, D):
    return Timeline(sp_delta=D, u_scale=np.ones((S, Hh)), valve_off=np.zeros((S, Hh), dtype=bool))


@pytest.mark.parametrize("st,cn,kind", CONFIGS)
def test_c_changing_setpoint_equals_closed_loop_on_the_shifted_setpoint(st, cn, kind):
    """With sp_delta[:, 0] == 0, a setpoint timeline is closed_loop on runs whose setpoint is shifted:
    both read the integral start from the same step-0 setpoint. Steps at 1, mid-horizon, the last step,
    several per run, and a per-run random profile."""
    st, p, kind, ctrl, cs, r = _config(st, cn, kind)
    S, Hh = r.seg.To.shape
    rng = np.random.default_rng(5)
    profiles = []
    for k in (1, Hh // 2, Hh - 1):
        D = np.zeros((S, Hh))
        D[:, k:] = -2.0
        profiles.append(D)
    D = np.zeros((S, Hh))
    D[:, 10:30], D[:, 30:60], D[:, 60:] = 1.5, -1.0, 0.25
    profiles.append(D)
    D = np.round(rng.normal(0, 1.5, (S, Hh)), 2)
    D[:, 0] = 0.0
    profiles.append(D)
    for D in profiles:
        T_cl, u_cl = control.closed_loop(st, p, kind, ctrl, dataclasses.replace(r, sp=r.sp + D))
        res = _sim(st, p, kind, ctrl, cs, r, _sp_timeline(S, Hh, D))
        _same(res.T, T_cl)
        _same(res.u, u_cl)


@pytest.mark.parametrize("K", [1, 30, H - 1])
@pytest.mark.parametrize("st,cn,kind", CONFIGS)
def test_c_steps_before_a_change_equal_closed_loop_with_the_inputs_held(st, cn, kind, K):
    """Causality: a change at step K leaves steps 0..K-1 as closed_loop with the earlier inputs, and the
    delivered valve changes at K itself."""
    st, p, kind, ctrl, cs, r = _config(st, cn, kind)
    S, Hh = r.seg.To.shape
    sp = np.full((S, Hh), -1.0)
    scale = np.full((S, Hh), 0.5)
    off = np.zeros((S, Hh), dtype=bool)
    sp[:, K:], scale[:, K:], off[:, K + 1:] = 2.0, 0.25, True
    res = _sim(st, p, kind, ctrl, cs, r, Timeline(sp, scale, off))
    T_cl, u_cl = control.closed_loop(st, p, kind, ctrl, r, sp_delta=-1.0, u_scale=0.5)
    _same(res.T[:, :K], T_cl[:, :K])
    _same(res.u[:, :K], u_cl[:, :K])
    assert not np.array_equal(res.u[:, K], u_cl[:, K])                 # the change acts at step K
    if st == "1r1c":
        assert not np.array_equal(res.T[:, K], T_cl[:, K])
    else:   # 2R2C: valve heat enters the mass node, so the air temperature responds one step later
        _same(res.T[:, K], T_cl[:, K])


def _trace(st, p, kind, ctrl, r, tl):
    T, u, (valve, integral) = stl._loop(st, p, kind, ctrl, r, tl, trace=True)
    return T, u, valve, integral


@pytest.mark.parametrize("st,cn,kind", CONFIGS)
def test_c_changing_controls_match_the_independent_scalar_reference(st, cn, kind):
    """Scale changes, off windows (also at the first and last step) and setpoint steps (also at step 0)
    in one horizon: temperature, delivered valve, valve state and integral equal the per-run scalar
    loop, which never resets its states at a timeline change."""
    st, p, kind, ctrl, cs, r = _config(st, cn, kind)
    S, Hh = r.seg.To.shape
    tl = _changing(S, Hh)
    ref = _reference(st, p, kind, ctrl, r, tl)
    res = _sim(st, p, kind, ctrl, cs, r, tl)
    T, u, valve, integral = _trace(st, p, kind, ctrl, r, tl)
    _same(res.T, ref["T"])
    _same(res.u, ref["u"])
    _same(T, res.T)
    _same(u, res.u)
    _same(valve, ref["valve"])
    _same(integral, ref["I"])


@pytest.mark.parametrize("st", list(THERMALS))
@pytest.mark.parametrize("cn", list(CONTROLLERS))
def test_c_constant_timelines_also_match_the_scalar_reference(st, cn):
    """The scalar reference reproduces closed_loop itself (so it is a reference, not a second copy of the
    simulator): mixed valve, with and without interventions."""
    st, p, kind, ctrl, cs, r = _config(st, cn, "mixed")
    S, Hh = r.seg.To.shape
    for kw in ({}, {"sp_delta": -1.0, "u_scale": 0.5}, {"valve_off": True}):
        ref = _reference(st, p, kind, ctrl, r, Timeline.constant(S, Hh, **kw))
        T_cl, u_cl = control.closed_loop(st, p, kind, ctrl, r, **kw)
        _same(ref["T"], T_cl)
        _same(ref["u"], u_cl)


@pytest.mark.parametrize("st", list(THERMALS))
@pytest.mark.parametrize("cn", ["p_lag", "pi_lag", "pi"])
def test_c_scaling_and_off_act_on_delivered_heat_only(st, cn):
    """While off, the delivered valve is exactly 0 and outside it is exactly state x scale; the valve
    state and the integral run on through the window (they are not held, zeroed or restarted from the
    measured start valve when it ends)."""
    st, p, kind, ctrl, cs, r = _config(st, cn, "mixed")
    S, Hh = r.seg.To.shape
    off = np.zeros((S, Hh), dtype=bool)
    off[:, 20:40] = True
    scale = np.ones((S, Hh))
    scale[:, 50:70] = 0.5
    tl = Timeline(np.zeros((S, Hh)), scale, off)
    T, u, valve, integral = _trace(st, p, kind, ctrl, r, tl)
    assert (u[:, 20:40] == 0).all() and u[:, 20:40].tobytes() == np.zeros((S, 20)).tobytes()
    outside = ~off
    _same(u[outside], (valve * scale)[outside])
    # scale 0.5 is a power of two: the public output alone recovers the valve state exactly
    _same(_sim(st, p, kind, ctrl, cs, r, tl).u[:, 50:70] / 0.5, valve[:, 50:70])
    # the valve state keeps following the controller during the window: it is not constant there
    assert (valve[:, 20:40] != valve[:, 20:21]).any()
    # exact continuity of both states across the window edges is checked against the scalar reference
    ref = _reference(st, p, kind, ctrl, r, tl)
    _same(valve, ref["valve"])
    _same(integral, ref["I"])
    if ctrl["ki"] > 0:
        assert (integral[:, 20:40] != 0).any()                        # integrating while off (closed_loop)


def test_c_off_window_rebound_is_reproduced_not_changed():
    """closed_loop's documented behaviour: the controller keeps integrating while the valve is off, so
    after the window the delivered valve can exceed the uninterrupted one. Reproduced, not corrected."""
    st, p, kind, ctrl, cs, r = _config("1r1c", "pi", "heating")
    S, Hh = r.seg.To.shape
    off = np.zeros((S, Hh), dtype=bool)
    off[:, 10:40] = True
    tl = Timeline(np.zeros((S, Hh)), np.ones((S, Hh)), off)
    base = _sim(st, p, kind, ctrl, cs, r, Timeline.constant(S, Hh))
    res = _sim(st, p, kind, ctrl, cs, r, tl)
    ref = _reference(st, p, kind, ctrl, r, tl)
    _same(res.u, ref["u"])
    assert (res.u[:, 40] > base.u[:, 40]).any()


# ---------------------------------------------------------------- D: determinism and no mutation

def _snapshot(r, p, ctrl, tl):
    seg = {f.name: copy.deepcopy(getattr(r.seg, f.name)) for f in dataclasses.fields(r.seg)}
    runs = {f.name: copy.deepcopy(getattr(r, f.name)) for f in dataclasses.fields(r) if f.name != "seg"}
    arrays = [a.copy() for a in (tl.sp_delta, tl.u_scale, tl.valve_off)]
    return seg, runs, copy.deepcopy(dict(p)), copy.deepcopy(dict(ctrl)), arrays


def _assert_snapshot(snap, r, p, ctrl, tl):
    seg, runs, p0, c0, arrays = snap
    for name, value in seg.items():
        cur = getattr(r.seg, name)
        assert cur.dtype == value.dtype and cur.tobytes() == value.tobytes(), name
    for name, value in runs.items():
        cur = getattr(r, name)
        assert (cur is None and value is None) or (cur.dtype == value.dtype and cur.tobytes() == value.tobytes()), name
    assert dict(p) == p0 and dict(ctrl) == c0
    for a, b in zip((tl.sp_delta, tl.u_scale, tl.valve_off), arrays):
        assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("st", list(THERMALS))
@pytest.mark.parametrize("cn", list(CONTROLLERS))
def test_d_repeated_calls_are_identical_and_inputs_are_untouched(st, cn):
    st, p, kind, ctrl, cs, r = _config(st, cn, "mixed")
    S, Hh = r.seg.To.shape
    tl = _changing(S, Hh, seed=2)
    snap = _snapshot(r, p, ctrl, tl)
    first = _sim(st, p, kind, ctrl, cs, r, tl)
    second = _sim(st, p, kind, ctrl, cs, r, tl)
    third = _sim(st, p, kind, ctrl, cs, r, Timeline(tl.sp_delta.copy(), tl.u_scale.copy(), tl.valve_off.copy()))
    for other in (second, third):
        _same(first.T, other.T)
        _same(first.u, other.u)
    _assert_snapshot(snap, r, p, ctrl, tl)
    assert first.T is not second.T and not np.shares_memory(first.T, second.T)


def test_d_results_are_read_only_and_frozen():
    st, p, kind, ctrl, cs, r = _config("2r2c", "pi_lag", "mixed")
    S, Hh = r.seg.To.shape
    res = _sim(st, p, kind, ctrl, cs, r, Timeline.constant(S, Hh))
    assert [f.name for f in dataclasses.fields(TimelineResult)] == ["T", "u"]     # no internal state exposed
    for a in (res.T, res.u):
        assert not a.flags.writeable and a.shape == (S, Hh) and a.dtype == np.float64
        with pytest.raises(ValueError):
            a[0, 0] = 0.0
        assert not np.shares_memory(a, r.seg.u) and not np.shares_memory(a, r.seg.T0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.T = np.zeros((S, Hh))


def test_d_closed_loop_inputs_are_untouched_by_the_reference_runs():
    """The shifted-setpoint oracle copies the runs; the shared fixture stays as built."""
    r = _runs("mixed")
    before = r.sp.copy()
    S, Hh = r.seg.To.shape
    D = np.ones((S, Hh))
    D[:, 0] = 0
    control.closed_loop("1r1c", THERMAL, "mixed", TRUE_PI, dataclasses.replace(r, sp=r.sp + D))
    assert r.sp.tobytes() == before.tobytes()


# ---------------------------------------------------------------- E: refusals, purity, no I/O

def _call(**over):
    args = {"structure": "1r1c", "thermal": THERMAL, "kind": "mixed", "ctrl": TRUE_PI, "r": _runs("mixed"),
            "controller_structure": "pi"}
    args.update(over)
    S, Hh = args["r"].seg.To.shape if isinstance(args["r"], control.Runs) else (1, 1)
    tl = Timeline.constant(S, Hh)
    return simulate_timeline(args["structure"], args["thermal"], args["kind"], args["ctrl"], args["r"], tl,
                             controller_structure=args["controller_structure"])


@pytest.mark.parametrize("cs,ctrl", [
    ("pi", {**TRUE_PI, "ref": 21.0}),                       # constant-reference variant (evidence only)
    ("pi", {**TRUE_PI, "meter_mode": 1.0}),                 # R2 (m2.2)
    ("pi", {**TRUE_PI, "closure_gate": 1.0}),               # R3
    ("p", {"kp": 0.5, "ki": 0.1, "u0": 0.1}),               # p with a fitted integral
    ("pi", {"kp": 0.4, "ki": 0.15, "u0": 0.1}),             # pi with a fitted offset
    ("p_lag", TRUE_P),                                      # lag structure without alpha
    ("p", TRUE_P_LAG),                                      # alpha on an instant structure
    ("pi", {"kp": 0.4, "ki": 0.15}),                        # missing key
    ("pi", {**TRUE_PI, "kd": 0.0}),                         # unknown key
    ("p_lag", {**TRUE_P_LAG, "alpha": 0.004}),              # out of control.BOUNDS
    ("p_lag", {**TRUE_P_LAG, "alpha": 1.01}),
    ("pi", {**TRUE_PI, "kp": 5.01}),
    ("pi", {**TRUE_PI, "ki": 2.01}),
    ("p", {**TRUE_P, "kp": -0.01}),
    ("p", {**TRUE_P, "u0": 1.01}),
    ("pi", {**TRUE_PI, "kp": float("nan")}),
    ("pid", TRUE_PI),                                       # unknown controller structure
    (None, TRUE_PI),
])
def test_e_unsupported_controllers_are_refused(cs, ctrl):
    with pytest.raises(ValueError):
        _call(ctrl=ctrl, controller_structure=cs)


@pytest.mark.parametrize("ctrl", [
    {"kp": 0.4, "ki": 0.15, "u0": 0},                       # int, as bundle_validation._real refuses
    {"kp": np.float64(0.4), "ki": 0.15, "u0": 0.0},         # numpy scalar
    {"kp": True, "ki": 0.15, "u0": 0.0},
    {"kp": "0.4", "ki": 0.15, "u0": 0.0},
])
def test_e_controller_values_must_be_python_floats(ctrl):
    with pytest.raises(TypeError):
        _call(ctrl=ctrl)
    with pytest.raises(TypeError):
        _call(ctrl=[("kp", 0.4)])


@pytest.mark.parametrize("cs,ctrl", [
    ("p", {"kp": 0.0, "ki": 0.0, "u0": 0.0}), ("p", {"kp": 5.0, "ki": 0.0, "u0": 1.0}),
    ("pi", {"kp": 0.0, "ki": 2.0, "u0": 0.0}), ("p_lag", {"kp": 0.5, "ki": 0.0, "u0": 0.1, "alpha": 0.005}),
    ("pi_lag", {"kp": 0.4, "ki": 0.15, "u0": 0.0, "alpha": 1.0}),
])
def test_e_controllers_on_their_bounds_are_accepted_and_exact(cs, ctrl):
    r = _runs("mixed")
    S, Hh = r.seg.To.shape
    res = _call(ctrl=ctrl, controller_structure=cs)
    T_cl, u_cl = control.closed_loop("1r1c", THERMAL, "mixed", ctrl, r)
    _same(res.T, T_cl)
    _same(res.u, u_cl)
    assert res.T.shape == (S, Hh)


def test_e_pi_with_zero_integral_gain_is_accepted_as_the_repository_accepts_it():
    """bundle_validation._controller fixes only the unfitted parameter (u0 for 'pi'); ki == 0 is in
    control.BOUNDS. The structure is the caller's, never inferred from the values."""
    ctrl = {"kp": 0.4, "ki": 0.0, "u0": 0.0}
    res = _call(ctrl=ctrl, controller_structure="pi")
    _same(res.T, control.closed_loop("1r1c", THERMAL, "mixed", ctrl, _runs("mixed"))[0])


@pytest.mark.parametrize("over,err", [
    ({"structure": "3r3c"}, ValueError),
    ({"structure": "2r2c"}, ValueError),                               # 1R1C parameters for 2R2C
    ({"thermal": {**THERMAL, "f": 0.1}}, ValueError),
    ({"thermal": {k: v for k, v in THERMAL.items() if k != "e"}}, ValueError),
    ({"thermal": {**THERMAL, "a": float("inf")}}, ValueError),
    ({"thermal": {**THERMAL, "a": 1}}, TypeError),
    ({"thermal": list(THERMAL.items())}, TypeError),
    ({"kind": None}, ValueError),
    ({"kind": "radiator"}, ValueError),
    ({"thermal": {**THERMAL, "d": 0.0}}, ValueError),                  # mixed valve without a switch-over
    ({"thermal": {**THERMAL, "d": 0.04}}, ValueError),
    ({"r": "runs"}, TypeError),
])
def test_e_unsupported_thermal_inputs_are_refused(over, err):
    with pytest.raises(err):
        _call(**over)


@pytest.mark.parametrize("kind", ["heating", "cooling"])
def test_e_single_mode_valves_need_no_switch_over(kind):
    p = _thermal("1r1c", kind)
    r = _runs(kind)
    res = _call(thermal=p, kind=kind, r=r)
    _same(res.T, control.closed_loop("1r1c", p, kind, TRUE_PI, r)[0])


def _few_runs(kind: str) -> control.Runs:
    r = _runs(kind)
    keep = np.zeros(len(r), dtype=bool)
    keep[:6] = True
    return control.subset(r, keep)


BOUND_CASES = [(st, kind, name) for st in rc.STRUCTURES for kind in KINDS for name in rc.NAMES[st]]


def _bounds(st: str, kind: str, name: str) -> tuple[float, float]:
    lo, hi = rc.bounds(rc.NAMES[st], kind)
    i = rc.NAMES[st].index(name)
    return float(lo[i]), float(hi[i])


@pytest.mark.parametrize("st,kind,name", BOUND_CASES)
def test_e_thermal_parameters_outside_their_bounds_are_refused(st, kind, name):
    """Every parameter of both structures, for every valve kind, just and well outside rc.bounds
    (c narrowed per valve kind), as bundle_validation._thermal_params refuses it."""
    lo, hi = _bounds(st, kind, name)
    r = _few_runs(kind)
    tl = Timeline.constant(*r.seg.To.shape)
    for value in (float(np.nextafter(lo, -np.inf)), lo - 1.0, float(np.nextafter(hi, np.inf)), hi + 1.0):
        with pytest.raises(ValueError, match="out of bounds"):
            _sim(st, {**_thermal(st, kind), name: value}, kind, TRUE_PI, "pi", r, tl)


@pytest.mark.parametrize("st,kind,name", BOUND_CASES)
def test_e_thermal_parameters_on_their_bounds_are_accepted_and_exact(st, kind, name):
    """Bounds are inclusive; on each bound the result is byte-identical to closed_loop. On a mixed valve
    d = 0 is within bounds but gives no switch-over, which stays refused (closed_loop cannot run it); on a
    single-mode valve d is unfitted, so its lower bound is refused and only d = 0 is accepted."""
    lo, hi = _bounds(st, kind, name)
    r = _few_runs(kind)
    S, Hh = r.seg.To.shape
    for value in (lo, hi):
        p = {**_thermal(st, kind), name: value}
        if kind != "mixed" and name == "d" and value != 0.0:
            with pytest.raises(ValueError, match="unfitted"):
                _sim(st, p, kind, TRUE_PI, "pi", r, Timeline.constant(S, Hh))
            continue
        if kind == "mixed" and control.switch_over(kind, p) is None:
            assert name == "d" and value == 0.0
            with pytest.raises(ValueError, match="switch-over"):
                _sim(st, p, kind, TRUE_PI, "pi", r, Timeline.constant(S, Hh))
            continue
        res = _sim(st, p, kind, TRUE_PI, "pi", r, Timeline.constant(S, Hh, sp_delta=-1.0, u_scale=0.5))
        T_cl, u_cl = control.closed_loop(st, p, kind, TRUE_PI, r, sp_delta=-1.0, u_scale=0.5)
        _same(res.T, T_cl)
        _same(res.u, u_cl)


@pytest.mark.parametrize("kind,accepted,refused", [
    ("heating", (0.0, 0.6, 3.0), (-0.6, -1e-12, 3.0000001)),
    ("cooling", (-3.0, -0.6, 0.0), (0.6, 1e-12, -3.0000001)),
    ("mixed", (-3.0, -0.6, 0.0, 0.6, 3.0), (-3.0000001, 3.0000001)),
])
def test_e_valve_coefficient_c_bounds_follow_the_valve_kind(kind, accepted, refused):
    """rc.bounds: c in [0, 3] for a heating valve, [-3, 0] for a cooling valve, [-3, 3] for a mixed one."""
    r = _few_runs(kind)
    tl = Timeline.constant(*r.seg.To.shape)
    for c in accepted:
        _sim("1r1c", {**_thermal("1r1c", kind), "c": c}, kind, TRUE_PI, "pi", r, tl)
    for c in refused:
        with pytest.raises(ValueError, match="out of bounds"):
            _sim("1r1c", {**_thermal("1r1c", kind), "c": c}, kind, TRUE_PI, "pi", r, tl)


@pytest.mark.parametrize("st,kind,name", BOUND_CASES)
def test_e_thermal_bounds_agree_with_bundle_validation(st, kind, name):
    """Accept/refuse on and around each bound as bundle_validation._thermal_params does, including the
    unfitted d (exactly 0) of a single-mode valve."""
    lo, hi = _bounds(st, kind, name)
    for value in (lo, hi, float(np.nextafter(lo, -np.inf)), float(np.nextafter(hi, np.inf))):
        p = {**_thermal(st, kind), name: value}
        bundle_ok = _bundle_accepts(st, p, kind)
        try:
            stl._check_thermal(st, p, kind)
            ours_ok = True
        except ValueError as e:
            ours_ok = "switch-over" in str(e)                         # bounds passed; mixed d = 0 refused later
        assert ours_ok == bundle_ok, (value, bundle_ok)


def _bundle_accepts(st: str, p: dict, kind: str) -> bool:
    from twin import bundle_validation as bv                         # test-side cross-check only
    try:
        bv._thermal_params(p, st, kind)
    except bv._Invalid:
        return False
    return True


D_VALUES = (-0.3, -0.04, -1e-12, -5e-324, -0.0, 0.0, 5e-324, 1e-12, 0.04, 0.3)


@pytest.mark.parametrize("st", list(rc.STRUCTURES))
@pytest.mark.parametrize("kind", ["heating", "cooling"])
def test_e_single_mode_valves_need_d_exactly_zero(st, kind):
    """d (the outdoor dependence of the valve heat) is not fitted on a heating-only or cooling-only valve
    (rc.free_names); the bundle holds it as exactly 0.0 (bundle_validation._thermal_params). Negative
    non-zero d is refused as unfitted, positive d already by rc.bounds; 0.0 (and -0.0, which equals it)
    is accepted and byte-identical to closed_loop. Each decision matches the bundle's."""
    r = _few_runs(kind)
    S, Hh = r.seg.To.shape
    for d in D_VALUES:
        p = {**_thermal(st, kind), "d": d}
        if d == 0.0:
            res = _sim(st, p, kind, TRUE_PI, "pi", r, Timeline.constant(S, Hh, u_scale=0.5))
            T_cl, u_cl = control.closed_loop(st, p, kind, TRUE_PI, r, u_scale=0.5)
            _same(res.T, T_cl)
            _same(res.u, u_cl)
            assert _bundle_accepts(st, p, kind)
        else:
            with pytest.raises(ValueError, match="unfitted" if d < 0 else "out of bounds"):
                _sim(st, p, kind, TRUE_PI, "pi", r, Timeline.constant(S, Hh))
            assert not _bundle_accepts(st, p, kind)


@pytest.mark.parametrize("st", list(rc.STRUCTURES))
def test_e_mixed_valves_keep_a_fitted_d(st):
    """No unfitted-d rule on a mixed valve: any d in [-0.3, 0) is accepted and exact; d = 0 is in bounds
    but gives no switch-over (refused, as before); positive d is out of bounds. The bundle accepts the
    same values, except d = 0, which it admits and the simulator cannot run."""
    r = _few_runs("mixed")
    S, Hh = r.seg.To.shape
    for d in D_VALUES:
        p = {**_thermal(st, "mixed"), "d": d}
        if d < 0:
            res = _sim(st, p, "mixed", TRUE_PI, "pi", r, Timeline.constant(S, Hh, sp_delta=1.0))
            T_cl, u_cl = control.closed_loop(st, p, "mixed", TRUE_PI, r, sp_delta=1.0)
            _same(res.T, T_cl)
            _same(res.u, u_cl)
            assert _bundle_accepts(st, p, "mixed")
        elif d == 0.0:
            with pytest.raises(ValueError, match="switch-over"):
                _sim(st, p, "mixed", TRUE_PI, "pi", r, Timeline.constant(S, Hh))
            assert _bundle_accepts(st, p, "mixed")
        else:
            with pytest.raises(ValueError, match="out of bounds"):
                _sim(st, p, "mixed", TRUE_PI, "pi", r, Timeline.constant(S, Hh))
            assert not _bundle_accepts(st, p, "mixed")


def test_e_non_timeline_and_bad_runs_are_refused():
    r = _runs("mixed")
    S, Hh = r.seg.To.shape
    with pytest.raises(TypeError):
        simulate_timeline("1r1c", THERMAL, "mixed", TRUE_PI, r, _arrays(S, Hh), controller_structure="pi")
    bad = dataclasses.replace(r, sp=r.sp.copy())
    bad.sp[0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _call(r=bad)
    short = dataclasses.replace(r, Tr=r.Tr[:, :-1])
    with pytest.raises(ValueError, match="aligned"):
        _call(r=short)
    warm = dataclasses.replace(r, seg=dataclasses.replace(r.seg, Tw=r.seg.Tw.copy()))
    warm.seg.Tw[0, 0] = np.inf
    _call(r=warm)                                                     # 1R1C reads no warm-up
    with pytest.raises(ValueError, match="finite"):
        _call(r=warm, structure="2r2c", thermal=TWO)


def test_e_errors_carry_no_values():
    with pytest.raises(ValueError) as e:
        _call(ctrl={**TRUE_PI, "kp": 4.25e9})
    assert "4.25" not in str(e.value) and "e+09" not in str(e.value)


NOT_LOADED = ("bm_common.db", "bm_common.registry", "psycopg", "joblib", "sqlalchemy", "requests", "httpx",
              "fastapi", "twin.bundle_validation", "twin.manifest", "twin.verified_loader", "twin.execution_guard",
              "twin.data", "twin.pairing", "twin.training", "twin.control_training", "twin.evaluation",
              "twin.experiments", "twin.main", "twin.worker")


def test_e_import_isolation():
    script = ("import json, sys, twin.scenario_timeline; "
              "print(json.dumps({'file': twin.scenario_timeline.__file__, 'modules': sorted(sys.modules)}))")
    run = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert Path(out["file"]).resolve() == Path(stl.__file__).resolve()
    loaded = set(out["modules"])
    assert not loaded & set(NOT_LOADED), sorted(loaded & set(NOT_LOADED))
    assert {m for m in loaded if m.startswith("twin.")} == {"twin.control", "twin.rc", "twin.scenario_timeline"}


def test_e_a_simulation_opens_no_file_or_socket(monkeypatch):
    st, p, kind, ctrl, cs, r = _config("2r2c", "pi_lag", "mixed")
    S, Hh = r.seg.To.shape
    tl = _changing(S, Hh)
    expected = _sim(st, p, kind, ctrl, cs, r, tl)

    def refuse(*a, **k):
        raise AssertionError("I/O attempted")

    for target, name in ((builtins, "open"), (io, "open"), (os, "open"), (socket, "socket"),
                         (socket, "create_connection")):
        monkeypatch.setattr(target, name, refuse)
    res = _sim(st, p, kind, ctrl, cs, r, tl)
    _same(res.T, expected.T)
    _same(res.u, expected.u)


def test_e_module_names_the_repository_constants():
    from twin import bundle_validation as bv                         # test-side check only
    assert stl.SUPPORTED_KINDS == bv.VALVE_KINDS
    assert stl.CONTROLLER_STRUCTURES == control.STRUCTURES + control.LAG_STRUCTURES
    assert {"meter_mode", "closure_gate"} == set(bv.RESEARCH_FLAGS) <= stl.REFUSED_CONTROLLER_KEYS
    assert stl._CONTROLLER_BASE == bv._CONTROLLER_BASE
    assert len(CONFIGS) == len(rc.STRUCTURES) * len(CONTROLLERS) * len(bv.VALVE_KINDS)

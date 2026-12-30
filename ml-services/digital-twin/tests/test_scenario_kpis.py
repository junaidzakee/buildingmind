"""M3 stage 2b.4: energy and peak KPIs of simulated scenarios (twin.scenario_kpis).

Synthetic only: hand-computed power models and valve heats, and synthetic runs of the 2b.3 builder on the
session database of tests/conftest.py run through the 2b.1 simulator. The KPIs are modelled quantities of
simulated valves; these tests check arithmetic and contracts, never intervention accuracy or savings.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from twin import control
from twin import scenario_kpis as k

QA = np.array([[0.1, -0.2]])                 # zone a: heats, then cools (K per step)
QB = np.array([[0.05, 0.1]])                 # zone b: heats twice
HEAT = {"z-a": QA, "z-b": QB}
SPLIT = k.PowerSpec("split", ("z-a", "z-b"), (2.0, 3.0), 0.0)
POOLED = k.PowerSpec("pooled", ("z-a", "z-b"), (2.0,), 0.5)
PER_ZONE = k.PowerSpec("per_zone", ("z-a", "z-b"), (1.0, 2.0), 0.0)


# ---------------------------------------------------------------- hand-computed values

def test_split_power_energy_and_peak_by_hand():
    # heat per hour: a [0.4, -0.8], b [0.2, 0.4]; step 0: 2 x 0.6 = 1.2 kW; step 1: 2 x 0.4 + 3 x (-0.8) = -1.6 kW
    P = k.building_power(SPLIT, HEAT)
    assert P.shape == (1, 2) and P[0, 0] == pytest.approx(1.2, rel=1e-12) and P[0, 1] == pytest.approx(-1.6, rel=1e-12)
    r = k.kpis(SPLIT, HEAT)
    assert r.energy_kwh == pytest.approx((1.2 + 1.6) * 0.25, rel=1e-12) and r.peak_kw == pytest.approx(1.6, rel=1e-12)
    assert r.energy_basis == "HVAC_THERMAL" and r.cost is None and r.co2_kg is None


def test_pooled_counts_its_offset_at_every_step_and_says_so():
    # step 0: 2 x 0.6 + 0.5 = 1.7; step 1: 2 x (-0.4) + 0.5 = -0.3
    r = k.kpis(POOLED, HEAT)
    assert r.energy_kwh == pytest.approx((1.7 + 0.3) * 0.25, rel=1e-12) and r.peak_kw == pytest.approx(1.7, rel=1e-12)
    assert any("constant offset of 0.500 kW" in n for n in r.notes)
    off = {z: np.zeros((1, 2)) for z in HEAT}
    assert k.kpis(POOLED, off).energy_kwh == pytest.approx(0.5 * 2 * 0.25, rel=1e-12)    # offset only


def test_per_zone_uses_the_model_zone_order():
    # step 0: 1 x 0.4 + 2 x 0.2 = 0.8; step 1: 1 x (-0.8) + 2 x 0.4 = 0
    r = k.kpis(PER_ZONE, HEAT)
    assert r.energy_kwh == pytest.approx(0.8 * 0.25, rel=1e-12) and r.peak_kw == pytest.approx(0.8, rel=1e-12)
    swapped = k.PowerSpec("per_zone", ("z-b", "z-a"), (1.0, 2.0), 0.0)
    assert k.kpis(swapped, HEAT).energy_kwh != r.energy_kwh            # coefficients follow the named zones
    assert k.kpis(PER_ZONE, dict(reversed(list(HEAT.items())))) == r     # mapping order does not matter


def test_offset_free_notes_have_no_offset_caveat():
    r = k.kpis(SPLIT, HEAT)
    assert k.THERMAL_NOTE in r.notes and k.SIMULATED_NOTE in r.notes
    assert not any("offset" in n for n in r.notes)


def test_closed_valves_give_zero_energy_and_peak_without_offset():
    off = {z: np.zeros((1, 96)) for z in HEAT}
    for spec in (SPLIT, PER_ZONE):
        r = k.kpis(spec, off)
        assert r.energy_kwh == 0.0 and r.peak_kw == 0.0


def test_valve_heat_by_hand():
    q = k.valve_heat(np.array([[0.5, 1.0]]), {"c": 0.6, "d": -0.04}, np.array([[10.0, 20.0]]))
    assert q[0, 0] == pytest.approx(0.1, rel=1e-12) and q[0, 1] == pytest.approx(-0.2, rel=1e-12)
    assert not q.flags.writeable


def test_equals_the_milestone_2_evaluation_formula():
    """control_training.score_power builds P = predict_power(fit, q.reshape(-1, Z)) and energy with
    thermal_energy_kwh; the same arithmetic, operation for operation, gives byte-equal results."""
    rng = np.random.default_rng(5)
    heat = {f"z{i}": rng.normal(0, 0.05, (1, 96)) for i in range(4)}
    for structure, C, p0 in (("split", (1.7, 2.2), 0.0), ("pooled", (1.9,), 0.31), ("per_zone", (1, 2, 3, 0.5), -0.1)):
        spec = k.PowerSpec(structure, tuple(heat), tuple(float(c) for c in C), p0)
        qz = np.stack([heat[z] for z in heat], axis=-1)
        P = control.predict_power({"C_kwh_per_k": list(spec.C), "p0_kw": p0}, qz.reshape(-1, 4), structure).reshape(1, 96)
        r = k.kpis(spec, heat)
        assert k.building_power(spec, heat).tobytes() == P.tobytes()
        assert r.energy_kwh == float(control.thermal_energy_kwh(P)[0]) and r.peak_kw == float(np.abs(P).max())


def test_energy_and_peak_are_never_negative():
    rng = np.random.default_rng(9)
    for _ in range(50):
        heat = {"z-a": rng.normal(0, 0.3, (1, 8)), "z-b": rng.normal(0, 0.3, (1, 8))}
        for spec in (SPLIT, POOLED, PER_ZONE):
            r = k.kpis(spec, heat)
            assert r.energy_kwh >= 0.0 and r.peak_kw >= 0.0
            assert r.energy_kwh <= r.peak_kw * 8 * 0.25 + 1e-12          # energy <= peak x duration


# ---------------------------------------------------------------- UNAVAILABLE and delta

def test_unavailable_without_a_power_model():
    r = k.kpis(None, HEAT)
    assert (r.energy_kwh, r.peak_kw, r.energy_basis, r.cost, r.co2_kg) == (None, None, "UNAVAILABLE", None, None)
    assert k.UNAVAILABLE_NOTE in r.notes and k.SIMULATED_NOTE in r.notes


def test_delta_by_hand():
    base = k.kpis(SPLIT, HEAT)
    half = k.kpis(SPLIT, {z: q * 0.5 for z, q in HEAT.items()})
    d = k.delta(base, half)
    assert d.energy_kwh == pytest.approx(-0.35, rel=1e-12) and d.energy_pct == pytest.approx(-50.0, rel=1e-12)
    assert d.peak_kw == pytest.approx(-0.8, rel=1e-12)
    same = k.delta(base, base)
    assert same.energy_kwh == 0.0 and same.energy_pct == 0.0 and same.peak_kw == 0.0


@pytest.mark.parametrize("scale, pct_none", [(0.0, True), (0.01, True), (0.142857142, True), (0.15, False)])
def test_percentage_is_null_against_a_near_zero_baseline(scale, pct_none):
    base = k.kpis(SPLIT, {z: q * scale for z, q in HEAT.items()})          # energy 0.7 x scale kWh
    d = k.delta(base, k.kpis(SPLIT, HEAT))
    assert (d.energy_pct is None) is pct_none
    assert d.energy_kwh is not None


def test_percentage_threshold_is_exactly_the_contract_value():
    assert k.NEAR_ZERO_BASELINE_KWH == 0.1
    spec = k.PowerSpec("pooled", ("z",), (0.0,), 0.2)                   # 0.2 kW x 2 steps x 0.25 h = 0.1 kWh
    at = k.kpis(spec, {"z": np.zeros((1, 2))})
    assert at.energy_kwh == pytest.approx(0.1) and at.energy_kwh >= 0.1
    assert k.delta(at, at).energy_pct == 0.0


def test_delta_unavailable_and_mixed_bases():
    na = k.kpis(None, HEAT)
    d = k.delta(na, na)
    assert (d.energy_kwh, d.energy_pct, d.peak_kw) == (None, None, None)
    with pytest.raises(ValueError):
        k.delta(na, k.kpis(SPLIT, HEAT))
    with pytest.raises(TypeError):
        k.delta({"energy_kwh": 1.0}, na)


# ---------------------------------------------------------------- input checks

@pytest.mark.parametrize("bad", [
    np.array([0.1, 0.2]),                                  # 1-D
    np.zeros((2, 2)),                                      # two runs
    np.zeros((1, 0)),                                      # no step
    np.array([[0.1, np.nan]]),
    np.array([[0.1, np.inf]]),
    np.array([[True, False]]),
    np.array([[1 + 0j, 0j]]),
    [[0.1, 0.2]],                                          # not an array
])
def test_valve_heat_arrays_are_checked(bad):
    with pytest.raises((TypeError, ValueError)):
        k.building_power(SPLIT, {"z-a": bad, "z-b": QB})


def _zone_ids(n):
    return tuple(f"z-{i:02d}" for i in range(n))


def test_power_zone_limit_is_64():
    """PR #30 audit F2: the PowerSpec zone-count boundary (MAX_ZONES = 64) on its own: the same distinct,
    well-formed zones and offset-free 'split' coefficients, only the count differs."""
    assert k.MAX_ZONES == 64
    spec = k.PowerSpec("split", _zone_ids(64), (2.0, 3.0), 0.0)
    assert len(spec.zones) == 64
    heat = {z: QB for z in spec.zones}
    assert k.kpis(spec, heat).energy_basis == "HVAC_THERMAL"            # 64 zones are usable end to end
    with pytest.raises(ValueError, match="^power zones must be a non-empty tuple$"):
        k.PowerSpec("split", _zone_ids(65), (2.0, 3.0), 0.0)


def test_zero_steps_are_refused_on_their_own():
    """PR #30 audit F3: every array has the same shape [1, 0] (ndim 2, one run), so only the zero-step
    condition of the array check can refuse it; no shape mismatch or other check is involved."""
    empty = np.zeros((1, 0))
    for call in (lambda: k.building_power(SPLIT, {"z-a": empty, "z-b": empty}),
                 lambda: k.kpis(SPLIT, {"z-a": empty, "z-b": empty}),
                 lambda: k.valve_heat(empty, {"c": 0.1, "d": 0.0}, empty)):
        with pytest.raises(ValueError, match=r"must have shape \[1, steps\]$"):
            call()


def test_longdouble_is_refused_where_the_platform_has_one():
    if np.dtype(np.longdouble).itemsize <= 8:
        pytest.skip("this platform's longdouble is float64")
    with pytest.raises(TypeError):
        k.building_power(SPLIT, {"z-a": QA.astype(np.longdouble), "z-b": QB})


def test_shapes_must_agree():
    with pytest.raises(ValueError):
        k.building_power(SPLIT, {"z-a": QA, "z-b": np.zeros((1, 3))})
    with pytest.raises(ValueError):
        k.valve_heat(np.zeros((1, 2)), {"c": 0.1, "d": 0.0}, np.zeros((1, 3)))
    with pytest.raises(ValueError):                                     # would broadcast silently
        k.valve_heat(np.zeros((1, 1)), {"c": 0.1, "d": 0.0}, np.zeros((1, 3)))


def test_one_scenario_run_only():
    two = {z: np.vstack([q, q]) for z, q in HEAT.items()}
    with pytest.raises(ValueError):
        k.building_power(SPLIT, two)
    with pytest.raises(ValueError):
        k.valve_heat(np.zeros((2, 2)), {"c": 0.1, "d": 0.0}, np.zeros((2, 2)))


def test_every_power_zone_is_needed_and_others_are_ignored():
    with pytest.raises(ValueError):
        k.building_power(SPLIT, {"z-a": QA})
    assert k.kpis(SPLIT, {**HEAT, "z-extra": np.ones((1, 2))}) == k.kpis(SPLIT, HEAT)


@pytest.mark.parametrize("thermal", [None, {"c": 0.1}, {"c": float("nan"), "d": 0.0}, {"c": True, "d": 0.0},
                                     {"c": "0.1", "d": 0.0}])
def test_valve_heat_thermal_parameters_are_checked(thermal):
    with pytest.raises((TypeError, ValueError)):
        k.valve_heat(np.zeros((1, 2)), thermal, np.zeros((1, 2)))


@pytest.mark.parametrize("args", [
    ("linear", ("z",), (1.0,), 0.0),
    ("split", ("z",), (1.0,), 0.0),                        # split needs two coefficients
    ("pooled", ("z",), (1.0, 2.0), 0.0),
    ("per_zone", ("a", "b"), (1.0,), 0.0),
    ("split", ("z",), (1.0, -0.1), 0.0),                   # C >= 0
    ("split", ("z",), (1.0, float("nan")), 0.0),
    ("split", ("z",), (1.0, True), 0.0),
    ("split", ("z",), (1.0, 2.0), 0.1),                    # offset-free has p0 = 0
    ("pooled", ("z",), (1.0,), float("inf")),
    ("pooled", (), (1.0,), 0.0),
    ("pooled", ["z"], (1.0,), 0.0),
    ("pooled", ("z", "z"), (1.0,), 0.0),
    ("pooled", ("",), (1.0,), 0.0),
    ("pooled", ("z",), [1.0], 0.0),
])
def test_power_spec_is_checked(args):
    with pytest.raises((TypeError, ValueError)):
        k.PowerSpec(*args)


def test_power_spec_type_is_required():
    with pytest.raises(TypeError):
        k.building_power({"structure": "split"}, HEAT)
    with pytest.raises(TypeError):
        k.building_power(SPLIT, [("z-a", QA)])


# ---------------------------------------------------------------- immutability and determinism

def test_results_are_frozen_and_inputs_unchanged():
    heat = {z: q.copy() for z, q in HEAT.items()}
    before = {z: q.tobytes() for z, q in heat.items()}
    r = k.kpis(SPLIT, heat)
    assert {z: q.tobytes() for z, q in heat.items()} == before
    for obj, field in ((r, "energy_kwh"), (SPLIT, "C"), (k.delta(r, r), "energy_pct")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, field, None)
    with pytest.raises(ValueError):
        k.building_power(SPLIT, heat)[0, 0] = 1.0


def test_repeated_calls_are_identical():
    assert k.kpis(SPLIT, HEAT) == k.kpis(SPLIT, HEAT)
    assert k.building_power(SPLIT, HEAT).tobytes() == k.building_power(SPLIT, HEAT).tobytes()


def test_integer_coefficients_and_arrays_are_taken_as_floats():
    spec = k.PowerSpec("pooled", ("z",), (2,), 0)
    assert spec.C == (2.0,) and type(spec.C[0]) is float and type(spec.p0) is float
    assert k.kpis(spec, {"z": np.array([[1, 0]])}).energy_kwh == pytest.approx(2 * 4 * 0.25)


def test_kpis_take_no_measured_outcome():
    """The API accepts only simulated valve heat: there is no parameter for runs, seg.Y or a meter."""
    import inspect
    for fn in (k.kpis, k.building_power, k.valve_heat, k.delta):
        names = set(inspect.signature(fn).parameters)
        assert not names & {"runs", "r", "Y", "seg", "meter", "measured", "P_measured"}
    fields = {f.name for cls in (k.Kpis, k.KpiDelta) for f in dataclasses.fields(cls)}
    assert not fields & {"savings", "measured", "validated"}


def test_no_io_imports():
    import subprocess
    import sys
    import os
    from pathlib import Path
    code = ("import sys, twin.scenario_kpis; bad = [m for m in ('psycopg', 'twin.data', 'twin.training', "
            "'bm_common.registry', 'twin.execution_guard', 'twin.scenario_inputs') if m in sys.modules]; print(bad)")
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), str(root.parent / "common")])}
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# ---------------------------------------------------------------- with the 2b.3 builder and the 2b.1 simulator

def test_simulated_scenario_kpis_on_synthetic_runs(env):
    """Two synthetic zones through 2b.3 and 2b.1: HVAC_OFF on every power zone gives exactly zero modelled
    energy for an offset-free model; HVAC_REDUCE 0.5 keeps the energy below the baseline's. Software
    behaviour of modelled quantities only."""
    from tests.test_scenario_inputs import CTRL_PI, THERMAL_1R, _load, _req
    from twin.scenario_timeline import Timeline, simulate_timeline
    THERMAL_2R = {"a": 0.006, "f": 0.12, "g": 0.03, "b": 0.3, "c": 0.12, "d": -0.008, "e": 0.004}
    params = {"z-1r": ("1r1c", THERMAL_1R), "z-2r": ("2r2c", THERMAL_2R)}
    out, _ = _load(_req("2022-02-14T06:00:00Z"))
    spec = k.PowerSpec("split", ("z-1r", "z-2r"), (20.0, 20.0), 0.0)

    def heat(timeline_for):
        res = {}
        for z, (st, th) in params.items():
            r = out.zones[z].runs
            sim = simulate_timeline(st, th, "mixed", CTRL_PI, r, timeline_for(), controller_structure="pi")
            res[z] = k.valve_heat(sim.u, th, r.seg.Trm)
        return res

    base = k.kpis(spec, heat(lambda: Timeline.constant(1, 96)))
    off = k.kpis(spec, heat(lambda: Timeline.constant(1, 96, valve_off=True)))
    half = k.kpis(spec, heat(lambda: Timeline.constant(1, 96, u_scale=0.5)))
    assert base.energy_kwh > 0.0 and off.energy_kwh == 0.0 and off.peak_kw == 0.0
    assert 0.0 <= half.energy_kwh <= base.energy_kwh
    d = k.delta(base, off)
    assert d.energy_kwh == -base.energy_kwh and (d.energy_pct is None or math.isclose(d.energy_pct, -100.0))

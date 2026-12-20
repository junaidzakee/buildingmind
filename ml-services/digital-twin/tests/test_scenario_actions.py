"""M3 stage 2b.2: capability, validity and action timelines (twin.scenario_actions).

Synthetic only: invented scopes and requests, and the synthetic zone of tests/test_control.py run
through the frozen 2b.1 simulator. Exact comparisons use np.array_equal and tobytes (no tolerances),
except the documented one-ulp setpoint representation (approved option A), which is asserted as exactly
that bound. These tests check software behaviour; they say nothing about intervention accuracy.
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

import numpy as np
import pytest

from bm_common.problems import ApiError
from tests.test_control import THERMAL, TRUE_PI, _zone
from twin import control, scenario_actions as sa
from twin.scenario_request import parse_request
from twin.scenario_timeline import Timeline, simulate_timeline

ZONE_FIELDS = {"setpoint": "unsupported", "valve_kind": "mixed", "thermal_structure": "1r1c",
               "controller_structure": "pi", "setpoint_evidence": "consistent", "valve_time_constant_h": 0.0}
BASE = ["NO_ACTION", "HVAC_REDUCE", "HVAC_OFF"]


def _scope(**over) -> dict:
    scope = {
        "building_id": "b-synth", "protocol": "m2.1",
        "zones": {
            "z-1": {**ZONE_FIELDS, "actions": BASE + ["SET_SETPOINT"], "setpoint": "assumption_dependent"},
            "z-2": {**ZONE_FIELDS, "actions": list(BASE), "valve_kind": "heating", "thermal_structure": "2r2c",
                    "controller_structure": "p_lag"},
        },
        "excluded_zones": {"z-9": "thermal model physically implausible"},
        "unsupported_actions": {"SCHEDULE_SHIFT": "not supported by the data-driven twin"},
        "energy": {"basis": "UNAVAILABLE"}, "notes": ["synthetic scope"],
        "source": "approved milestone-3 scope (research doc 9.9)",
    }
    scope.update(over)
    return scope


def _req(actions=(), **over):
    raw = {"building_id": "b-synth", "start": "2022-07-15T08:00:00Z", "horizon_min": 240, "actions": list(actions)}
    raw.update(over)
    return parse_request(raw)


def _act(zone="z-1", kind="HVAC_OFF", value=None, offset=0, duration=60) -> dict:
    return {"zone_id": zone, "action_type": kind, "value": value, "start_offset_min": offset, "duration_min": duration}


def _api(fn, *args) -> ApiError:
    with pytest.raises(ApiError) as e:
        fn(*args)
    assert e.value.errors == sorted(e.value.errors, key=lambda x: (x["field"], x["message"]))
    return e.value


def _same(a: np.ndarray, b: np.ndarray) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape
    assert np.array_equal(a, b)
    assert a.tobytes() == b.tobytes()


# ---------------------------------------------------------------- capability (D6, D12)

def test_a_supported_request_passes_with_notes():
    r = _req([_act(kind="SET_SETPOINT", value=24.0), _act(zone="z-2", kind="HVAC_REDUCE", value=0.5)])
    cap = sa.check_capability(r, _scope())
    assert cap.backend == "DATA_DRIVEN" and cap.protocol == "m2.1" and list(cap.zones) == ["z-1", "z-2"]
    assert cap.zones["z-2"] == sa.ZoneCapability("z-2", tuple(BASE), "unsupported", "heating", "2r2c", "p_lag")
    assert cap.notes == ("synthetic scope", "zone z-1: SET_SETPOINT results are assumption-dependent",
                         sa.NO_GROUND_TRUTH)
    with pytest.raises(TypeError):
        cap.zones["z-3"] = None
    with pytest.raises(dataclasses.FrozenInstanceError):
        cap.backend = "BOPTEST"


def test_baseline_request_and_null_backend():
    cap = sa.check_capability(_req(), _scope())
    assert cap.zones == {} and cap.backend == "DATA_DRIVEN" and cap.notes[-1] == sa.NO_GROUND_TRUTH
    assert sa.check_capability(_req(backend="DATA_DRIVEN"), _scope()).backend == "DATA_DRIVEN"


@pytest.mark.parametrize("backend", ["BOPTEST", "ENERGYPLUS"])
def test_other_backends_are_capability_missing(backend):
    e = _api(sa.check_capability, _req(backend=backend), _scope())
    assert (e.code, e.status) == ("CAPABILITY_MISSING", 422) and [x["field"] for x in e.errors] == ["backend"]


@pytest.mark.parametrize("override", [{}, {"outdoor_temperature": {"unit": "degC", "values": []}}])
def test_every_non_null_weather_override_is_refused(override):
    e = _api(sa.check_capability, _req(weather_override=override), _scope())
    assert e.code == "CAPABILITY_MISSING" and e.errors == [
        {"field": "weather_override", "message": "weather override is not supported"}]
    assert sa.check_capability(_req(weather_override=None), _scope())


def test_schedule_shift_is_capability_missing_with_the_scope_reason():
    e = _api(sa.check_capability, _req([_act(kind="SCHEDULE_SHIFT", value=30)]), _scope())
    assert e.code == "CAPABILITY_MISSING"
    assert "SCHEDULE_SHIFT: not supported by the data-driven twin" in e.errors[0]["message"]


def test_setpoint_on_a_zone_without_setpoint_support_is_capability_missing():
    e = _api(sa.check_capability, _req([_act(zone="z-2", kind="SET_SETPOINT", value=22.0)]), _scope())
    assert e.code == "CAPABILITY_MISSING" and "SET_SETPOINT is not supported for this zone" in e.errors[0]["message"]


def test_excluded_zone_is_capability_missing_with_its_reason():
    e = _api(sa.check_capability, _req([_act(zone="z-9")]), _scope())
    assert e.code == "CAPABILITY_MISSING" and e.errors[0]["message"].endswith("thermal model physically implausible")


def test_unknown_zone_and_other_building_are_validation_failed_first():
    e = _api(sa.check_capability, _req([_act(zone="z-404"), _act(zone="z-9")], building_id="b-other",
                                       backend="BOPTEST"), _scope())
    assert (e.code, e.status) == ("VALIDATION_FAILED", 400)
    assert {x["field"] for x in e.errors} == {"building_id", "actions[zone 'z-404', HVAC_OFF, start 0]"}


@pytest.mark.parametrize("protocol", ["m2.2", "m3", ""])
def test_unapproved_scope_protocol_is_capability_missing(protocol):
    e = _api(sa.check_capability, _req(), _scope(protocol=protocol))
    assert e.code == "CAPABILITY_MISSING" and e.errors[0]["field"] == "pairing"


@pytest.mark.parametrize("key,value", [("thermal_structure", "3r3c"), ("controller_structure", "pid"),
                                       ("valve_kind", None), ("valve_kind", "radiator")])
def test_zone_configurations_the_simulator_does_not_support_are_refused(key, value):
    scope = _scope()
    scope["zones"]["z-1"][key] = value
    e = _api(sa.check_capability, _req([_act()]), scope)
    assert e.code == "CAPABILITY_MISSING" and "configuration not supported" in e.errors[0]["message"]
    assert sa.check_capability(_req([_act(zone="z-2")]), scope)      # the scope is checked per zone used


def test_every_capability_error_is_reported_in_order():
    r = _req([_act(kind="SCHEDULE_SHIFT"), _act(zone="z-2", kind="SET_SETPOINT", value=20.0), _act(zone="z-9")],
             backend="ENERGYPLUS", weather_override={})
    e = _api(sa.check_capability, r, _scope(protocol="m2.2"))
    assert len(e.errors) == 6 and e.code == "CAPABILITY_MISSING"


@pytest.mark.parametrize("scope,err", [
    ("scope", TypeError), ({"building_id": "b-synth"}, ValueError),
    ({**_scope(), "zones": []}, ValueError), ({**_scope(), "building_id": 3}, ValueError),
    ({**_scope(), "notes": "x"}, ValueError), ({**_scope(), "zones": {"z-1": {"actions": "HVAC_OFF"}}}, ValueError),
    ({**_scope(), "zones": {"z-1": "zone"}}, ValueError),
])
def test_a_malformed_scope_is_the_callers_error(scope, err):
    with pytest.raises(err):
        sa.check_capability(_req([_act()]), scope)


def test_requests_must_come_from_parse_request():
    for fn in (lambda x: sa.check_capability(x, _scope()), sa.assess_validity, lambda x: sa.zone_timeline(x, "z-1", 1)):
        with pytest.raises(TypeError):
            fn({"building_id": "b-synth"})


def test_a_scope_built_by_pairing_compose_scope_is_accepted():
    """The stored scope shape (pairing.compose_scope), from synthetic bundles; pairing is imported by the
    test only."""
    from twin import pairing
    tb = {"zones": {"z-1": {"plausibility": {"plausible": True}, "kind": "mixed", "structure": "2r2c"},
                    "z-9": {"plausibility": {"plausible": False}, "kind": "heating", "structure": "1r1c"}}}
    cb = {"zones": {"z-1": {"plausibility": {"plausible": True}, "structure": "pi_lag", "setpoint_evidence": "x",
                            "lag": {"selected": True, "valve_time_constant_h": 3.0}}}, "skipped": {}}
    scope = pairing.compose_scope("b-dfab", tb, cb, "m2.1")
    r = parse_request({"building_id": "b-dfab", "start": "2022-07-15T08:00:00Z", "horizon_min": 60,
                       "actions": [_act(kind="SET_SETPOINT", value=23.0)]})
    cap = sa.check_capability(r, scope)
    assert cap.zones["z-1"].controller_structure == "pi_lag" and cap.zones["z-1"].setpoint == "assumption_dependent"
    excluded = parse_request({"building_id": "b-dfab", "start": "2022-07-15T08:00:00Z", "horizon_min": 60,
                              "actions": [_act(zone="z-9")]})
    e = _api(sa.check_capability, excluded, scope)
    assert e.code == "CAPABILITY_MISSING"


# ---------------------------------------------------------------- validity (horizon rule; D9 not applied)

@pytest.mark.parametrize("horizon,inside", [(1440, True), (1455, False), (2880, False), (15, True)])
def test_horizons_over_24_h_are_flagged(horizon, inside):
    v = sa.assess_validity(_req(horizon_min=horizon))
    assert v.in_distribution is inside
    assert v.notes == (() if inside else ("out of distribution: horizons over 24 h are out of distribution",))


def test_out_of_distribution_is_refused_only_when_asked():
    e = _api(sa.assess_validity, _req(horizon_min=1455, reject_out_of_distribution=True))
    assert (e.code, e.status) == ("OUT_OF_DISTRIBUTION", 422)
    assert sa.assess_validity(_req(horizon_min=1440, reject_out_of_distribution=True)).in_distribution


def test_the_6_h_duration_rule_is_not_applied():
    """Decision D9 (decision 9's 6-h HVAC_OFF / HVAC_REDUCE rule in stage 2b) is unapproved: long actions
    are not flagged by 2b.2."""
    r = _req([_act(kind="HVAC_OFF", duration=720), _act(zone="z-2", kind="HVAC_REDUCE", value=0.2, duration=1440)],
             horizon_min=1440, reject_out_of_distribution=True)
    assert sa.assess_validity(r) == sa.Validity(True, ())
    assert not hasattr(sa, "MAX_INTERVENTION_MIN")


def test_reduce_to_one_is_noted_as_no_change():
    v = sa.assess_validity(_req([_act(kind="HVAC_REDUCE", value=1, offset=30)]))
    assert v.in_distribution and v.notes == ("zone z-1: HVAC_REDUCE with value 1 at minute 30 changes nothing",)


# ---------------------------------------------------------------- timelines (D5)

def test_each_action_maps_exactly_onto_its_half_open_window():
    r = _req([_act(kind="SET_SETPOINT", value=24.0, offset=15, duration=30),
              _act(kind="HVAC_OFF", offset=45, duration=15),
              _act(kind="HVAC_REDUCE", value=0.25, offset=60, duration=45),
              _act(kind="NO_ACTION", offset=0, duration=240)])
    sp = np.tile(np.array([22.0, 22.0, 21.5, 22.0, 19.0, 19.0, 19.0, 19.0, 22, 22, 22, 22, 22, 22, 22, 22.25]), (2, 1))
    tl = sa.zone_timeline(r, "z-1", 2, sp)
    expect_sp = np.zeros((2, 16))
    expect_sp[:, 1:3] = 24.0 - sp[:, 1:3]
    expect_scale = np.ones((2, 16))
    expect_scale[:, 4:7] = 0.25
    expect_off = np.zeros((2, 16), dtype=bool)
    expect_off[:, 3] = True
    _same(tl.sp_delta, expect_sp)
    _same(tl.u_scale, expect_scale)
    _same(tl.valve_off, expect_off)
    assert tl.sp_delta[0, 1] == 2.0 and tl.sp_delta[0, 2] == 2.5


def test_zone_without_actions_gets_the_baseline_timeline():
    r = _req([_act(zone="z-2")])
    tl = sa.zone_timeline(r, "z-1", 3)
    base = Timeline.constant(3, 16)
    for name in ("sp_delta", "u_scale", "valve_off"):
        _same(getattr(tl, name), getattr(base, name))
    assert sa.zone_timeline(r, "z-1", 0).shape == (0, 16)


def test_reduce_to_negative_zero_gives_the_same_timeline_bytes_as_zero():
    """Signed zero is normalized at parsing, so u_scale holds +0.0 (tobytes tells the two apart)."""
    pos = sa.zone_timeline(_req([_act(kind="HVAC_REDUCE", value=0.0)]), "z-1", 1)
    neg = sa.zone_timeline(_req([_act(kind="HVAC_REDUCE", value=-0.0)]), "z-1", 1)
    _same(neg.u_scale, pos.u_scale)
    assert not np.signbit(neg.u_scale).any()


def test_adjacent_actions_stay_separate_windows():
    r = _req([_act(kind="HVAC_REDUCE", value=0.5, offset=0, duration=60), _act(kind="HVAC_OFF", offset=60, duration=60),
              _act(kind="HVAC_REDUCE", value=0.75, offset=120, duration=60)])
    tl = sa.zone_timeline(r, "z-1", 1)
    assert tl.u_scale[0].tolist() == [0.5] * 4 + [1.0] * 4 + [0.75] * 4 + [1.0] * 4
    assert tl.valve_off[0].tolist() == [False] * 4 + [True] * 4 + [False] * 8


def test_setpoint_needs_a_valid_aligned_measured_setpoint():
    r = _req([_act(kind="SET_SETPOINT", value=23.0)])
    with pytest.raises(ValueError, match="measured setpoint"):
        sa.zone_timeline(r, "z-1", 1)
    good = np.full((2, 16), 22.0)
    for bad, err in ((good[:1], ValueError), (good[:, :15], ValueError), (good.ravel(), ValueError),
                     (np.full((2, 17), 22.0), ValueError), (good.T, ValueError),
                     (np.where(np.eye(2, 16, dtype=bool), np.nan, good), ValueError),
                     (np.where(np.eye(2, 16, dtype=bool), np.inf, good), ValueError),
                     (good.astype(int), TypeError), (good.astype(object), TypeError), (good.tolist(), TypeError),
                     (good.astype(np.longdouble) if np.dtype(np.longdouble).itemsize > 8 else good.astype(bool),
                      TypeError)):
        with pytest.raises(err):
            sa.zone_timeline(r, "z-1", 2, bad)
    _same(sa.zone_timeline(r, "z-1", 2, good.astype(np.float32)).sp_delta, sa.zone_timeline(r, "z-1", 2, good).sp_delta)


def test_a_given_setpoint_is_checked_even_without_setpoint_actions():
    with pytest.raises(ValueError):
        sa.zone_timeline(_req([_act()]), "z-1", 1, np.full((2, 16), 22.0))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("kind,value", [("SET_SETPOINT", 23.0), ("HVAC_OFF", None)])
def test_non_finite_setpoint_outside_the_action_window_is_refused(bad, kind, value):
    """Checked by zone_timeline itself: a non-finite measured setpoint outside every action window never
    reaches a delta, so the 2b.1 Timeline would not see it."""
    sp = np.full((1, 16), 22.0)
    sp[0, 10] = bad
    with pytest.raises(ValueError, match="finite"):
        sa.zone_timeline(_req([_act(kind=kind, value=value, duration=60)]), "z-1", 1, sp)


@pytest.mark.parametrize("runs", [-1, 1.0, True, None])
def test_bad_runs_and_zone_arguments(runs):
    with pytest.raises(TypeError):
        sa.zone_timeline(_req(), "z-1", runs)
    with pytest.raises(TypeError):
        sa.zone_timeline(_req(), 1, 1)


def test_unsupported_types_are_refused_by_the_timeline_too():
    with pytest.raises(ValueError, match="check_capability"):
        sa.zone_timeline(_req([_act(kind="SCHEDULE_SHIFT", value=15)]), "z-1", 1)


def test_inputs_are_not_modified_and_outputs_do_not_share_memory():
    r = _req([_act(kind="SET_SETPOINT", value=25.0, offset=30)])
    sp = np.full((1, 16), 21.0)
    before = sp.copy()
    tl = sa.zone_timeline(r, "z-1", 1, sp)
    assert sp.tobytes() == before.tobytes() and sp.flags.writeable
    assert not np.shares_memory(tl.sp_delta, sp) and not tl.sp_delta.flags.writeable
    again = sa.zone_timeline(r, "z-1", 1, sp)
    for name in ("sp_delta", "u_scale", "valve_off"):
        _same(getattr(tl, name), getattr(again, name))


@pytest.mark.parametrize("sp_value,target", [(22.0, 24.0), (21.7, 24.3), (16.0, 10.0), (12.0, 30.0), (10.1, 29.9),
                                             (29.9, 10.1), (19.0, 19.0)])
def test_effective_setpoint_is_the_requested_one_within_the_documented_ulp(sp_value, target):
    """Approved option A: the controller sees sp + (value - sp); exactly value when value is within
    [sp / 2, 2 sp], otherwise within one ulp of value."""
    r = _req([_act(kind="SET_SETPOINT", value=target)])
    sp = np.full((1, 16), sp_value)
    effective = sp + sa.zone_timeline(r, "z-1", 1, sp).sp_delta
    window = effective[0, :4]
    if sp_value / 2 <= target <= 2 * sp_value:
        assert (window == target).all()
    else:
        assert (np.abs(window - target) <= np.spacing(target)).all()
    assert (effective[0, 4:] == sp_value).all()


# ---------------------------------------------------------------- through the 2b.1 simulator (byte-exact)

H = 96                                                              # horizon 1440 min


@lru_cache(maxsize=None)
def _runs() -> control.Runs:
    f = _zone(20)
    rows = np.zeros(len(f), dtype=bool)
    rows[400:] = True
    r = control.runs(f, rows, H, 8, "mixed")
    keep = np.zeros(len(r), dtype=bool)
    keep[:12] = True
    return control.subset(r, keep)


def _run(tl):
    return simulate_timeline("1r1c", THERMAL, "mixed", TRUE_PI, _runs(), tl, controller_structure="pi")


def _full(actions):
    return _req(actions, horizon_min=1440)


@pytest.mark.parametrize("actions,kw", [
    ([], {}),
    ([_act(kind="NO_ACTION", duration=1440)], {}),
    ([_act(kind="HVAC_REDUCE", value=0.5, duration=1440)], {"u_scale": 0.5}),
    ([_act(kind="HVAC_OFF", duration=1440)], {"valve_off": True}),
    ([_act(kind="HVAC_REDUCE", value=1.0, duration=1440)], {}),
    ([_act(kind="HVAC_REDUCE", value=0.0, duration=1440)], {"valve_off": True}),     # REDUCE 0 == OFF exactly
])
def test_full_horizon_actions_equal_closed_loop(actions, kw):
    r = _runs()
    res = _run(sa.zone_timeline(_full(actions), "z-1", len(r), r.sp))
    T_cl, u_cl = control.closed_loop("1r1c", THERMAL, "mixed", TRUE_PI, r, **kw)
    _same(res.T, T_cl)
    _same(res.u, u_cl)


@pytest.mark.parametrize("offset,duration,target", [(15, 1425, 23.0), (60, 240, 25.5), (1425, 15, 20.0),
                                                    (300, 600, 19.25)])
def test_setpoint_windows_equal_closed_loop_on_the_shifted_setpoint(offset, duration, target):
    """For a window after step 0, closed_loop on the runs with the setpoint the controller sees
    (sp + delta) is byte-identical: both read the integral start from the same step-0 setpoint."""
    r = _runs()
    tl = sa.zone_timeline(_full([_act(kind="SET_SETPOINT", value=target, offset=offset, duration=duration)]),
                          "z-1", len(r), r.sp)
    assert (tl.sp_delta[:, 0] == 0).all()
    res = _run(tl)
    T_cl, u_cl = control.closed_loop("1r1c", THERMAL, "mixed", TRUE_PI, dataclasses.replace(r, sp=r.sp + tl.sp_delta))
    _same(res.T, T_cl)
    _same(res.u, u_cl)
    lo, hi = offset // 15, (offset + duration) // 15
    assert (np.abs((r.sp + tl.sp_delta)[:, lo:hi] - target) <= np.spacing(target)).all()


def test_off_then_reduce_keeps_controller_state_running():
    """An OFF window followed by a REDUCE window: delivered valve exactly 0 while off, exactly state x 0.5
    after, the same as the 2b.1 simulator given the same Timeline (no state reset at the boundary)."""
    r = _runs()
    tl = sa.zone_timeline(_full([_act(kind="HVAC_OFF", offset=120, duration=240),
                                 _act(kind="HVAC_REDUCE", value=0.5, offset=360, duration=240)]), "z-1", len(r), r.sp)
    res = _run(tl)
    assert (res.u[:, 8:24] == 0).all()
    base = _run(Timeline.constant(len(r), H))
    _same(res.T[:, :8], base.T[:, :8])
    _same(res.u[:, :8], base.u[:, :8])
    same = _run(Timeline(tl.sp_delta.copy(), tl.u_scale.copy(), tl.valve_off.copy()))
    _same(res.T, same.T)
    _same(res.u, same.u)


def test_the_request_pipeline_is_deterministic():
    raw = {"building_id": "b-synth", "start": "2022-07-15T08:00:00Z", "horizon_min": 1440,
           "actions": [_act(kind="HVAC_OFF", offset=120, duration=60),
                       _act(kind="SET_SETPOINT", value=23.0, offset=300)]}
    before = copy.deepcopy(raw)
    r = _runs()
    outs = []
    for _ in range(2):
        req = parse_request(raw)
        sa.check_capability(req, _scope())
        sa.assess_validity(req)
        outs.append(_run(sa.zone_timeline(req, "z-1", len(r), r.sp)))
    _same(outs[0].T, outs[1].T)
    _same(outs[0].u, outs[1].u)
    assert raw == before


# ---------------------------------------------------------------- purity

NOT_LOADED = ("bm_common.db", "bm_common.registry", "psycopg", "joblib", "sqlalchemy", "requests", "httpx",
              "twin.pairing", "twin.data", "twin.training", "twin.control_training", "twin.evaluation",
              "twin.experiments", "twin.main", "twin.worker", "twin.bundle_validation", "twin.verified_loader",
              "twin.execution_guard")


@pytest.mark.parametrize("module", ["twin.scenario_request", "twin.scenario_actions"])
def test_import_isolation(module):
    script = f"import json, sys, {module}; print(json.dumps(sorted(sys.modules)))"
    run = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    loaded = set(json.loads(run.stdout.strip().splitlines()[-1]))
    assert not loaded & set(NOT_LOADED), sorted(loaded & set(NOT_LOADED))
    twin_modules = {m for m in loaded if m.startswith("twin.")}
    allowed = {"twin.scenario_request", "twin.control", "twin.rc"}
    if module == "twin.scenario_actions":
        allowed |= {"twin.scenario_actions", "twin.scenario_timeline", "twin.manifest"}
    assert twin_modules == allowed


def test_no_file_or_socket_is_opened(monkeypatch):
    raw = {"building_id": "b-synth", "start": "2022-07-15T08:00:00Z", "horizon_min": 240,
           "actions": [_act(kind="SET_SETPOINT", value=23.0), _act(zone="z-2", kind="HVAC_REDUCE", value=0.5)]}
    parse_request(raw)                                              # warm any lazy imports first

    def refuse(*a, **k):
        raise AssertionError("I/O attempted")

    for target, name in ((builtins, "open"), (io, "open"), (os, "open"), (socket, "socket"),
                         (socket, "create_connection")):
        monkeypatch.setattr(target, name, refuse)
    req = parse_request(raw)
    sa.check_capability(req, _scope())
    sa.assess_validity(req)
    sa.zone_timeline(req, "z-1", 1, np.full((1, 16), 22.0))
    sa.zone_timeline(req, "z-2", 1)

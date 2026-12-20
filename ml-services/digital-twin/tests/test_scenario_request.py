"""M3 stage 2b.2: scenario request parsing, normalization and validity rules (twin.scenario_request).

Synthetic requests only (invented building and zone ids). Software behaviour only: a valid request says
nothing about how well its intervention would be predicted.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import random
from datetime import datetime, timezone

import pytest

from bm_common.problems import ApiError
from twin import scenario_request as sr
from twin.scenario_request import Action, ScenarioRequest, parse_request


def _req(**over) -> dict:
    base = {"building_id": "b-synth", "start": "2022-07-15T08:00:00Z", "horizon_min": 240, "actions": []}
    base.update(over)
    return base


def _act(**over) -> dict:
    base = {"zone_id": "z-1", "action_type": "HVAC_OFF", "start_offset_min": 0, "duration_min": 60}
    base.update(over)
    return base


def _errors(raw) -> list[dict[str, str]]:
    with pytest.raises(ApiError) as e:
        parse_request(raw)
    assert e.value.code == "VALIDATION_FAILED" and e.value.status == 400
    assert e.value.errors == sorted(e.value.errors, key=lambda x: (x["field"], x["message"]))
    return e.value.errors


def _fields(raw) -> set[str]:
    return {e["field"] for e in _errors(raw)}


# ---------------------------------------------------------------- valid requests and normalization

def test_a_valid_request_is_parsed_and_normalized():
    raw = _req(start="2022-07-15T10:15:00+02:00", horizon_min=1440, backend="DATA_DRIVEN", include_trajectories=True,
               reject_out_of_distribution=True, actions=[
                   _act(zone_id="z-2", action_type="HVAC_REDUCE", value=0.5, start_offset_min=60, duration_min=30),
                   _act(zone_id="z-1", action_type="SET_SETPOINT", value=24, start_offset_min=15, duration_min=45),
                   _act(zone_id="z-1", action_type="NO_ACTION", start_offset_min=0, duration_min=0)])
    r = parse_request(raw)
    assert r.building_id == "b-synth" and r.horizon_min == 1440 and r.steps == 96
    assert r.start == datetime(2022, 7, 15, 8, 15, tzinfo=timezone.utc) and r.start.utcoffset().total_seconds() == 0
    assert r.backend == "DATA_DRIVEN" and r.include_trajectories and r.reject_out_of_distribution
    assert not r.has_weather_override
    assert [(a.zone_id, a.action_type) for a in r.actions] == [
        ("z-1", "NO_ACTION"), ("z-1", "SET_SETPOINT"), ("z-2", "HVAC_REDUCE")]
    sp = r.actions[1]
    assert sp.value == 24.0 and type(sp.value) is float                  # an integer value is that float
    assert (sp.first_step, sp.end_step, sp.effectful) == (1, 4, True)
    assert (r.actions[0].first_step, r.actions[0].end_step, r.actions[0].effectful) == (0, 0, False)
    assert r.zone_actions("z-2") == (r.actions[2],) and r.zone_actions("z-9") == ()


def test_defaults_and_empty_actions():
    r = parse_request(_req(actions=[]))
    assert r.actions == () and r.backend is None and not r.include_trajectories
    assert not r.reject_out_of_distribution and not r.has_weather_override
    a = parse_request(_req(actions=[{k: v for k, v in _act().items() if k != "start_offset_min"}])).actions[0]
    assert a.start_offset_min == 0 and a.value is None


def test_normalization_ignores_action_and_key_order():
    acts = [_act(zone_id=z, action_type=t, value=v, start_offset_min=o, duration_min=d) for z, t, v, o, d in (
        ("z-2", "HVAC_OFF", None, 0, 15), ("z-1", "HVAC_REDUCE", 0.25, 30, 30), ("z-1", "NO_ACTION", None, 30, 30),
        ("z-1", "SET_SETPOINT", 21.5, 0, 30), ("z-3", "HVAC_REDUCE", 1.0, 0, 240))]
    first = parse_request(_req(actions=acts))
    rng = random.Random(4)
    for _ in range(10):
        shuffled = [dict(reversed(list(a.items()))) for a in rng.sample(acts, len(acts))]
        raw = dict(reversed(list(_req(actions=shuffled).items())))
        assert parse_request(raw) == first
    assert [a.action_type for a in first.actions] == [
        "SET_SETPOINT", "HVAC_REDUCE", "NO_ACTION", "HVAC_OFF", "HVAC_REDUCE"]


def test_input_is_not_modified_and_results_are_frozen_and_sealed():
    raw = _req(actions=[_act(), _act(zone_id="z-0", action_type="HVAC_REDUCE", value=1)])
    before = copy.deepcopy(raw)
    r = parse_request(raw)
    assert raw == before and type(raw["actions"][1]["value"]) is int
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.horizon_min = 15
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.actions[0].value = 1.0
    with pytest.raises(TypeError, match="parse_request"):
        Action("z", "HVAC_OFF", None, 0, 15)
    with pytest.raises(TypeError, match="parse_request"):
        ScenarioRequest("b", datetime(2022, 1, 1, tzinfo=timezone.utc), 15, (), None, False, False, False)
    with pytest.raises(TypeError, match="parse_request"):
        dataclasses.replace(r, horizon_min=15)


def test_contract_constants():
    assert sr.ACTION_TYPES == ("SET_SETPOINT", "HVAC_REDUCE", "HVAC_OFF", "SCHEDULE_SHIFT", "NO_ACTION")
    assert sr.EFFECTFUL == ("SET_SETPOINT", "HVAC_REDUCE", "HVAC_OFF")
    assert sr.SETPOINT_RANGE_DEGC == (10.0, 30.0) and sr.STEP_MIN == 15 and sr.HORIZON_MIN == (15, 2880)


# ---------------------------------------------------------------- syntax

@pytest.mark.parametrize("key", ["building_id", "start", "horizon_min", "actions"])
def test_missing_required_request_fields(key):
    raw = _req()
    del raw[key]
    assert {"field": key, "message": "required"} in _errors(raw)


@pytest.mark.parametrize("key", ["zone_id", "action_type", "duration_min"])
def test_missing_required_action_fields(key):
    act = _act()
    del act[key]
    assert {"field": f"actions[0].{key}", "message": "required"} in _errors(_req(actions=[act]))


@pytest.mark.parametrize("raw", [None, [], "request", 3, ("building_id",)])
def test_a_request_must_be_an_object(raw):
    assert _fields(raw) == {""}


def test_unknown_fields_are_refused():
    assert _fields(_req(extra=1, horizon=15)) == {"extra", "horizon"}
    assert _fields(_req(actions=[_act(units="degC")])) == {"actions[0].units"}
    assert _fields(_req(**{"bad key!": 1})) == {"(unnamed)"}


@pytest.mark.parametrize("key,value", [
    ("building_id", ""), ("building_id", " b"), ("building_id", 7), ("building_id", None),
    ("start", "2022-07-15T08:00:00"),                     # no offset
    ("start", "2022-07-15"), ("start", "yesterday"), ("start", 1657872000), ("start", None), ("start", ""),
    ("horizon_min", 15.0), ("horizon_min", True), ("horizon_min", "60"), ("horizon_min", None),
    ("horizon_min", 0), ("horizon_min", 14), ("horizon_min", 2895), ("horizon_min", 2890), ("horizon_min", -15),
    ("actions", {}), ("actions", None), ("actions", ("a",)), ("actions", "[]"),
    ("backend", "data_driven"), ("backend", 1), ("backend", "BOPTEST "),
    ("weather_override", "sunny"), ("weather_override", []), ("weather_override", 0),
    ("include_trajectories", 1), ("include_trajectories", None), ("reject_out_of_distribution", "true"),
])
def test_bad_request_fields(key, value):
    assert key in _fields(_req(**{key: value}))


@pytest.mark.parametrize("start", ["2022-07-15T08:07:00Z", "2022-07-15T08:00:30Z", "2022-07-15T08:00:00.5Z",
                                   "2022-07-15T08:00:00+05:20"])
def test_start_off_the_15_minute_grid_is_refused_not_rounded(start):
    assert _errors(_req(start=start)) == [{"field": "start", "message": "must be on the 15-minute grid (not rounded)"}]


def test_start_with_an_offset_on_the_grid_is_converted_to_utc():
    assert parse_request(_req(start="2022-07-15T13:45:00+05:30")).start == datetime(2022, 7, 15, 8, 15,
                                                                                     tzinfo=timezone.utc)


@pytest.mark.parametrize("key,value", [
    ("zone_id", ""), ("zone_id", 4), ("zone_id", None), ("zone_id", "z "),
    ("action_type", "hvac_off"), ("action_type", "SHED"), ("action_type", None), ("action_type", 1),
    ("value", float("nan")), ("value", float("inf")), ("value", -float("inf")), ("value", True), ("value", "1"),
    ("value", [1]), ("value", 10 ** 400),
    ("start_offset_min", -15), ("start_offset_min", 15.0), ("start_offset_min", True), ("start_offset_min", None),
    ("duration_min", -15), ("duration_min", 30.0), ("duration_min", False), ("duration_min", None),
])
def test_bad_action_fields(key, value):
    assert f"actions[0].{key}" in _fields(_req(actions=[_act(**{key: value})]))


@pytest.mark.parametrize("kind", ["SCHEDULE_SHIFT", "SET_SETPOINT", "HVAC_REDUCE", "HVAC_OFF"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 10 ** 400, True, False, "1", [1]])
def test_non_finite_and_non_numeric_values_fail_at_the_syntax_stage(kind, value):
    """Refused by the syntax check itself (not only by a later range rule): SCHEDULE_SHIFT has no value
    range, and a bool is not taken as 1 or 0."""
    assert _errors(_req(actions=[_act(action_type=kind, value=value)])) == [
        {"field": "actions[0].value", "message": "a finite number or null"}]


@pytest.mark.parametrize("item", [None, 3, "HVAC_OFF", [("zone_id", "z")]])
def test_an_action_must_be_an_object(item):
    assert _fields(_req(actions=[_act(), item])) == {"actions[1]"}


def test_syntax_errors_stop_before_semantic_rules():
    """A request with both kinds reports the syntax errors only (stage order)."""
    raw = _req(horizon_min=60, actions=[_act(duration_min=7), _act(zone_id=3)])
    assert _fields(raw) == {"actions[1].zone_id"}


# ---------------------------------------------------------------- semantics (D13, D5)

@pytest.mark.parametrize("key,value", [("start_offset_min", 10), ("start_offset_min", 20), ("duration_min", 50),
                                       ("duration_min", 1)])
def test_times_off_the_grid_are_refused_not_rounded(key, value):
    assert {"field": f"actions[0].{key}", "message": "must be a multiple of 15 minutes (not rounded)"} in _errors(
        _req(actions=[_act(**{key: value})]))


@pytest.mark.parametrize("kind,value", [("SET_SETPOINT", 22.0), ("HVAC_REDUCE", 0.5), ("HVAC_OFF", None)])
def test_effectful_actions_need_at_least_one_step(kind, value):
    errors = _errors(_req(actions=[_act(action_type=kind, value=value, duration_min=0)]))
    assert errors == [{"field": "actions[0].duration_min", "message": "an effectful action needs at least 15 minutes"}]


def test_no_action_may_have_zero_duration_and_no_effect():
    r = parse_request(_req(actions=[_act(action_type="NO_ACTION", start_offset_min=225, duration_min=0)]))
    assert not r.actions[0].effectful and r.actions[0].first_step == r.actions[0].end_step == 15


@pytest.mark.parametrize("offset,duration,ok", [
    (0, 240, True), (225, 15, True), (180, 60, True), (240, 0, False), (240, 15, False), (225, 30, False),
    (0, 255, False), (300, 15, False)])
def test_actions_must_lie_within_the_horizon(offset, duration, ok):
    raw = _req(actions=[_act(start_offset_min=offset, duration_min=duration)])
    if ok:
        a = parse_request(raw).actions[0]
        assert 0 <= a.first_step < a.end_step <= 16
    else:
        assert _fields(raw) <= {"actions[0].start_offset_min", "actions[0].duration_min"}


def test_no_action_must_start_within_the_horizon():
    assert _fields(_req(actions=[_act(action_type="NO_ACTION", start_offset_min=240, duration_min=0)])) == {
        "actions[0].start_offset_min"}


@pytest.mark.parametrize("kind,value,ok", [
    ("SET_SETPOINT", 10.0, True), ("SET_SETPOINT", 30.0, True), ("SET_SETPOINT", 22, True),
    ("SET_SETPOINT", 9.999, False), ("SET_SETPOINT", 30.001, False), ("SET_SETPOINT", None, False),
    ("SET_SETPOINT", -22.0, False),
    ("HVAC_REDUCE", 0.0, True), ("HVAC_REDUCE", 1.0, True), ("HVAC_REDUCE", 0, True), ("HVAC_REDUCE", 1, True),
    ("HVAC_REDUCE", 0.5, True), ("HVAC_REDUCE", -0.01, False), ("HVAC_REDUCE", 1.01, False),
    ("HVAC_REDUCE", None, False), ("HVAC_REDUCE", 50, False),
    ("HVAC_OFF", None, True), ("HVAC_OFF", 0.0, False), ("HVAC_OFF", 1, False),
    ("NO_ACTION", None, True), ("NO_ACTION", 0.0, False),
    ("SCHEDULE_SHIFT", 30, True), ("SCHEDULE_SHIFT", None, True),    # refused later, as a capability
])
def test_values_by_action_type(kind, value, ok):
    raw = _req(actions=[_act(action_type=kind, value=value)])
    if ok:
        a = parse_request(raw).actions[0]
        assert a.value == (None if value is None else float(value))
    else:
        assert _fields(raw) == {"actions[0].value"}


@pytest.mark.parametrize("second", [
    _act(),                                                                    # duplicate
    _act(start_offset_min=45, duration_min=60),                                # partial overlap
    _act(start_offset_min=15, duration_min=15),                                # contained
    _act(action_type="HVAC_REDUCE", value=0.5, start_offset_min=30),           # other type
    _act(action_type="SET_SETPOINT", value=21.0, start_offset_min=45),         # setpoint + off: refused too
])
def test_effectful_overlaps_on_one_zone_are_refused(second):
    assert _errors(_req(actions=[_act(), second])) == [
        {"field": "actions[1]", "message": "overlaps actions[0] on the same zone"}]


def test_overlap_errors_name_every_pair_deterministically():
    acts = [_act(start_offset_min=0, duration_min=120), _act(start_offset_min=60, duration_min=30),
            _act(action_type="HVAC_REDUCE", value=0.2, start_offset_min=90, duration_min=60)]
    expected = [{"field": "actions[1]", "message": "overlaps actions[0] on the same zone"},
                {"field": "actions[2]", "message": "overlaps actions[0] on the same zone"}]
    assert _errors(_req(actions=acts)) == expected
    assert _errors(_req(actions=acts)) == expected


@pytest.mark.parametrize("second", [
    _act(start_offset_min=60, duration_min=60),                                # adjacent (half-open windows)
    _act(action_type="HVAC_REDUCE", value=0.5, start_offset_min=60),
    _act(zone_id="z-2"),                                                       # same time, other zone
    _act(action_type="NO_ACTION", start_offset_min=15, duration_min=30),       # NO_ACTION takes no part
])
def test_adjacent_other_zone_and_no_action_do_not_conflict(second):
    r = parse_request(_req(actions=[_act(), second]))
    assert len(r.actions) == 2                                                 # kept separate, not merged


def test_error_messages_carry_no_request_values():
    raw = _req(building_id="b-secret-1234", horizon_min=2895,
               actions=[_act(action_type="SET_SETPOINT", value=31.4159, zone_id="z-private")])
    text = repr(_errors(raw)) + repr(_errors(_req(actions=[_act(action_type="SET_SETPOINT", value=31.4159)])))
    for leaked in ("secret", "1234", "2895", "31.4159", "private"):
        assert leaked not in text


# ---------------------------------------------------------------- signed zero

def _signs(r) -> list[tuple[str, str, float | None, str]]:
    """The actions with each value's exact representation (== treats -0.0 and 0.0 as equal)."""
    return [(a.zone_id, a.action_type, None if a.value is None else math.copysign(1.0, a.value), repr(a.value))
            for a in r.actions]


def test_signed_zero_values_normalize_to_positive_zero():
    for kind in ("HVAC_REDUCE", "SCHEDULE_SHIFT"):
        a = parse_request(_req(actions=[_act(action_type=kind, value=-0.0)])).actions[0]
        assert a.value == 0.0 and math.copysign(1.0, a.value) == 1.0 and repr(a.value) == "0.0"


def test_equivalent_requests_with_signed_zeros_in_reversed_order_normalize_identically():
    """Regression: -0.0 and 0.0 used to tie in the sort key, so the (stable) sort kept the input order and
    reversed requests gave differently represented action tuples."""
    acts = [_act(action_type="SCHEDULE_SHIFT", value=-0.0), _act(action_type="SCHEDULE_SHIFT", value=0.0),
            _act(zone_id="z-2", action_type="HVAC_REDUCE", value=-0.0),
            _act(zone_id="z-3", action_type="HVAC_REDUCE", value=0.0)]
    forward, backward = parse_request(_req(actions=acts)), parse_request(_req(actions=acts[::-1]))
    assert forward == backward and repr(forward) == repr(backward)
    assert _signs(forward) == _signs(backward)
    assert all(s == 1.0 for _, _, s, _ in _signs(forward))

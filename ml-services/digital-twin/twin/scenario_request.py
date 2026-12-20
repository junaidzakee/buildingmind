"""Scenario request parsing and validity rules (milestone 3, stage 2b.2; research doc 13.14).

parse_request turns a request in the shape of the contract's ScenarioRequest (contracts/openapi/
digital-twin.v1.yaml ScenarioBase + ScenarioRequest; common.v1.yaml Action) into a frozen, normalized
ScenarioRequest. Nothing here knows about models: capability checks, validity flags and the per-step
timeline live in twin.scenario_actions. No contract field is added or changed.

Two stages, each raising one ApiError (400 VALIDATION_FAILED) with every field error of that stage,
sorted by field and message:

1. Syntax. The request is a mapping with known fields only (unknown fields are refused); building_id and
   zone_id are non-empty strings; start is an ISO 8601 date-time with an offset (converted to UTC) on the
   15-minute grid; horizon_min is an integer, 15..2880, a multiple of 15 (contract); actions is a list of
   mappings; backend is null or a contract backend name; weather_override is null or an object;
   include_trajectories and reject_out_of_distribution are booleans; action_type is a contract action
   type; value is null or a finite number (bool refused; an integer is taken as that float);
   start_offset_min (default 0) and duration_min are integers >= 0.
2. Semantics (approved decisions D5 and D13, stage 2b.2 plan of 2026-12-20).
   * Grid: start_offset_min and duration_min are multiples of 15 minutes. Nothing is rounded.
   * An action covers the half-open step window [start_offset_min/15, (start_offset_min +
     duration_min)/15); step k is the interval [start + 15k min, start + 15(k+1) min).
   * Horizon: start_offset_min < horizon_min and start_offset_min + duration_min <= horizon_min.
   * SET_SETPOINT, HVAC_REDUCE and HVAC_OFF change the timeline ("effectful") and need duration_min >= 15.
     NO_ACTION may have duration 0; it changes nothing and takes part in no overlap check.
   * Two effectful actions on the same zone whose windows share a step are refused, whatever their types
     (duplicates included). Adjacent windows (one ends where the next starts) are allowed and stay
     separate actions. Actions on different zones never conflict.
   * Values: SET_SETPOINT an absolute setpoint in degC within control.BOUNDS["ref"] (10..30 degC, the
     controller's setpoint parameter range, not a validated comfort or physical range); HVAC_REDUCE the
     fraction of the delivered valve heat that is kept, 0..1 inclusive; HVAC_OFF and NO_ACTION null.
     SCHEDULE_SHIFT is not given value rules here: it is refused as a capability (scenario_actions).
   * An empty action list is allowed (the baseline-only scenario).

Normalization: the start in UTC, the step count, numeric values as floats with signed zero folded to
+0.0 (so -0.0 and 0.0 are one value, in the sort key and in the result), and the actions as a tuple
sorted by (zone, start, type, duration, value), so the same request in any action or key order gives
the same object. Field
errors name the action by its position in the request as given. Error messages carry no request values.
The input mapping is never modified. Pure: no database, file, network or model access.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from bm_common.problems import ApiError
from bm_common.validation import utc_time
from twin import control

STEP_MIN = 15                                                     # canonical step (rc.DT_H = 0.25 h)
HORIZON_MIN = (15, 2880)                                          # contract ScenarioBase.horizon_min
ACTION_TYPES = ("SET_SETPOINT", "HVAC_REDUCE", "HVAC_OFF", "SCHEDULE_SHIFT", "NO_ACTION")   # common ActionType
EFFECTFUL = ("SET_SETPOINT", "HVAC_REDUCE", "HVAC_OFF")
BACKENDS = ("DATA_DRIVEN", "BOPTEST", "ENERGYPLUS")                 # digital-twin SimulationBackend
SETPOINT_RANGE_DEGC = control.BOUNDS["ref"]
REDUCE_RANGE = (0.0, 1.0)
REQUEST_FIELDS = frozenset({"building_id", "start", "horizon_min", "actions", "backend", "weather_override",
                            "include_trajectories", "reject_out_of_distribution"})
ACTION_FIELDS = frozenset({"zone_id", "action_type", "value", "start_offset_min", "duration_min"})
INVALID = "Invalid scenario request"

_SEAL = object()


def _sealed(obj: object) -> None:
    """Construction guard for Action and ScenarioRequest. Only parse_request passes the module's private
    _SEAL object, and the seal is cleared once used, so ordinary direct construction and
    dataclasses.replace (which passes every field again, including the cleared seal) are refused and
    cannot build an unchecked object by accident. It is a correctness guard against misuse, not a
    security boundary: code that deliberately reaches the private _SEAL (importing it from this module),
    uses object.__setattr__ or other Python introspection can still bypass it. Callers are trusted
    in-process code."""
    if obj._seal is not _SEAL:
        raise TypeError("scenario requests are built by scenario_request.parse_request only")
    object.__setattr__(obj, "_seal", None)


@dataclass(frozen=True, slots=True)
class Action:
    zone_id: str
    action_type: str
    value: float | None
    start_offset_min: int
    duration_min: int
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _sealed(self)

    @property
    def first_step(self) -> int:
        return self.start_offset_min // STEP_MIN

    @property
    def end_step(self) -> int:
        """Exclusive: the action covers steps first_step .. end_step - 1."""
        return (self.start_offset_min + self.duration_min) // STEP_MIN

    @property
    def effectful(self) -> bool:
        return self.action_type in EFFECTFUL


@dataclass(frozen=True, slots=True)
class ScenarioRequest:
    building_id: str
    start: datetime                      # UTC, on the 15-minute grid
    horizon_min: int
    actions: tuple[Action, ...]          # sorted (zone, start, type, duration, value)
    backend: str | None                  # as requested: None (building default) or a contract name
    has_weather_override: bool          # a non-null weather_override was given (its content is not kept)
    include_trajectories: bool
    reject_out_of_distribution: bool
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _sealed(self)

    @property
    def steps(self) -> int:
        return self.horizon_min // STEP_MIN

    def zone_actions(self, zone_id: str) -> tuple[Action, ...]:
        return tuple(a for a in self.actions if a.zone_id == zone_id)


def parse_request(raw: object) -> ScenarioRequest:
    """A validated, normalized ScenarioRequest, or ApiError VALIDATION_FAILED with every field error of
    the first failing stage (syntax, then semantics)."""
    errors: list[dict[str, str]] = []
    parsed = _syntax(raw, errors)
    _raise(errors)
    _semantics(parsed, errors)
    _raise(errors)
    order = sorted(range(len(parsed["actions"])), key=lambda i: _sort_key(parsed["actions"][i]))
    actions = tuple(Action(**parsed["actions"][i], _seal=_SEAL) for i in order)
    return ScenarioRequest(building_id=parsed["building_id"], start=parsed["start"],
                           horizon_min=parsed["horizon_min"], actions=actions, backend=parsed["backend"],
                           has_weather_override=parsed["has_weather_override"],
                           include_trajectories=parsed["include_trajectories"],
                           reject_out_of_distribution=parsed["reject_out_of_distribution"], _seal=_SEAL)


# ---------------------------------------------------------------- syntax

def _syntax(raw: object, errors: list[dict[str, str]]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        errors.append(_error("", "the request must be a JSON object"))
        return {}
    _unknown(raw, REQUEST_FIELDS, "", errors)
    out: dict[str, Any] = {
        "building_id": _text(raw, "building_id", "building_id", errors),
        "start": _start(raw, errors),
        "horizon_min": _integer(raw, "horizon_min", "horizon_min", errors, required=True),
        "backend": _backend(raw, errors),
        "has_weather_override": _weather(raw, errors),
        "include_trajectories": _flag(raw, "include_trajectories", errors),
        "reject_out_of_distribution": _flag(raw, "reject_out_of_distribution", errors),
        "actions": [],
    }
    h = out["horizon_min"]
    if h is not None and not (HORIZON_MIN[0] <= h <= HORIZON_MIN[1] and h % STEP_MIN == 0):
        errors.append(_error("horizon_min", "an integer from 15 to 2880, a multiple of 15"))
    if "actions" not in raw:
        errors.append(_error("actions", "required"))
    elif type(raw["actions"]) is not list:
        errors.append(_error("actions", "a list of actions"))
    else:
        out["actions"] = [_action(item, f"actions[{i}]", errors) for i, item in enumerate(raw["actions"])]
    return out


def _action(item: object, path: str, errors: list[dict[str, str]]) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        errors.append(_error(path, "an action must be a JSON object"))
        return {}
    _unknown(item, ACTION_FIELDS, path + ".", errors)
    kind = item.get("action_type")
    if "action_type" not in item:
        errors.append(_error(path + ".action_type", "required"))
    elif type(kind) is not str or kind not in ACTION_TYPES:
        errors.append(_error(path + ".action_type", f"one of {', '.join(ACTION_TYPES)}"))
        kind = None
    offset = _integer(item, "start_offset_min", path + ".start_offset_min", errors, required=False)
    return {"zone_id": _text(item, "zone_id", path + ".zone_id", errors), "action_type": kind,
            "value": _value(item, path + ".value", errors),
            "start_offset_min": 0 if offset is None and "start_offset_min" not in item else offset,
            "duration_min": _integer(item, "duration_min", path + ".duration_min", errors, required=True)}


def _unknown(raw: Mapping, known: frozenset, prefix: str, errors: list[dict[str, str]]) -> None:
    for key in raw:
        if key not in known:
            name = key if type(key) is str and key.isidentifier() and len(key) <= 64 else "(unnamed)"
            errors.append(_error(prefix + name, "unknown field"))


def _text(raw: Mapping, key: str, path: str, errors: list[dict[str, str]]) -> str | None:
    value = raw.get(key)
    if key not in raw:
        errors.append(_error(path, "required"))
    elif type(value) is not str or not value or value != value.strip():
        errors.append(_error(path, "a non-empty string without surrounding spaces"))
    else:
        return value
    return None


def _start(raw: Mapping, errors: list[dict[str, str]]) -> datetime | None:
    if "start" not in raw:
        errors.append(_error("start", "required"))
        return None
    local: list[dict[str, str]] = []
    ts = utc_time(raw["start"], "start", local)
    if local:
        errors.append(_error("start", "an ISO 8601 date-time with an offset, e.g. 2022-07-15T08:00:00Z"))
        return None
    if ts.nanosecond or ts.microsecond or ts.second or ts.minute % STEP_MIN:
        errors.append(_error("start", "must be on the 15-minute grid (not rounded)"))
        return None
    return ts.to_pydatetime().astimezone(timezone.utc)


def _integer(raw: Mapping, key: str, path: str, errors: list[dict[str, str]], required: bool) -> int | None:
    if key not in raw:
        if required:
            errors.append(_error(path, "required"))
        return None
    value = raw[key]
    if type(value) is not int or value < 0:
        errors.append(_error(path, "an integer >= 0"))
        return None
    return value


def _value(raw: Mapping, path: str, errors: list[dict[str, str]]) -> float | None:
    value = raw.get("value")
    if value is None:
        return None
    if type(value) not in (int, float):
        errors.append(_error(path, "a finite number or null"))
        return None
    try:
        x = float(value)
    except OverflowError:
        x = math.inf
    if not math.isfinite(x):
        errors.append(_error(path, "a finite number or null"))
        return None
    return x + 0.0                         # -0.0 + 0.0 is +0.0 (IEEE 754): one representation of zero


def _backend(raw: Mapping, errors: list[dict[str, str]]) -> str | None:
    value = raw.get("backend")
    if value is None:
        return None
    if type(value) is not str or value not in BACKENDS:
        errors.append(_error("backend", f"null or one of {', '.join(BACKENDS)}"))
        return None
    return value


def _weather(raw: Mapping, errors: list[dict[str, str]]) -> bool:
    value = raw.get("weather_override")
    if value is None:
        return False
    if not isinstance(value, Mapping):
        errors.append(_error("weather_override", "null or an object"))
        return False
    return True


def _flag(raw: Mapping, key: str, errors: list[dict[str, str]]) -> bool:
    value = raw.get(key, False)
    if type(value) is not bool:
        errors.append(_error(key, "a boolean"))
        return False
    return value


# ---------------------------------------------------------------- semantics

def _semantics(parsed: dict[str, Any], errors: list[dict[str, str]]) -> None:
    horizon = parsed["horizon_min"]
    windows: dict[str, list[tuple[int, int, int]]] = {}
    for i, a in enumerate(parsed["actions"]):
        path = f"actions[{i}]"
        offset, duration, kind = a["start_offset_min"], a["duration_min"], a["action_type"]
        grid_ok = True
        for key, x in (("start_offset_min", offset), ("duration_min", duration)):
            if x % STEP_MIN:
                errors.append(_error(f"{path}.{key}", "must be a multiple of 15 minutes (not rounded)"))
                grid_ok = False
        if offset >= horizon:
            errors.append(_error(f"{path}.start_offset_min", "must be before the end of the horizon"))
        elif offset + duration > horizon:
            errors.append(_error(f"{path}.duration_min", "the action must end within the horizon"))
        if kind in EFFECTFUL and duration < STEP_MIN:
            errors.append(_error(f"{path}.duration_min", "an effectful action needs at least 15 minutes"))
        _value_rule(kind, a["value"], f"{path}.value", errors)
        if kind in EFFECTFUL and grid_ok and duration >= STEP_MIN:
            windows.setdefault(a["zone_id"], []).append((offset, offset + duration, i))
    for zone in sorted(windows):
        spans = sorted(windows[zone])
        for j, (s1, e1, i1) in enumerate(spans):
            for s2, e2, i2 in spans[j + 1:]:
                if s2 >= e1:
                    break
                first, second = sorted((i1, i2))
                errors.append(_error(f"actions[{second}]", f"overlaps actions[{first}] on the same zone"))


def _value_rule(kind: str, value: float | None, path: str, errors: list[dict[str, str]]) -> None:
    if kind == "SET_SETPOINT":
        lo, hi = SETPOINT_RANGE_DEGC
        if value is None or not lo <= value <= hi:
            errors.append(_error(path, "an absolute setpoint in degC from 10 to 30"))
    elif kind == "HVAC_REDUCE":
        lo, hi = REDUCE_RANGE
        if value is None or not lo <= value <= hi:
            errors.append(_error(path, "the fraction of valve heat kept, from 0 to 1"))
    elif kind in ("HVAC_OFF", "NO_ACTION") and value is not None:
        errors.append(_error(path, "must be null for this action type"))


# ---------------------------------------------------------------- helpers

def _sort_key(a: dict[str, Any]) -> tuple:
    v = a["value"]
    return a["zone_id"], a["start_offset_min"], a["action_type"], a["duration_min"], v is not None, v or 0.0


def _error(path: str, message: str) -> dict[str, str]:
    return {"field": path, "message": message}


def _raise(errors: list[dict[str, str]]) -> None:
    if errors:
        unique = sorted({(e["field"], e["message"]) for e in errors})
        raise ApiError("VALIDATION_FAILED", INVALID, errors=[{"field": f, "message": m} for f, m in unique])

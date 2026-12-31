"""The optimisation problem of a request: decision variables as lists of levels, and request checks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from bm_common import validation
from bm_common.problems import ApiError

SOLVERS = ("DIFFERENTIAL_EVOLUTION", "PSO", "MILP", "GRID", "EXHAUSTIVE")
TYPES = ("SET_SETPOINT", "HVAC_REDUCE", "HVAC_OFF")
DEFAULT_LEVELS = 20                 # steps of a variable without its own step
MAX_VARIABLES, MAX_LEVELS, MAX_SEEDS, MAX_EVALUATIONS = 64, 200, 50, 2000
FIELDS = {"building_id", "start", "horizon_min", "decision_variables", "seed_candidates", "weights", "constraints",
          "solver", "budget", "random_seed"}


@dataclass(frozen=True)
class Variable:
    """One zone's action in one window. levels[0] is None: leave the zone alone then."""
    zone_id: str
    action_type: str
    duration_min: int
    levels: tuple[float | None, ...]
    start_offset_min: int = 0

    def action(self, index: int) -> dict[str, Any]:
        value = self.levels[index]
        if value is None:           # named, so that every candidate simulates the same zones
            return {"zone_id": self.zone_id, "action_type": "NO_ACTION", "duration_min": 0}
        out = {"zone_id": self.zone_id, "action_type": self.action_type, "duration_min": self.duration_min}
        if self.start_offset_min:
            out["start_offset_min"] = self.start_offset_min
        return out if self.action_type == "HVAC_OFF" else {**out, "value": value}


def named(variables: tuple[Variable, ...], vector: tuple[int, ...]) -> list[dict[str, Any]]:
    """The actions of a candidate. A zone without any is named once with NO_ACTION, so that it is simulated too."""
    acts = [v.action(k) for v, k in zip(variables, vector) if v.levels[k] is not None]
    acted = {a["zone_id"] for a in acts}
    return acts + [v.action(0) for v in {v.zone_id: v for v in variables}.values() if v.zone_id not in acted]


@dataclass(frozen=True)
class Weights:
    alpha: float
    beta: float
    gamma: float


@dataclass(frozen=True)
class Problem:
    building_id: str
    start: str
    horizon_min: int
    variables: tuple[Variable, ...]
    seeds: tuple[dict[str, Any], ...]
    weights: Weights
    solver: str = "DIFFERENTIAL_EVOLUTION"
    use_comfort: bool = True
    hard_limits: bool = True
    assume_occupied: bool = False
    max_evaluations: int = 200
    max_seconds: float = 30.0
    seed: int = 42
    raw: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def combinations(self) -> int:
        return math.prod(len(v.levels) for v in self.variables)


def levels(action_type: str, low: float, high: float, step: float | None) -> tuple[float | None, ...]:
    """None (leave alone) and then every value of the range; HVAC_REDUCE 1 is the same as leaving alone."""
    if action_type == "HVAC_OFF":
        return (None, 0.0) if high >= 1 else (None,)
    step = step or (high - low) / DEFAULT_LEVELS
    values = [round(low + i * step, 4) for i in range(int(math.floor((high - low) / step + 1e-9)) + 1)] if step else [low]
    return (None, *(v for v in values if not (action_type == "HVAC_REDUCE" and v >= 1.0)))


def weights(raw: Any, name: str, errors: validation.Errors) -> Weights | None:
    if not isinstance(raw, dict) or set(raw) != {"alpha", "beta", "gamma"}:
        errors.append({"field": name, "message": "an object with alpha, beta and gamma"})
        return None
    before = len(errors)
    for k in ("alpha", "beta", "gamma"):
        validation.number(raw[k], f"{name}.{k}", errors, low=0)
    if len(errors) == before and sum(raw.values()) <= 0:
        errors.append({"field": name, "message": "at least one weight above 0"})
    return Weights(*(float(raw[k]) for k in ("alpha", "beta", "gamma"))) if len(errors) == before else None


def parse(body: Any) -> Problem:
    """The problem of an OptimizeRequest; 400 with every field error. Values the twin or S2 own (does the
    building exist, does the zone take this action) are checked there."""
    if not isinstance(body, dict):
        raise ApiError("VALIDATION_FAILED", "Request body must be a JSON object")
    errors: validation.Errors = [{"field": k, "message": "unknown field"} for k in sorted(set(body) - FIELDS)]
    if not isinstance(body.get("building_id"), str) or not body["building_id"]:
        errors.append({"field": "building_id", "message": "required"})
    validation.utc_time(body.get("start"), "start", errors)
    horizon = body.get("horizon_min")
    validation.number(horizon, "horizon_min", errors, integer=True, low=15, high=2880)
    if validation.is_number(horizon) and horizon % 15:
        errors.append({"field": "horizon_min", "message": "a multiple of 15"})
    variables = _variables(body.get("decision_variables"), horizon, errors)
    seeds = _seeds(body.get("seed_candidates"), errors)
    w = weights(body.get("weights"), "weights", errors)
    solver = body.get("solver") or SOLVERS[0]
    if solver not in SOLVERS:
        errors.append({"field": "solver", "message": "one of " + ", ".join(SOLVERS)})
    constraints = _options(body.get("constraints"), "constraints", ("use_comfort_constraints", "hard_temperature_limits", "assume_occupied"), errors)
    for k, v in constraints.items():
        if not isinstance(v, bool):
            errors.append({"field": f"constraints.{k}", "message": "true or false"})
    budget = _options(body.get("budget"), "budget", ("max_evaluations", "max_seconds"), errors)
    evaluations, seconds = budget.get("max_evaluations", 200), budget.get("max_seconds", 30)
    validation.number(evaluations, "budget.max_evaluations", errors, integer=True, low=1, high=MAX_EVALUATIONS)
    validation.number(seconds, "budget.max_seconds", errors, low=0.001, high=600)
    seed = body.get("random_seed")
    validation.number(seed, "random_seed", errors, integer=True, low=0, nullable=True)
    validation.raise_if(errors, "Invalid optimisation request")
    problem = Problem(body["building_id"], body["start"], int(horizon), tuple(variables), tuple(seeds), w, solver,
                      constraints.get("use_comfort_constraints", True), constraints.get("hard_temperature_limits", True),
                      constraints.get("assume_occupied", False), int(evaluations), float(seconds), 42 if seed is None else int(seed), body)
    if solver == "EXHAUSTIVE":
        if any(v.get("step") is None and v["action_type"] != "HVAC_OFF" for v in body["decision_variables"]):
            errors.append({"field": "decision_variables", "message": "EXHAUSTIVE needs a step for every variable"})
        elif problem.combinations > problem.max_evaluations:
            errors.append({"field": "budget.max_evaluations",
                           "message": f"EXHAUSTIVE needs {problem.combinations} evaluations"})
        validation.raise_if(errors, "Invalid optimisation request")
    return problem


def _options(raw: Any, name: str, known: tuple[str, ...], errors: validation.Errors) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or set(raw) - set(known):
        errors.append({"field": name, "message": "an object with only " + ", ".join(known)})
        return {}
    return raw


def _variables(raw: Any, horizon: Any, errors: validation.Errors) -> list[Variable]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_VARIABLES:
        errors.append({"field": "decision_variables", "message": f"1 to {MAX_VARIABLES} variables"})
        return []
    out: list[Variable] = []
    for i, v in enumerate(raw):
        at, before = f"decision_variables[{i}]", len(errors)
        if not isinstance(v, dict) or set(v) - {"zone_id", "action_type", "min", "max", "step", "duration_min", "start_offset_min"}:
            errors.append({"field": at, "message": "a DecisionVariable object"})
            continue
        if not isinstance(v.get("zone_id"), str) or not v["zone_id"]:
            errors.append({"field": f"{at}.zone_id", "message": "required"})
        kind = v.get("action_type")
        if kind not in TYPES:
            errors.append({"field": f"{at}.action_type", "message": "one of " + ", ".join(TYPES)})
        low, high = (0, 1) if kind in ("HVAC_REDUCE", "HVAC_OFF") else (5, 40)
        validation.number(v.get("min"), f"{at}.min", errors, low=low, high=high)
        validation.number(v.get("max"), f"{at}.max", errors, low=low, high=high)
        validation.number(v.get("step"), f"{at}.step", errors, low=1e-4, nullable=True)
        validation.number(v.get("duration_min"), f"{at}.duration_min", errors, integer=True, low=15,
                          high=horizon if validation.is_number(horizon) else None)
        offset = v.get("start_offset_min", 0)
        validation.number(offset, f"{at}.start_offset_min", errors, integer=True, low=0)
        if len(errors) > before:
            continue
        if offset % 15 or offset + v["duration_min"] > (horizon if validation.is_number(horizon) else offset + v["duration_min"]):
            errors.append({"field": f"{at}.start_offset_min", "message": "a multiple of 15, and the window ends within the horizon"})
            continue
        if any(o.zone_id == v["zone_id"] and o.start_offset_min < offset + v["duration_min"] and offset < o.start_offset_min + o.duration_min for o in out):
            errors.append({"field": f"{at}.zone_id", "message": "a zone can have one variable per window; these overlap"})
            continue
        if v["min"] > v["max"] or v["duration_min"] % 15:
            errors.append({"field": at, "message": "min <= max, and duration_min a multiple of 15"})
            continue
        if v.get("step") and (v["max"] - v["min"]) / v["step"] > MAX_LEVELS:
            errors.append({"field": f"{at}.step", "message": f"at most {MAX_LEVELS} steps"})
            continue
        out.append(Variable(v["zone_id"], kind, int(v["duration_min"]), levels(kind, v["min"], v["max"], v.get("step")), int(offset)))
    return out


def _seeds(raw: Any, errors: validation.Errors) -> list[dict[str, Any]]:
    if raw is None:
        return []
    ok = isinstance(raw, list) and len(raw) <= MAX_SEEDS and all(
        isinstance(c, dict) and set(c) == {"candidate_id", "actions"} and isinstance(c["candidate_id"], str)
        and 1 <= len(c["candidate_id"]) <= 200 and isinstance(c["actions"], list) and c["actions"]
        and all(isinstance(a, dict) and isinstance(a.get("zone_id"), str) for a in c["actions"]) for c in raw)
    if not ok:
        errors.append({"field": "seed_candidates", "message": f"up to {MAX_SEEDS} candidates with candidate_id and actions"})
        return []
    if len({c["candidate_id"] for c in raw}) != len(raw):
        errors.append({"field": "seed_candidates", "message": "candidate_id used twice"})
    return raw

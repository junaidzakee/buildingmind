"""Request checks of the API: 400 with every field error."""

from __future__ import annotations

from typing import Any

import pandas as pd

from agentic.evaluation.experiment import POLICIES
from agentic.tools.llm import Llm
from agentic.workflows import scopes
from bm_common import validation
from bm_common.problems import ApiError

TRIGGERS = ("SCHEDULE", "ANOMALY", "OPERATOR", "EXPERIMENT")
MODES = ("OFF", "RECOMMEND", "AUTO_WITHIN_LIMITS")
DECISIONS = ("APPROVED", "REJECTED", "EXPIRED")
MAX_DAYS = 62
NOT_FOR = {scopes.SCHEDULE: "RULE_BASED", scopes.LIGHTING: "OPTIMISATION"}      # the policy a scope does not have


def _object(body: Any, known: set[str]) -> validation.Errors:
    if not isinstance(body, dict):
        raise ApiError("VALIDATION_FAILED", "Request body must be a JSON object")
    return [{"field": k, "message": "unknown field"} for k in sorted(set(body) - known)]


def _text(body: dict[str, Any], field: str, errors: validation.Errors) -> None:
    if not isinstance(body.get(field), str) or not body[field]:
        errors.append({"field": field, "message": "required"})


def _one_of(value: Any, field: str, allowed: tuple[str, ...], errors: validation.Errors) -> None:
    if not isinstance(value, str) or value not in allowed:
        errors.append({"field": field, "message": "one of " + ", ".join(allowed)})


def _weights(raw: Any, field: str, errors: validation.Errors) -> None:
    if not isinstance(raw, dict) or set(raw) != {"alpha", "beta", "gamma"}:
        errors.append({"field": field, "message": "an object with alpha, beta and gamma"})
        return
    before = len(errors)
    for k, v in raw.items():
        validation.number(v, f"{field}.{k}", errors, low=0)
    if len(errors) == before and sum(raw.values()) <= 0:
        errors.append({"field": field, "message": "at least one weight above 0"})


def cycle(body: Any) -> dict[str, Any]:
    errors = _object(body, {"building_id", "trigger", "policy", "autonomy_mode", "weights", "simulation_time", "experiment_run_id", "scope"})
    _text(body, "building_id", errors)
    trigger = body.get("trigger")
    if not isinstance(trigger, dict) or set(trigger) - {"type", "ref"} or not isinstance(trigger.get("ref"), (str, type(None))):
        errors.append({"field": "trigger", "message": "an object with type and ref"})
    else:
        _one_of(trigger.get("type"), "trigger.type", TRIGGERS, errors)
    _one_of(body.get("policy"), "policy", POLICIES, errors)
    _one_of(body.get("autonomy_mode"), "autonomy_mode", MODES, errors)
    _weights(body.get("weights"), "weights", errors)
    if body.get("scope") is not None:
        _one_of(body["scope"], "scope", scopes.SCOPES, errors)
        if isinstance(body["scope"], str) and NOT_FOR.get(body["scope"]) == body.get("policy"):
            errors.append({"field": "policy", "message": f"{body['policy']} cannot decide {body['scope']}"})
    validation.utc_time(body.get("simulation_time"), "simulation_time", errors, required=False)
    if body.get("experiment_run_id") is not None:
        errors.append({"field": "experiment_run_id", "message": "experiments run with POST /v1/experiments/run"})
    validation.raise_if(errors, "Invalid cycle request")
    return body


def answer(body: Any) -> dict[str, Any]:
    errors = _object(body, {"recommendation_id", "decision", "operator", "note"})
    _text(body, "recommendation_id", errors)
    _text(body, "operator", errors)
    _one_of(body.get("decision"), "decision", DECISIONS, errors)
    validation.raise_if(errors, "Invalid decision")
    return body


def experiment(body: Any, llm: Llm) -> dict[str, Any]:
    errors = _object(body, {"experiment_id", "building_id", "period", "environment", "policies", "weight_sets", "cycle_interval_min",
                            "unnecessary_action_threshold_pct", "random_seed"})
    _text(body, "experiment_id", errors)
    _text(body, "building_id", errors)
    period = body.get("period") if isinstance(body.get("period"), dict) else {}
    start, end = (validation.utc_time(period.get(k), f"period.{k}", errors) for k in ("start", "end"))
    if start is not None and end is not None:
        if start != start.normalize() or end != end.normalize():
            errors.append({"field": "period", "message": "whole days, 00:00 UTC to 00:00 UTC"})
        elif not pd.Timedelta(0) < end - start <= pd.Timedelta(days=MAX_DAYS):
            errors.append({"field": "period", "message": f"1 to {MAX_DAYS} days"})
    if body.get("environment") != "DATA_DRIVEN_TWIN":
        errors.append({"field": "environment", "message": "only DATA_DRIVEN_TWIN is available"})
    policies = validation.str_list(body.get("policies"), "policies", errors)
    for p in policies or []:
        _one_of(p, "policies", POLICIES, errors)
    sets = body.get("weight_sets")
    if not isinstance(sets, list) or not 1 <= len(sets) <= 10:
        errors.append({"field": "weight_sets", "message": "1 to 10 weight sets"})
    else:
        for i, w in enumerate(sets):
            _weights(w, f"weight_sets[{i}]", errors)
    interval = body.get("cycle_interval_min", 60)
    validation.number(interval, "cycle_interval_min", errors, integer=True, low=60, high=240)
    if validation.is_number(interval) and interval % 15:
        errors.append({"field": "cycle_interval_min", "message": "a multiple of 15"})
    validation.number(body.get("unnecessary_action_threshold_pct", 2.0), "unnecessary_action_threshold_pct", errors, low=0)
    validation.number(body.get("random_seed"), "random_seed", errors, integer=True, low=0, nullable=True)
    validation.raise_if(errors, "Invalid experiment")
    if "AGENTIC" in body["policies"] and (problem := llm.problem()):
        raise ApiError("MODEL_NOT_READY", f"The AGENTIC policy cannot run: {problem}. The other policies can be compared")
    return body

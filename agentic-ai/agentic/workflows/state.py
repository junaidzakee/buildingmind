"""State of one decision cycle. JSON values only: LangGraph stores it in PostgreSQL after every step."""

from __future__ import annotations

import operator
from datetime import UTC, datetime
from typing import Annotated, Any, TypedDict

import pandas as pd


def merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {**a, **b}


class CycleState(TypedDict, total=False):
    cycle_id: str
    request: dict[str, Any]             # the CycleRequest
    mode: str                           # LIVE (stored, may act) or EXPERIMENT (decides only)
    started_at: str
    at: str                             # the moment in the building's data the decision is about
    replay: bool                        # at lies in the past: the outcome can be simulated at once
    agent_policy: dict[str, Any]
    catalogue: list[dict[str, Any]]
    observation: dict[str, Any]
    findings: Annotated[dict[str, Any], merge]
    candidates: list[dict[str, Any]]
    optimisation: dict[str, Any] | None
    decision: dict[str, Any] | None     # {actions, expected_saving_pct, objective, feasible}
    recommendation: dict[str, Any] | None
    action: dict[str, Any] | None
    outcome: dict[str, Any] | None
    status: str
    no_action_reason: str | None
    fallback_reason: str | None
    decided_at: str | None
    llm_calls: int
    llm_tokens: int
    steps: Annotated[list[dict[str, Any]], operator.add]


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def iso(t: Any) -> str:
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def shift(at: str, minutes: int) -> str:
    return iso(pd.Timestamp(at) + pd.Timedelta(minutes=minutes))

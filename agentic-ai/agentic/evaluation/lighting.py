"""What switching lights off in empty rooms would have saved, hour by hour over past days (S5_AGENTIC_AI.md section 3b).

    python -m agentic.evaluation.lighting b-robod 2021-09-26T16:00:00Z 2021-10-01T16:00:00Z ...    # pairs of start and end

Each policy decides every hour from the last complete 15 minutes; the measured lighting power of the hour says what it saves.
Reads through the other services like a live cycle and stores nothing.
"""

from __future__ import annotations

import json
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from agentic.tools.services import Tools
from agentic.workflows import scopes
from agentic.workflows.cycle import CycleGraph
from agentic.workflows.state import iso, now_iso
from bm_common.problems import ApiError

POLICIES = ("RULE_BASED", "AGENTIC")


def hour(tools: Tools, graph: Any, building_id: str, at: str) -> dict[str, dict[str, Any]] | None:
    """One hour for every policy, or None when it was not measured."""
    try:
        zones = [z["zone_id"] for z in tools.building_state(building_id, scopes.shift(at, -scopes.STEP_MIN))["zones"]
                 if scopes.light(z) is not None and scopes.present(z) is not None]
        nothing = scopes.realised_lighting(tools, building_id, at, zones, [])
    except ApiError as exc:
        if exc.code == "NOT_FOUND":
            return None
        raise
    setup = {"agent_policy": {"building_id": building_id, "kill_switch": False, "unnecessary_action_threshold_pct": 2.0, "zones": [
        {"zone_id": z, "autonomy_mode": "AUTO_WITHIN_LIMITS", "allowed_actions": ["LIGHTING_OFF"]} for z in zones]}}
    out: dict[str, dict[str, Any]] = {"NO_ACTION": {"total": nothing["total_kwh"] if nothing else 0.0}}
    for policy in POLICIES:
        s = graph.invoke({"cycle_id": str(uuid.uuid4()), "mode": "EXPERIMENT", "started_at": now_iso(), "status": "RUNNING", "steps": [], "request": {
            "building_id": building_id, "trigger": {"type": "EXPERIMENT"}, "policy": policy, "autonomy_mode": "AUTO_WITHIN_LIMITS", "scope": scopes.LIGHTING,
            "weights": {"alpha": 0.6, "beta": 0.3, "gamma": 0.1}, "simulation_time": at, "experiment": setup}})
        failed = [x["error"]["detail"] for x in s["steps"] if x["node"] in ("observe", "reason.occupancy") and x.get("error")]
        if failed:
            raise ApiError("DEPENDENCY_UNAVAILABLE", f"{at} {policy}: {failed[0]}")
        actions = s["decision"]["actions"] if s["status"] == "COMPLETED" else []
        effect = scopes.realised_lighting(tools, building_id, at, zones, actions) if actions else None
        out[policy] = {"actions": len(actions), "saved": effect["energy_kwh"] if effect else 0.0, "dark": effect["added_violation_zone_h"] if effect else 0.0}
    return out


def evaluate(building_id: str, periods: list[tuple[str, str]], tools: Tools | None = None) -> dict[str, Any]:
    tools = tools or Tools()
    graph = CycleGraph(tools).graph
    times = [iso(t) for a, b in periods for t in pd.date_range(a, b, freq="h", inclusive="left")]
    with ThreadPoolExecutor(6) as pool:
        hours = [h for h in pool.map(lambda t: hour(tools, graph, building_id, t), times) if h is not None]
    total = sum(h["NO_ACTION"]["total"] for h in hours)
    return {"building_id": building_id, "hours": len(hours), "lighting_kwh": round(total, 2), "policies": {p: {
        "saved_kwh": round(sum(h[p]["saved"] for h in hours), 2), "saving_pct": round(100 * sum(h[p]["saved"] for h in hours) / total, 2) if total else None,
        "rooms_switched_off": sum(h[p]["actions"] for h in hours), "somebody_entered": sum(round(h[p]["dark"] / 0.25) for h in hours),
        "dark_zone_h": sum(h[p]["dark"] for h in hours)} for p in POLICIES}}


if __name__ == "__main__":
    ends = sys.argv[2:]
    if not ends or len(ends) % 2:
        sys.exit(__doc__)
    print(json.dumps(evaluate(sys.argv[1], list(zip(ends[::2], ends[1::2]))), indent=1))

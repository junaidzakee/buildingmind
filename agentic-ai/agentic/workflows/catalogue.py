"""The action catalogue: what may be tried in which zone. Everything a planner proposes is checked against it."""

from __future__ import annotations

from typing import Any

REDUCE_MIN = 0.5
SETPOINT_REACH_K = 2.0
DURATIONS = [30, 60, 90, 120]
WINDOW_MIN = 240                        # a decision is judged over 4 hours from its start
OPTIMISED = "HVAC_REDUCE"               # what the optimiser varies when no planner named an action type


def build(zones: list[dict[str, Any]], policy: dict[str, Any], reduce_step: float = 0.1) -> list[dict[str, Any]]:
    """Per zone the action types its policy allows, with value ranges. Zones whose autonomy is OFF are left out."""
    state = {z["zone_id"]: z for z in zones}
    out = []
    for p in policy["zones"]:
        z = state.get(p["zone_id"])
        if z is None or p["autonomy_mode"] == "OFF" or p.get("max_actions_per_hour") == 0:
            continue
        actions: dict[str, Any] = {}
        allowed = p.get("allowed_actions", [])
        if "HVAC_REDUCE" in allowed:
            actions["HVAC_REDUCE"] = {"min": REDUCE_MIN, "max": 1.0, "step": reduce_step}
        if "SET_SETPOINT" in allowed and z.get("setpoint_degc") is not None:
            low = max(p["hard_t_min_degc"], z["setpoint_degc"] - SETPOINT_REACH_K)
            high = min(p["hard_t_max_degc"], z["setpoint_degc"] + SETPOINT_REACH_K)
            if low < high:
                actions["SET_SETPOINT"] = {"min": round(low, 1), "max": round(high, 1), "step": 0.5}
        if "HVAC_OFF" in allowed:
            actions["HVAC_OFF"] = {"min": 0, "max": 1, "step": 1}
        if actions:
            out.append({"zone_id": p["zone_id"], "actions": actions})
    return out


def check(actions: list[dict[str, Any]], catalogue: list[dict[str, Any]], durations: list[int]) -> tuple[list[dict[str, Any]], str | None]:
    """The proposed actions, values set to the nearest step, or the reason they are refused."""
    zones, out = {c["zone_id"]: c["actions"] for c in catalogue}, []
    for a in actions:
        kind, value, limit = a["action_type"], a.get("value"), zones.get(a["zone_id"], {}).get(a["action_type"])
        if limit is None:
            return [], f"{kind} is not in the catalogue of zone {a['zone_id']}"
        if a["zone_id"] in {o["zone_id"] for o in out}:
            return [], f"two actions for zone {a['zone_id']}"
        if a["duration_min"] not in durations:
            return [], f"a duration of {a['duration_min']} min is not in the catalogue"
        act = {"zone_id": a["zone_id"], "action_type": kind, "duration_min": a["duration_min"]}
        if kind != "HVAC_OFF":
            if value is None or not limit["min"] <= value <= limit["max"]:
                return [], f"{kind} {value} is outside {limit['min']:g} to {limit['max']:g}"
            value = round(limit["min"] + round((value - limit["min"]) / limit["step"]) * limit["step"], 4)
            if kind == "HVAC_REDUCE" and value >= 1:
                continue                # changes nothing
            act["value"] = value
        out.append(act)
    return (out, None) if out else ([], "no action that changes anything")


def variables(catalogue: list[dict[str, Any]], candidates: list[dict[str, Any]] | None, duration: int = 60) -> list[dict[str, Any]]:
    """What the optimiser may vary: every zone of the catalogue. The candidates choose the action type and duration of the
    zones they name (the first one named for a zone); every other zone gets HVAC_REDUCE."""
    out: dict[str, dict[str, Any]] = {}
    ranges = {c["zone_id"]: c["actions"] for c in catalogue}
    named = [a for c in candidates or [] for a in c["actions"]]
    rest = [{"zone_id": z, "action_type": OPTIMISED, "duration_min": duration} for z in ranges]
    for a in [*named, *rest]:
        limit = ranges.get(a["zone_id"], {}).get(a["action_type"])
        if limit and a["zone_id"] not in out:
            out[a["zone_id"]] = {"zone_id": a["zone_id"], "action_type": a["action_type"], **limit, "duration_min": a["duration_min"]}
    return list(out.values())

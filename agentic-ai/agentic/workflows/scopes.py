"""The two kinds of decision beside the next hour's heating and cooling: an operating schedule for the next 24 hours
(HVAC_SCHEDULE) and lights off in empty rooms (LIGHTING). Rules: docs/research/S5_AGENTIC_AI.md section 3b."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from agentic.agents import specialists
from agentic.tools.services import Tools
from agentic.workflows import catalogue as cat
from agentic.workflows.state import shift

HVAC, SCHEDULE, LIGHTING = SCOPES = ("HVAC", "HVAC_SCHEDULE", "LIGHTING")
DAY_MIN, STEP_MIN, HOUR_MIN = 24 * 60, 15, 60
BLOCK_MIN = 240                         # also the longest single action the backend's safety policy accepts
BLOCK_STEP = 0.25                       # keep 50, 75 or 100%
LIGHTS_ON_KW = 0.01
WINDOWS = {HVAC: cat.WINDOW_MIN, SCHEDULE: DAY_MIN, LIGHTING: HOUR_MIN}       # what the expected saving covers


def scope_of(request: dict[str, Any]) -> str:
    return request.get("scope") or HVAC


# ---------------------------------------------------------------- operating schedule

def blocks(catalogue: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The optimiser's variables: every zone that allows HVAC_REDUCE, in every block of the day."""
    return [{"zone_id": c["zone_id"], "action_type": "HVAC_REDUCE", "min": limit["min"], "max": limit["max"], "step": BLOCK_STEP,
             "duration_min": BLOCK_MIN, "start_offset_min": start}
            for c in catalogue if (limit := c["actions"].get("HVAC_REDUCE")) for start in range(0, DAY_MIN, BLOCK_MIN)]


def running_by_hour(tools: Tools, building_id: str, at: str, hours: int = 24) -> list[set[str]]:
    """For each hour, the zones whose heating or cooling was measured as running at some time in it."""
    def zones(minute: int) -> set[str]:
        return specialists.running_zones(specialists.summarise_state(tools.building_state(building_id, shift(at, minute))))

    with ThreadPoolExecutor(8) as pool:
        steps = list(pool.map(zones, range(0, hours * HOUR_MIN, STEP_MIN)))
    return [set().union(*steps[i:i + 4]) for i in range(0, len(steps), 4)]


def realised_schedule(tools: Tools, building_id: str, at: str, actions: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The day simulated again with only the hours in which heating or cooling was measured as running in the zone."""
    running = running_by_hour(tools, building_id, at)
    counted = [{**a, "start_offset_min": m, "duration_min": HOUR_MIN} for a in actions
               for m in range(a.get("start_offset_min", 0), a.get("start_offset_min", 0) + a["duration_min"], HOUR_MIN) if a["zone_id"] in running[m // HOUR_MIN]]
    r = tools.simulate(building_id, at, DAY_MIN, [{"candidate_id": "done", "actions": counted}])["results"][0]
    base = r["baseline"]["energy_kwh"]
    if not counted:
        return {"saving_pct": 0.0, "hours": 24, "added_violation_zone_h": 0.0}
    if r["delta"]["energy_pct"] is None:
        return None
    return {"saving_pct": round(100 * (base - r["result"]["energy_kwh"]) / base, 2) + 0.0, "hours": 24,
            "added_violation_zone_h": r["comfort"].get("added_violation_zone_h", 0.0)}


# ---------------------------------------------------------------- lighting

def light(zone: dict[str, Any]) -> float | None:
    return (zone.get("equipment") or {}).get("lighting_power_kw")


def present(zone: dict[str, Any]) -> bool | None:
    return (zone.get("occupancy") or {}).get("presence")


def lighting_catalogue(raw: dict[str, Any], policy: dict[str, Any]) -> list[dict[str, Any]]:
    """Zones whose policy allows LIGHTING_OFF and whose lighting power and occupancy are measured now."""
    allowed = {p["zone_id"] for p in policy["zones"] if p["autonomy_mode"] != "OFF" and p.get("max_actions_per_hour") != 0
               and "LIGHTING_OFF" in p.get("allowed_actions", [])}
    return [{"zone_id": z["zone_id"], "actions": {"LIGHTING_OFF": {"min": 0, "max": 1, "step": 1}}, "lighting_kw": light(z), "occupied": present(z)}
            for z in raw["zones"] if z["zone_id"] in allowed and light(z) is not None and present(z) is not None]


def lights_off(catalogue: list[dict[str, Any]], predicted: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The rooms to switch off. predicted: the occupancy agent's finding; None: only what was measured (RULE_BASED)."""
    return [{"zone_id": c["zone_id"], "action_type": "LIGHTING_OFF", "duration_min": HOUR_MIN} for c in catalogue
            if not c["occupied"] and c["lighting_kw"] > LIGHTS_ON_KW
            and (predicted is None or predicted[c["zone_id"]]["presence_prob_next_hour"] < specialists.LOW_PRESENCE)]


def lighting_decision(catalogue: list[dict[str, Any]], actions: list[dict[str, Any]]) -> dict[str, Any]:
    chosen, total = {a["zone_id"] for a in actions}, sum(c["lighting_kw"] for c in catalogue)
    saved = sum(c["lighting_kw"] for c in catalogue if c["zone_id"] in chosen)
    return {"actions": actions, "expected_saving_pct": round(100 * saved / total, 2) if total else 0.0, "energy_kwh": saved * HOUR_MIN / 60,
            "feasible": True, "expected_comfort": None, "scenario_id": None}


def realised_lighting(tools: Tools, building_id: str, at: str, zones: list[str], actions: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Measured lighting energy of the steps before anyone entered. Unknown occupancy ends the saving too, but is not counted as dark."""
    off, total, saved, dark = {a["zone_id"] for a in actions}, 0.0, 0.0, 0.0
    for minute in range(0, HOUR_MIN, STEP_MIN):
        state = {z["zone_id"]: z for z in tools.building_state(building_id, shift(at, minute))["zones"]}
        for zone in zones:
            z = state.get(zone, {})
            kwh = (light(z) or 0.0) * STEP_MIN / 60
            total += kwh
            if zone in off:
                if present(z) is False:
                    saved += kwh
                else:
                    off.discard(zone)
                    dark += STEP_MIN / 60 if present(z) else 0.0
    if total <= 0:
        return None
    return {"saving_pct": round(100 * saved / total, 2), "hours": 1, "added_violation_zone_h": dark, "energy_kwh": saved, "total_kwh": total}


# ---------------------------------------------------------------- text

def clock(at: str, minutes: int) -> str:
    return pd.Timestamp(shift(at, minutes)).strftime("%H:%M")


def describe_schedule(at: str, actions: list[dict[str, Any]]) -> str:
    """Neighbouring blocks of a zone with the same value read as one."""
    spans: list[dict[str, Any]] = []
    for a in sorted(actions, key=lambda a: (a["zone_id"], a.get("start_offset_min", 0))):
        start, last = a.get("start_offset_min", 0), spans[-1] if spans else None
        if last and (last["zone"], last["value"], last["end"]) == (a["zone_id"], a["value"], start):
            last["end"] += a["duration_min"]
        else:
            spans.append({"zone": a["zone_id"], "value": a["value"], "start": start, "end": start + a["duration_min"]})
    return "; ".join(f"{s['zone']}: heating and cooling at {s['value']:.0%} from {clock(at, s['start'])} to {clock(at, s['end'])} UTC" for s in spans)

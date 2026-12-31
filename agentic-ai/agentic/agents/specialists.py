"""The specialist agents: each asks one module and turns the answer into a short structured finding.

No LLM here: every number in a finding comes from a module. A finding a module cannot give is recorded as missing with
the reason and the cycle goes on (API_CONTRACTS section 10).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from agentic.tools.services import Tools
from agentic.workflows.state import shift

RUNNING_KW = 0.05                       # below this the building's heating and cooling count as off
VALVE_OPEN = 0.05
LOW_PRESENCE = 0.5
RULE_PEOPLE = 5                         # the specification's rule: IF occupancy < 5 THEN reduce HVAC


# ---------------------------------------------------------------- digital twin agent (observe)

def summarise_state(state: dict[str, Any]) -> dict[str, Any]:
    building = state.get("building", {})
    parts = [building.get(k) for k in ("heating_power_kw", "cooling_power_kw") if building.get(k) is not None]
    signed = building.get("hvac_power_kw")              # one meter for both: heating positive, cooling negative
    hvac = sum(abs(p) for p in parts) if parts else None if signed is None else abs(signed)
    zones = [{"zone_id": z["zone_id"], "air_temperature_degc": z.get("air_temperature_degc"), "setpoint_degc": z.get("setpoint_degc"),
              "hvac_mode": z.get("hvac_mode"), "valve_position": z.get("valve_position"), "occupancy": z.get("occupancy")}
             for z in state["zones"]]
    return {"at": state["at"], "freshness_s": state["freshness_s"], "outdoor_temperature_degc": (state.get("weather") or {}).get("outdoor_temperature_degc"),
            "hvac_kw": None if hvac is None else round(hvac, 3), "electric_kw": building.get("electric_power_kw"),
            "electric_gross_kw": building.get("electric_power_gross_kw"),
            "occupancy_synthetic": building.get("occupancy_synthetic"), "zones": zones}


def hvac_running(observation: dict[str, Any]) -> bool:
    """Whether heating or cooling runs now; unknown counts as running, so that nothing is missed."""
    if observation["hvac_kw"] is not None:
        return observation["hvac_kw"] > RUNNING_KW
    valves = [z["valve_position"] for z in observation["zones"] if z["valve_position"] is not None]
    return not valves or max(valves) > VALVE_OPEN


def running_zones(observation: dict[str, Any]) -> set[str]:
    """The zones heating or cooling runs in now; what is not measured counts as running."""
    if not hvac_running(observation):
        return set()
    return {z["zone_id"] for z in observation["zones"] if z["valve_position"] is None or z["valve_position"] > VALVE_OPEN}


def people(zone: dict[str, Any], synthetic: float | None) -> float | None:
    """People in a zone for the rule: a count; 0 when nobody is present; None when that is not known. The synthetic
    schedule is for the whole building, so it says something about a zone only when the building is below the limit."""
    occupancy = zone.get("occupancy") or {}
    if occupancy.get("count") is not None:
        return float(occupancy["count"])
    if occupancy.get("presence") is not None:
        return None if occupancy["presence"] else 0.0
    return synthetic if synthetic is not None and synthetic < RULE_PEOPLE else None


# ---------------------------------------------------------------- energy agent (S1)

def energy(tools: Tools, building_id: str, at: str, observation: dict[str, Any]) -> tuple[dict[str, Any], str]:
    gross = observation["electric_gross_kw"] is not None
    target, actual = ("electric_power_gross", observation["electric_gross_kw"]) if gross else ("electric_power_total", observation["electric_kw"])
    ahead = tools.forecast(building_id, target, at, [60])["forecasts"][0]
    finding: dict[str, Any] = {"target": target, "actual_kw": actual, "forecast_next_hour_kw": round(ahead["value"], 3)}
    if actual is not None:
        now = tools.forecast(building_id, target, shift(at, -60), [60])["forecasts"][0]
        upper = now.get("upper")
        finding |= {"expected_now_kw": round(now["value"], 3), "expected_upper_kw": None if upper is None else round(upper, 3),
                    "above_expected": upper is not None and actual > upper}
    verdict = "above the expected range" if finding.get("above_expected") else "within the expected range"
    shown = "no current reading" if actual is None else f"load {actual:.2f} kW, {verdict} (forecast {finding['expected_now_kw']:.2f} kW)"
    return finding, f"{shown}; next hour {finding['forecast_next_hour_kw']:.2f} kW"


# ---------------------------------------------------------------- occupancy agent (S2)

def occupancy(tools: Tools, building_id: str, zones: list[str], at: str) -> tuple[dict[str, Any], str]:
    """The newest complete step is the one before `at`; its 15 and 60 min horizons are `at` and `at` + 45 min."""
    answer = tools.occupancy(building_id, zones, shift(at, -15), [15, 60])
    out = {}
    for z in answer["predictions"]:
        points = {f["horizon_min"]: f for f in z["forecast"]}
        out[z["zone_id"]] = {"presence_now": z["current"].get("presence"), "count_now": z["current"].get("count"),
                             "presence_prob_now": round(points[15]["presence_prob"], 2),
                             "presence_prob_next_hour": round(points[60]["presence_prob"], 2)}
    low = [z for z, f in out.items() if f["presence_prob_next_hour"] < LOW_PRESENCE]
    return out, f"{len(low)} of {len(out)} zones likely empty over the next hour" + (f": {', '.join(low)}" if low else "")


def limits(tools: Tools, zones: list[str], at: str) -> dict[str, Any]:
    keys = ("t_min_degc", "t_max_degc", "hard_t_min_degc", "hard_t_max_degc", "strictness")
    return {z: {k: v for k, v in tools.comfort_limits(z, at).items() if k in keys} for z in zones}


# ---------------------------------------------------------------- anomaly agent (S3)

def anomalies(tools: Tools, building_id: str, at: str, ref: str | None) -> tuple[list[dict[str, Any]], str]:
    """Open anomalies that started in the 24 h before `at`, and the one that started this cycle."""
    events = [e for e in tools.anomalies(building_id, shift(at, -24 * 60)) if pd.Timestamp(e["started_at"]) <= pd.Timestamp(at)]
    if ref and not any(e["id"] == ref for e in events):
        events.insert(0, tools.anomaly(ref))
    keep = ("id", "zone_id", "anomaly_type", "severity", "started_at", "ended_at", "observed_kw", "expected_kw", "deviation_pct", "wasted_kwh")
    out = [{k: e.get(k) for k in keep} for e in events[:10]]
    return out, "no open anomaly" if not out else "; ".join(f"{e['anomaly_type']} {e['severity']}" + (f" in {e['zone_id']}" if e["zone_id"] else "") for e in out[:3])


# ---------------------------------------------------------------- triage

def worth_acting(observation: dict[str, Any], findings: dict[str, Any]) -> tuple[bool, str]:
    """ARCHITECTURE section 6: deviation, anomaly or low occupancy, and heating or cooling that can be reduced."""
    if not hvac_running(observation):
        return False, "heating and cooling are off, so there is nothing to reduce"
    reasons = []
    if findings.get("anomalies"):
        reasons.append("open anomaly")
    if (findings.get("energy") or {}).get("above_expected"):
        reasons.append("load above the expected range")
    predicted = findings.get("occupancy")
    if predicted:
        if any(z["presence_prob_next_hour"] < LOW_PRESENCE for z in predicted.values()):
            reasons.append("a zone is likely empty")
    elif not all((z.get("occupancy") or {}).get("presence") for z in observation["zones"]):
        reasons.append("a zone is not known to be occupied")
    return bool(reasons), "; ".join(reasons) if reasons else "every zone is occupied and nothing deviates from what is expected"

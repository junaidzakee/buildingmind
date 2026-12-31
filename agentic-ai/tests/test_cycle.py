"""One decision cycle, node by node, without a database."""

from __future__ import annotations

import uuid

import pytest

from agentic.agents import specialists
from agentic.settings import get_settings
from agentic.workflows import catalogue as cat
from agentic.workflows.cycle import CycleGraph, realised
from agentic.workflows.state import now_iso
from bm_common.problems import ApiError
from tests.conftest import AT, FakeLlm, request

OUT = ApiError("DEPENDENCY_UNAVAILABLE", "it did not answer")
NODES = ["observe", "reason.energy", "reason.occupancy", "reason.anomaly", "triage", "plan", "simulate", "validate_comfort", "optimise", "decide", "explain",
         "guard", "act", "evaluate"]


def run(tools, llm=None, mode="LIVE", **changes):
    r = request(**{"autonomy_mode": "AUTO_WITHIN_LIMITS", **changes})
    if r["autonomy_mode"] == "AUTO_WITHIN_LIMITS":
        for z in tools.agent_policy["zones"]:
            z["autonomy_mode"] = "AUTO_WITHIN_LIMITS" if z["autonomy_mode"] == "RECOMMEND" else z["autonomy_mode"]
    return CycleGraph(tools, llm or FakeLlm()).graph.invoke(
        {"cycle_id": str(uuid.uuid4()), "request": r, "mode": mode, "started_at": now_iso(), "status": "RUNNING", "steps": []})


def nodes(s):
    return [x["node"] for x in s["steps"]]


def step(s, node):
    return next(x for x in s["steps"] if x["node"] == node)


def test_the_full_agentic_cycle(tools):
    s = run(tools)
    assert nodes(s)[0] == "observe" and set(nodes(s)) == set(NODES) and nodes(s)[4:] == NODES[4:]
    assert s["status"] == "COMPLETED" and not s.get("fallback_reason")
    assert s["decision"]["actions"] == [{"zone_id": "z-a", "action_type": "HVAC_REDUCE", "value": 0.5, "duration_min": 60},     # refined from 0.6
                                         {"zone_id": "z-b", "action_type": "HVAC_REDUCE", "value": 0.5, "duration_min": 60}]     # added by the optimiser
    assert s["recommendation"]["rationale"].startswith("Zone z-a is empty") and s["llm_calls"] == 2 and s["llm_tokens"] == 240
    assert step(s, "plan")["llm"]["model"] == "stand-in"
    assert s["outcome"]["predicted_saving_pct"] == s["outcome"]["realised_saving_pct"] == 12.5 and not s["outcome"]["unnecessary"]
    assert tools.outcomes == [s["outcome"]]


def test_the_optimiser_starts_from_the_candidates_and_varies_every_zone(tools):
    run(tools, FakeLlm([("z-a", "HVAC_REDUCE", 0.72, 90)]))
    assert tools.last_optimise["seed_candidates"] == [{"candidate_id": "plan-1", "actions": [{"zone_id": "z-a", "action_type": "HVAC_REDUCE", "duration_min": 90, "value": 0.7}]}]
    assert [(v["zone_id"], v["action_type"], v["duration_min"]) for v in tools.last_optimise["decision_variables"]] == [("z-a", "HVAC_REDUCE", 90), ("z-b", "HVAC_REDUCE", 60)]
    run(tools, FakeLlm([("z-b", "SET_SETPOINT", 21.5, 60)]))
    assert [(v["zone_id"], v["action_type"]) for v in tools.last_optimise["decision_variables"]] == [("z-b", "SET_SETPOINT"), ("z-a", "HVAC_REDUCE")]


def test_weak_proposals_do_not_make_the_agent_worse_than_the_optimiser(tools):
    alone = run(tools, policy="OPTIMISATION")["decision"]
    for proposal in ([("z-b", "HVAC_REDUCE", 0.9, 60)], [("z-ghost", "HVAC_REDUCE", 0.6, 60)]):
        s = run(tools, FakeLlm(proposal))
        assert s["status"] == "COMPLETED" and s["decision"]["objective"] == alone["objective"] and not s.get("fallback_reason")


def test_the_planner_sees_findings_catalogue_and_earlier_outcomes(tools):
    c = FakeLlm()
    run(tools, c)
    data = c.seen[0]
    assert set(data["findings"]) == {"energy", "occupancy", "comfort_limits", "anomalies"} and data["earlier_outcomes"][0]["zone_id"] == "z-a"
    assert data["action_catalogue"][0]["actions"]["SET_SETPOINT"] == {"min": 20.5, "max": 24.5, "step": 0.5}


@pytest.mark.parametrize("bad", [("z-ghost", "HVAC_REDUCE", 0.6, 60), ("z-a", "HVAC_OFF", None, 60), ("z-a", "HVAC_REDUCE", 0.1, 60),
                                 ("z-a", "SET_SETPOINT", 35.0, 60), ("z-a", "HVAC_REDUCE", 1.0, 60), ("z-a", "HVAC_REDUCE", None, 60)])
def test_a_proposal_outside_the_catalogue_never_reaches_the_twin(tools, bad):
    s = run(tools, FakeLlm([bad]))
    assert "simulate" not in nodes(s) and "0 candidates; 1 refused" in step(s, "plan")["summary"]
    assert tools.last_optimise["seed_candidates"] == [] and {v["action_type"] for v in tools.last_optimise["decision_variables"]} == {"HVAC_REDUCE"}
    s = run(tools, FakeLlm([bad], [("z-a", "HVAC_REDUCE", 0.6, 60)]))
    assert s["status"] == "COMPLETED" and "1 refused" in step(s, "plan")["summary"]


def test_a_candidate_the_twin_has_no_model_for_does_not_stop_the_others(tools):
    tools.no_setpoints = True
    setpoint, reduce = [("z-a", "SET_SETPOINT", 23.0, 60)], [("z-a", "HVAC_REDUCE", 0.6, 60)]
    s = run(tools, FakeLlm(setpoint, reduce))
    assert s["status"] == "COMPLETED" and "1 of 2 candidates simulated" in step(s, "simulate")["summary"]
    assert {a["action_type"] for a in s["decision"]["actions"]} == {"HVAC_REDUCE"}
    s = run(tools, FakeLlm(setpoint))
    assert "none of the candidates" in step(s, "simulate")["summary"] and "validate_comfort" not in nodes(s)
    assert {a["action_type"] for a in s["decision"]["actions"]} == {"HVAC_REDUCE"}


@pytest.mark.parametrize("why", ["no Gemini API key is configured", "Claude gave no usable answer (stop reason refusal)"])
def test_without_a_language_model_the_optimiser_decides_and_the_cycle_says_so(tools, why):
    s = run(tools, FakeLlm(fail=why))
    assert s["fallback_reason"] == why and s["status"] == "COMPLETED"
    assert "simulate" not in nodes(s) and len(s["decision"]["actions"]) == 2         # every zone, as OPTIMISATION
    assert step(s, "explain")["summary"] == "standard text"


def test_the_cost_guard_stops_further_calls(tools, monkeypatch):
    monkeypatch.setenv("BM_LLM_MAX_CALLS", "1")
    get_settings.cache_clear()
    try:
        c = FakeLlm()
        s = run(tools, c)
    finally:
        get_settings.cache_clear()
    assert len(c.seen) == 1 and s["status"] == "COMPLETED" and "cost limit" in step(s, "explain")["summary"]


@pytest.mark.parametrize("tool, node, key", [("forecast", "reason.energy", "energy"), ("occupancy", "reason.occupancy", "occupancy"), ("anomalies", "reason.anomaly", "anomalies")])
def test_a_missing_specialist_is_recorded_and_the_cycle_goes_on(tools, tool, node, key):
    tools.down[tool] = OUT
    s = run(tools)
    assert s["findings"][key] is None and step(s, node)["error"]["code"] == "DEPENDENCY_UNAVAILABLE" and s["status"] == "COMPLETED"


@pytest.mark.parametrize("tool", ["policy", "building_state", "simulate", "optimise", "store_recommendation", "request_action"])
def test_without_twin_optimiser_or_backend_nothing_happens(tools, tool):
    tools.down[tool] = OUT
    s = run(tools)
    assert s["status"] == "NO_ACTION" and "it did not answer" in s["no_action_reason"] and not tools.outcomes
    assert tool == "request_action" or "request_action" not in tools.calls


def test_triage_saves_the_call_to_the_language_model(tools):
    c = FakeLlm()
    tools.hvac_kw = 0.0
    assert "off" in run(tools, c)["no_action_reason"]
    tools.hvac_kw, tools.presence = 1.4, {"z-a": True, "z-b": True}
    assert "occupied" in run(tools, c)["no_action_reason"] and not c.seen
    tools.events = [{"id": "a1", "zone_id": "z-a", "anomaly_type": "HIGH_LOAD", "severity": "HIGH", "started_at": AT}]
    s = run(tools, c)
    assert s["status"] == "COMPLETED" and s["recommendation"]["evidence"]["anomaly_id"] == "a1"


def test_an_anomaly_after_the_moment_is_not_known_yet(tools):
    tools.events = [{"id": "later", "zone_id": "z-a", "anomaly_type": "HIGH_LOAD", "severity": "HIGH", "started_at": "2020-11-24T11:00:00Z"}]
    assert run(tools)["findings"]["anomalies"] == []


def test_an_anomaly_cycle_without_a_time_uses_the_time_of_the_anomaly(tools):
    s = run(tools, trigger={"type": "ANOMALY", "ref": "a-9"}, simulation_time=None)
    assert s["at"] == AT and s["recommendation"]["evidence"]["anomaly_id"] == "a-9"


def test_no_current_measurements_means_no_action(tools):
    s = run(tools, simulation_time=None)
    assert s["status"] == "NO_ACTION" and "newest measurements" in s["no_action_reason"]


def test_kill_switch_off_mode_and_off_zones(tools):
    assert "autonomy is off" in run(tools, autonomy_mode="OFF")["no_action_reason"]
    tools.agent_policy["zones"][0]["autonomy_mode"] = "OFF"
    s = run(tools, policy="OPTIMISATION")
    assert [a["zone_id"] for a in s["decision"]["actions"]] == ["z-b"]
    tools.agent_policy["kill_switch"] = True
    assert "kill switch" in run(tools)["no_action_reason"]


def test_candidates_that_break_comfort_are_dropped(tools):
    tools.uncomfortable = {"z-a"}
    for proposals in ([[("z-a", "HVAC_REDUCE", 0.6, 60)]], [[("z-a", "HVAC_REDUCE", 0.6, 60)], [("z-b", "HVAC_REDUCE", 0.6, 60)]]):
        s = run(tools, FakeLlm(*proposals))
        assert "plan-1" not in str(tools.last_optimise["seed_candidates"]) and [a["zone_id"] for a in s["decision"]["actions"]] == ["z-b"]
    tools.uncomfortable = {"z-a", "z-b"}
    assert run(tools)["status"] == "NO_ACTION"


def test_a_saving_below_the_threshold_is_not_worth_an_action(tools):
    tools.uncomfortable = {"z-a"}                                                    # leaves z-b
    s = run(tools, FakeLlm([("z-b", "HVAC_REDUCE", 0.9, 60)]), policy="AGENTIC")
    assert s["status"] == "COMPLETED"                                               # refined to 0.5: 2.5%
    tools.agent_policy["unnecessary_action_threshold_pct"] = 3.0
    s = run(tools, FakeLlm([("z-b", "HVAC_REDUCE", 0.9, 60)]))
    assert s["no_action_reason"] == "the expected saving of 2.5% is below 3%"


def test_the_rule_acts_where_nobody_is_and_asks_no_one(tools):
    s = run(tools, policy="RULE_BASED")
    assert nodes(s) == ["observe", "plan", "optimise", "decide", "explain", "guard", "act", "evaluate"]
    assert s["decision"]["actions"] == [{"zone_id": "z-a", "action_type": "HVAC_REDUCE", "value": 0.5, "duration_min": 60}]
    assert not {"forecast", "occupancy", "anomalies"} & set(tools.calls)
    tools.presence = {"z-a": True, "z-b": True}                                      # present, number unknown
    assert "does not fire" in run(tools, policy="RULE_BASED")["no_action_reason"]


def test_the_guard_stops_the_rule_at_the_hard_limits(tools):
    tools.uncomfortable = {"z-a"}
    s = run(tools, policy="RULE_BASED")
    assert s["status"] == "NO_ACTION" and s["no_action_reason"] == "stopped by the safety guard: could get too cold" and not tools.recommendations


def test_a_blocked_action_is_not_evaluated(tools):
    tools.blocked = ["RATE_LIMIT"]
    s = run(tools)
    assert s["status"] == "NO_ACTION" and "RATE_LIMIT" in s["no_action_reason"] and not tools.outcomes


def test_energy_made_up_later_lowers_the_realised_saving(tools):
    tools.rebound = 0.9
    s = run(tools)
    assert s["outcome"]["realised_saving_pct"] == 1.25 and s["outcome"]["unnecessary"]


def test_realised_falls_back_to_the_window_when_the_day_cannot_be_simulated(tools):
    simulate = tools.simulate

    def only_short(b, at, horizon, c, store=True):
        if horizon > 240:
            raise ApiError("OUT_OF_DISTRIBUTION", "no")
        return simulate(b, at, horizon, c, store)
    tools.simulate = only_short
    assert realised(tools, "b-x", AT, [{"zone_id": "z-a", "action_type": "HVAC_REDUCE", "value": 0.5, "duration_min": 60}]) == {
        "saving_pct": 10.0, "hours": 4, "added_violation_zone_h": 0.0}


def test_an_experiment_cycle_only_decides(tools):
    setup = {"reduce_step": 0.1, "durations": [60], "agent_policy": tools.agent_policy}
    s = run(tools, mode="EXPERIMENT", experiment=setup)
    assert s["status"] == "COMPLETED" and s["decision"]["actions"]
    assert not {"policy", "store_recommendation", "request_action", "store_outcome", "outcome_statistics"} & set(tools.calls) and s["llm_calls"] == 1


def test_catalogue_values_snap_to_the_step(tools):
    c = [{"zone_id": "z-a", "actions": {"HVAC_REDUCE": {"min": 0.5, "max": 1.0, "step": 0.5}}}]
    act = {"zone_id": "z-a", "action_type": "HVAC_REDUCE", "duration_min": 60}
    assert cat.check([{**act, "value": 0.6}], c, [60])[0][0]["value"] == 0.5
    assert cat.check([{**act, "value": 0.6}, {**act, "value": 0.7}], c, [60])[1] == "two actions for zone z-a"
    assert "duration" in cat.check([{**act, "value": 0.6, "duration_min": 90}], c, [60])[1]


@pytest.mark.parametrize("building, kw", [({"hvac_power_kw": -1.07}, 1.07), ({"hvac_power_kw": 2.9}, 2.9), ({"hvac_power_kw": 0.0}, 0.0), ({"hvac_power_kw": None}, None),
                                          ({"heating_power_kw": 0.0, "cooling_power_kw": 0.9, "hvac_power_kw": None}, 0.9)])
def test_cooling_on_a_signed_meter_is_not_taken_for_off(building, kw):
    o = specialists.summarise_state({"at": AT, "freshness_s": 0, "building": building, "zones": [
        {"zone_id": z, "valve_position": v} for z, v in (("z-a", 1.0), ("z-b", 0.0), ("z-c", None))]})
    assert o["hvac_kw"] == kw and specialists.running_zones(o) == (set() if kw == 0 else {"z-a", "z-c"})

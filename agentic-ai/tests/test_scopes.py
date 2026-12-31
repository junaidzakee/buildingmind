"""Operating schedules, lighting and cost (docs/research/S5_AGENTIC_AI.md section 3b)."""

from __future__ import annotations

import pytest

from agentic import requests
from agentic.evaluation import lighting
from agentic.settings import get_settings
from agentic.tools import cost
from agentic.workflows import scopes
from bm_common.problems import ApiError
from tests.conftest import AT, W, FakeLlm, FakeTools
from tests.test_cycle import nodes, run

PRICE = {"price_per_kwh": 0.2, "currency": "CHF", "category": "H4-standard", "source": "elcom", "year": 2020}


@pytest.fixture()
def lit(tools):
    tools.lights = {"z-a": 0.4, "z-b": 0.6}
    for z in tools.agent_policy["zones"]:
        z["allowed_actions"] = ["LIGHTING_OFF"]
    return tools


# ---------------------------------------------------------------- cost

def test_heat_is_divided_by_the_assumed_cop_and_lighting_is_not():
    heat, light = cost.savings(3.0, PRICE), cost.savings(3.0, PRICE, lighting=True)
    assert (heat["electricity_kwh"], heat["cost"], heat["currency"]) == (1.0, 0.2, "CHF") and "assumed" in heat["basis"]
    assert (light["electricity_kwh"], light["cost"]) == (3.0, 0.6) and "coefficient" not in light["basis"]


def test_without_a_price_there_is_no_cost():
    s = cost.savings(3.0, None)
    assert s["cost"] is None and s["currency"] is None and "no cost" in s["basis"]


def test_a_recommendation_carries_energy_and_cost(tools):
    s = run(tools, policy="OPTIMISATION")
    saved = tools.recommendations[0]["expected_savings"]
    assert saved["energy_kwh"] == 0.625 and saved["cost"] == round(0.625 / 3 * 0.2, 3)       # half of a quarter of 5 kWh
    assert "Money saved: about 0.04 CHF (assuming 3 units of heat per unit of electricity" in s["recommendation"]["rationale"]


def test_the_price_of_the_building_and_day_is_read(env, tools, monkeypatch):
    from agentic.tools.services import Tools
    monkeypatch.delenv("BM_TARIFF_CATEGORY", raising=False)
    get_settings.cache_clear()
    env.execute("INSERT INTO core.building (id, name, timezone) VALUES ('b-p', 'P', 'UTC') ON CONFLICT DO NOTHING")
    env.execute("DELETE FROM ctx.tariff WHERE building_id = 'b-p'")
    for year, category, price in ((2020, "H4-standard", 0.19), (2021, "H4-standard", 0.18), (2020, "C2-standard", 0.5)):
        env.execute("INSERT INTO ctx.tariff (building_id, valid_from, valid_to, category, price_per_kwh, currency, source) VALUES ('b-p', %s, %s, %s, %s, 'CHF', 'elcom')",
                    (f"{year}-01-01", f"{year}-12-31", category, price))
    t = Tools()
    assert t.price("b-p", "2020-12-31T23:00:00Z")["price_per_kwh"] == 0.19 and t.price("b-p", "2021-01-01T00:00:00Z")["year"] == 2021
    assert t.price("b-p", "2019-06-01T00:00:00Z") is None and t.price("b-other", AT) is None


# ---------------------------------------------------------------- schedule

@pytest.mark.parametrize("policy", ["OPTIMISATION", "AGENTIC"])
def test_a_schedule_covers_the_next_day_in_blocks(tools, policy):
    s = run(tools, policy=policy, scope="HVAC_SCHEDULE")
    asked = tools.last_optimise
    assert asked["constraints"] == {"assume_occupied": True} and asked["horizon_min"] == 1440 and asked["solver"] == "MILP" and len(asked["decision_variables"]) == 12
    assert s["status"] == "COMPLETED" and len(s["decision"]["actions"]) == 12 and "simulate" not in nodes(s)
    assert s["outcome"]["evaluated_with"] == "DATA_DRIVEN_TWIN" and not s.get("fallback_reason")
    if policy == "OPTIMISATION":
        assert "z-a: heating and cooling at 50% from 10:00 to 10:00 UTC" in s["recommendation"]["rationale"]


def test_the_language_model_does_not_write_about_money_or_hours(tools):
    llm = FakeLlm()
    text = run(tools, llm, scope="HVAC_SCHEDULE")["recommendation"]["rationale"]
    assert "Money saved: about" in text and "Schedule: z-a: heating and cooling at 50%" in text and "expected_savings" not in llm.seen[-1]


def test_a_schedule_is_planned_although_nothing_runs_now_but_hours_with_everything_off_do_not_count(tools):
    tools.hvac_kw = 0.0
    s = run(tools, scope="HVAC_SCHEDULE")
    assert s["status"] == "COMPLETED" and s["outcome"]["realised_saving_pct"] == 0 and s["outcome"]["unnecessary"]


def test_neighbouring_blocks_read_as_one():
    a = [{"zone_id": "z", "action_type": "HVAC_REDUCE", "value": v, "duration_min": 240, "start_offset_min": s} for s, v in ((0, 0.5), (240, 0.5), (720, 0.75))]
    assert scopes.describe_schedule(AT, a) == "z: heating and cooling at 50% from 10:00 to 18:00 UTC; z: heating and cooling at 75% from 22:00 to 02:00 UTC"


# ---------------------------------------------------------------- lighting

def test_lights_go_off_only_in_the_empty_room(lit):
    s = run(lit, policy="RULE_BASED", scope="LIGHTING")
    assert s["decision"]["actions"] == [{"zone_id": "z-a", "action_type": "LIGHTING_OFF", "duration_min": 60}]
    assert s["decision"]["expected_saving_pct"] == 40.0 and s["outcome"]["realised_saving_pct"] == 40.0 and s["outcome"]["evaluated_with"] == "MEASURED"
    assert s["recommendation"]["expected_savings"]["electricity_kwh"] == 0.4 and "simulate" not in lit.calls and "optimise" not in lit.calls


def test_the_decision_uses_the_last_complete_step(lit):
    lit.enters = {"z-a": AT}                        # somebody enters in the step that starts at the decision
    s = run(lit, policy="RULE_BASED", scope="LIGHTING", simulation_time=AT)
    assert s["at"] == AT and s["outcome"]["realised_saving_pct"] == 0 and s["outcome"]["comfort_violation_zone_h"] == 0.25


def test_the_saving_ends_when_somebody_enters(lit):
    lit.enters = {"z-a": "2020-11-24T10:30:00Z"}
    o = run(lit, policy="RULE_BASED", scope="LIGHTING", simulation_time=AT)["outcome"]
    assert o["realised_saving_pct"] == 20.0 and o["comfort_violation_zone_h"] == 0.25


def test_the_agent_leaves_the_lights_on_where_somebody_is_expected(lit, monkeypatch):
    assert run(lit, scope="LIGHTING")["status"] == "COMPLETED"
    monkeypatch.setattr(FakeTools, "occupancy", lambda self, b, zones, t, h: {"predictions": [
        {"zone_id": z, "current": {}, "forecast": [{"horizon_min": x, "presence_prob": 0.8} for x in h]} for z in zones]})
    assert run(lit, scope="LIGHTING")["no_action_reason"].startswith("no empty room")
    assert run(lit, scope="LIGHTING", policy="RULE_BASED")["status"] == "COMPLETED"
    lit.down = {}
    monkeypatch.setattr(FakeTools, "occupancy", lambda *a: (_ for _ in ()).throw(ApiError("DEPENDENCY_UNAVAILABLE", "down")))
    assert "not known" in run(lit, scope="LIGHTING")["no_action_reason"]


def test_no_lighting_decision_without_measured_lighting_or_permission(tools, lit):
    lit.lights = {}
    assert "measured lighting" in run(lit, policy="RULE_BASED", scope="LIGHTING")["no_action_reason"]
    lit.lights = {"z-a": 0.4}
    lit.agent_policy["zones"][0]["allowed_actions"] = ["HVAC_REDUCE"]
    assert run(lit, policy="RULE_BASED", scope="LIGHTING")["status"] == "NO_ACTION"


def test_the_lighting_evaluation_adds_up(lit):
    r = lighting.evaluate("b-x", [("2020-11-24T10:00:00Z", "2020-11-24T12:00:00Z")], lit)
    assert r["hours"] == 2 and r["lighting_kwh"] == 2.0 and r["policies"]["RULE_BASED"]["saved_kwh"] == 0.8 == r["policies"]["AGENTIC"]["saved_kwh"]


# ---------------------------------------------------------------- requests

@pytest.mark.parametrize("scope, policy, ok", [("HVAC", "RULE_BASED", True), ("HVAC_SCHEDULE", "RULE_BASED", False), ("LIGHTING", "OPTIMISATION", False),
                                               ("LIGHTING", "AGENTIC", True), ("WINDOWS", "AGENTIC", False), (3, "AGENTIC", False)])
def test_scope_and_policy_must_fit(scope, policy, ok):
    body = {"building_id": "b-x", "trigger": {"type": "OPERATOR"}, "policy": policy, "autonomy_mode": "RECOMMEND", "weights": W, "scope": scope}
    if ok:
        assert requests.cycle(body)["scope"] == scope
    else:
        with pytest.raises(ApiError):
            requests.cycle(body)

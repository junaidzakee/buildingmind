"""API, pausing and resuming with PostgreSQL, the calls to other modules, and the experiment."""

from __future__ import annotations

import json
import time

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from agentic import main, worker
from agentic.evaluation.experiment import Experiment, reduce_step
from agentic.tools.services import Tools
from agentic.workflows.runner import Runner
from bm_common import jobs
from bm_common.problems import ApiError
from tests.conftest import AT, REPO, W, FakeLlm, FakeTools, request

OPENAPI = REPO / "contracts" / "openapi"


def assert_contract(body, ref: str):
    docs = {p.resolve().as_uri(): yaml.safe_load(p.read_text()) for p in OPENAPI.glob("*.v1.yaml")}
    reg = Registry().with_resources([(u, Resource.from_contents(d, default_specification=DRAFT202012)) for u, d in docs.items()])
    file, _, frag = ref.partition("#")
    errors = list(Draft202012Validator({"$ref": f"{(OPENAPI / file).resolve().as_uri()}#{frag}"}, registry=reg).iter_errors(body))
    assert not errors, [(list(e.absolute_path), e.message) for e in errors[:5]]


@pytest.fixture()
def http(env, tools, monkeypatch):
    monkeypatch.setattr(main, "Runner", lambda llm: Runner(tools, llm))
    monkeypatch.setattr(main, "LLM", FakeLlm())
    with TestClient(main.app) as c:
        yield c


def wait(http, cycle_id, *statuses):
    for _ in range(200):
        c = http.get(f"/v1/cycles/{cycle_id}").json()
        if c["status"] in statuses:
            return c
        time.sleep(0.05)
    raise AssertionError(c)


def start(http, **changes):
    r = http.post("/v1/cycles", json=request(**changes))
    assert r.status_code == 202, r.text
    return r.json()["cycle_id"]


def decide(http, c, decision="APPROVED", **changes):
    return http.post(f"/v1/cycles/{c['cycle_id']}/resume", json={"recommendation_id": c["recommendation"]["id"], "decision": decision, "operator": "u-1", **changes})


def test_a_cycle_waits_for_the_operator_and_then_acts(http, tools):
    c = wait(http, start(http), "AWAITING_APPROVAL")
    assert_contract(c, "agentic-ai.v1.yaml#/components/schemas/Cycle")
    assert c["recommendation"]["status"] == "PENDING" and c["response_time_ms"] >= 0 and c["finished_at"] is None and "request_action" not in tools.calls
    assert decide(http, c, recommendation_id="other").status_code == 409
    assert decide(http, c).status_code == 202
    assert decide(http, c).status_code == 409
    done = wait(http, c["cycle_id"], "COMPLETED")
    assert_contract(done, "agentic-ai.v1.yaml#/components/schemas/Cycle")
    assert done["outcome"]["realised_saving_pct"] == 12.5 and done["response_time_ms"] == c["response_time_ms"] and done["finished_at"]
    assert tools.calls.count("request_action") == 1
    for x in tools.stored_cycles:
        assert_contract(x, "backend-internal.v1.yaml#/components/schemas/CycleRecord")
    assert [x["status"] for x in tools.stored_cycles] == ["RUNNING", "AWAITING_APPROVAL", "COMPLETED"]
    assert_contract(tools.recommendations[0], "agentic-ai.v1.yaml#/components/schemas/Recommendation")
    assert_contract(tools.outcomes[0], "backend-internal.v1.yaml#/components/schemas/ActionOutcome")


@pytest.mark.parametrize("decision, reason", [("REJECTED", "rejected"), ("EXPIRED", "expired")])
def test_without_approval_nothing_is_done(http, tools, decision, reason):
    c = wait(http, start(http), "AWAITING_APPROVAL")
    assert decide(http, c, decision).status_code == 202
    done = wait(http, c["cycle_id"], "NO_ACTION")
    assert reason in done["no_action_reason"] and done["recommendation"]["status"] == decision and "request_action" not in tools.calls


def test_a_waiting_cycle_survives_a_restart(env, tools):
    a = Runner(tools, FakeLlm())
    cycle_id = a.start(request())["cycle_id"]
    a.close()
    b = Runner(tools, FakeLlm())
    c = b.get(cycle_id)
    assert c["status"] == "AWAITING_APPROVAL"
    b.resume(cycle_id, {"recommendation_id": c["recommendation"]["id"], "decision": "APPROVED", "operator": "u"})
    b.close()
    d = Runner(tools, FakeLlm())
    assert d.get(cycle_id)["status"] == "COMPLETED"
    d.close()


def test_a_cycle_whose_process_died_after_approval_is_finished_by_the_poller(env, tools):
    a = Runner(tools, FakeLlm())
    cycle_id = a.start(request())["cycle_id"]
    a.close()
    rec = a.get(cycle_id)["recommendation"]["id"]
    env.execute("UPDATE agent_graph.cycle SET status = 'ACTING', answer = %s, updated_at = now() - interval '1 hour'",
                (json.dumps({"recommendation_id": rec, "decision": "APPROVED", "operator": "u"}),))
    b = Runner(tools, FakeLlm())
    assert b.poll() == 1 and b.poll() == 0
    b.close()
    assert b.get(cycle_id)["status"] == "COMPLETED" and tools.calls.count("request_action") == 1


def test_a_live_action_is_evaluated_after_its_window(env, tools, monkeypatch):
    import pandas as pd
    now = pd.Timestamp.now("UTC").floor("15min").strftime("%Y-%m-%dT%H:%M:%SZ")
    for z in tools.agent_policy["zones"]:
        z["autonomy_mode"] = "AUTO_WITHIN_LIMITS"
    a = Runner(tools, FakeLlm())
    cycle_id = a.start(request(simulation_time=now, autonomy_mode="AUTO_WITHIN_LIMITS"))["cycle_id"]
    a.close()
    assert a.get(cycle_id)["status"] == "EVALUATING" and not tools.outcomes
    b = Runner(tools, FakeLlm())
    assert b.poll() == 0
    env.execute("UPDATE agent_graph.cycle SET resume_after = now()")
    assert b.poll() == 1
    b.close()
    assert b.get(cycle_id)["status"] == "COMPLETED" and len(tools.outcomes) == 1 and tools.calls.count("request_action") == 1


def test_a_fallback_is_visible_in_the_status(env, tools):
    for z in tools.agent_policy["zones"]:
        z["autonomy_mode"] = "AUTO_WITHIN_LIMITS"
    a = Runner(tools, FakeLlm(fail="no Gemini API key is configured"))
    cycle_id = a.start(request(autonomy_mode="AUTO_WITHIN_LIMITS"))["cycle_id"]
    a.close()
    c = a.get(cycle_id)
    assert c["status"] == "FELL_BACK" and "API key" in c["fallback_reason"] and c["outcome"]
    assert_contract(c, "agentic-ai.v1.yaml#/components/schemas/Cycle")


def test_same_key_same_cycle_and_one_running_cycle_per_building(http, env):
    a, b = (http.post("/v1/cycles", json=request(), headers={"Idempotency-Key": "k1"}).json() for _ in range(2))
    assert a["cycle_id"] == b["cycle_id"]
    wait(http, a["cycle_id"], "AWAITING_APPROVAL")
    env.execute("UPDATE agent_graph.cycle SET status = 'RUNNING'")
    assert http.post("/v1/cycles", json=request()).status_code == 409


@pytest.mark.parametrize("change, field", [({"policy": "MAGIC"}, "policy"), ({"weights": {"alpha": 1}}, "weights"), ({"trigger": {"type": "X"}}, "trigger.type"),
                                           ({"simulation_time": "2020-01-01"}, "simulation_time"), ({"extra": 1}, "extra"), ({"autonomy_mode": None}, "autonomy_mode")])
def test_bad_cycle_requests(http, change, field):
    r = http.post("/v1/cycles", json=request(**change))
    assert r.status_code == 400 and field in [e["field"] for e in r.json()["errors"]]


def test_unknown_cycle_and_service_endpoints(http):
    assert http.get("/v1/cycles/nope").status_code == 404 == decide(http, {"cycle_id": "c-1", "recommendation": {"id": "x"}}).status_code
    assert http.get("/ready").status_code == 200 and http.get("/v1/info").json()["contract_version"] == "1.4.0"


# ---------------------------------------------------------------- calls to other modules

@pytest.mark.parametrize("status, body, code", [(404, {"code": "NOT_FOUND", "detail": "x"}, "NOT_FOUND"), (403, {"code": "FORBIDDEN"}, "DEPENDENCY_UNAVAILABLE"),
                                                (500, None, "DEPENDENCY_UNAVAILABLE"), (409, {"code": "CONFLICT", "detail": "x"}, "CONFLICT")])
def test_errors_of_other_modules(status, body, code, monkeypatch):
    for k in ("BM_CLIENT_ID", "BM_CLIENT_SECRET"):
        monkeypatch.delenv(k, raising=False)
    t = Tools(httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body))))
    with pytest.raises(ApiError) as e:
        t.policy("b-x")
    assert e.value.code == code


def test_ids_from_outside_cannot_change_the_path():
    seen = []
    t = Tools(httpx.Client(transport=httpx.MockTransport(lambda r: (seen.append(r.url.raw_path), httpx.Response(200, json={}))[1])))
    t.anomaly("../cycles/1?x=2")
    assert seen == [b"/v1/anomalies/..%2Fcycles%2F1%3Fx%3D2"]


# ---------------------------------------------------------------- experiment

def experiment(**changes):
    return {"experiment_id": "e-1", "building_id": "b-x", "period": {"start": "2020-11-23T00:00:00Z", "end": "2020-11-25T00:00:00Z"}, "environment": "DATA_DRIVEN_TWIN",
            "policies": ["RULE_BASED", "OPTIMISATION", "AGENTIC"], "weight_sets": [W], "cycle_interval_min": 240, **changes}


def test_the_experiment_measures_every_policy(tools):
    result = Experiment(experiment(), tools, FakeLlm([("z-b", "HVAC_REDUCE", 0.6, 60)])).run()
    assert_contract(result, "agentic-ai.v1.yaml#/components/schemas/ExperimentResult")
    by = {m["policy"]: m for m in result["metrics"]}
    # 6 decisions a day, 2 days, 30 kWh a day. All zones at 0.5: 0.625 kWh a decision; z-a alone 0.5.
    # The planner names only z-b, the smaller zone; the optimiser adds z-a.
    assert result["baseline"]["energy_kwh"] == 60 and result["days_used"] == 2
    assert [by[p]["energy_kwh"] for p in ("OPTIMISATION", "RULE_BASED", "AGENTIC")] == [52.5, 54.0, 52.5]
    assert by["OPTIMISATION"]["energy_savings_pct"] == 12.5 and by["OPTIMISATION"]["actions"] == by["OPTIMISATION"]["cycles"] == 12
    # within 0.6 x 2% of the best J (12.5% saved): 10% is not
    assert [by[p]["decision_accuracy_pct"] for p in ("OPTIMISATION", "RULE_BASED", "AGENTIC")] == [100, 0, 100]
    assert by["AGENTIC"]["unnecessary_actions"] == 0 and by["AGENTIC"]["mean_prediction_error_pct"] == 0 and by["AGENTIC"]["llm_input_tokens"] == 1200
    assert [by[p]["llm_model"] for p in ("RULE_BASED", "OPTIMISATION", "AGENTIC")] == [None, None, "stand-in"]
    assert "store_recommendation" not in tools.calls


def test_an_action_counts_only_where_heating_was_measured_as_running(tools):
    tools.valves = {"z-b": 0.0}
    m = Experiment(experiment(policies=["OPTIMISATION"]), tools).run()["metrics"][0]
    assert m["energy_kwh"] == 54.0 and m["actions"] == 12 and m["actions_while_off"] == 0           # as if only z-a had acted
    tools.hvac_kw = 0.0
    result = Experiment(experiment(policies=["RULE_BASED", "OPTIMISATION"]), tools).run()
    assert_contract(result, "agentic-ai.v1.yaml#/components/schemas/ExperimentResult")
    assert result["scoring"] == 2 and result["baseline"]["energy_kwh"] == 60
    for m in result["metrics"]:
        assert m["energy_savings_pct"] == 0 and m["actions"] == m["actions_while_off"] == m["unnecessary_actions"] == 12


def test_heating_that_starts_during_the_action_counts(tools):
    state = tools.building_state

    def later(building_id, at):
        tools.hvac_kw = 1.4 if at[14:16] == "45" else 0.0
        return state(building_id, at)
    tools.building_state = later
    m = Experiment(experiment(policies=["OPTIMISATION"]), tools).run()["metrics"][0]
    assert m["energy_kwh"] == 52.5 and m["actions_while_off"] == 0


def test_actions_whose_saving_is_made_up_later_are_unnecessary(tools):
    tools.rebound = 0.9
    m = Experiment(experiment(policies=["RULE_BASED"]), tools).run()["metrics"][0]
    assert m["unnecessary_actions"] == m["actions"] == 12 and m["mean_prediction_error_pct"] == 9.0


@pytest.mark.parametrize("gap", ["2020-11-23", "2020-11-23T08"])      # the whole day, or only one of its decision times
def test_incomplete_days_are_left_out_and_named(tools, gap):
    tools.incomplete_days = {gap}
    result = Experiment(experiment(policies=["OPTIMISATION"]), tools).run()
    assert result["days_skipped"] == ["2020-11-23"] and result["metrics"][0]["cycles"] == 6


def test_a_module_that_is_down_or_a_missing_language_model_never_becomes_a_result(tools):
    with pytest.raises(ApiError, match="12 of 12 decisions; that is not an agentic result. 12 x gone"):
        Experiment(experiment(), tools, FakeLlm(fail="gone")).run()
    tools.down["optimise"] = ApiError("DEPENDENCY_UNAVAILABLE", "gone")
    with pytest.raises(ApiError, match="gone"):
        Experiment(experiment(policies=["OPTIMISATION"]), tools).run()


def test_the_reference_stays_searchable():
    assert (reduce_step(2), reduce_step(7)) == (0.1, 0.5)
    with pytest.raises(ApiError):
        reduce_step(8)


def test_the_experiment_runs_as_a_job(http, tools, monkeypatch):
    monkeypatch.setattr(main, "LLM", FakeLlm(fail="no API key is configured (GEMINI_API_KEY or ANTHROPIC_API_KEY)"))
    refused = http.post("/v1/experiments/run", json=experiment())
    assert refused.status_code == 409 and "ANTHROPIC_API_KEY" in refused.json()["detail"]
    assert http.post("/v1/experiments/run", json=experiment(environment="BOPTEST")).status_code == 400
    r = http.post("/v1/experiments/run", json=experiment(policies=["RULE_BASED", "OPTIMISATION"]))
    assert r.status_code == 202
    monkeypatch.setattr(worker, "Experiment", lambda payload: Experiment(payload, FakeTools()))
    assert jobs.run_worker(worker.HANDLERS, once=True) == 1
    job = http.get(r.headers["Location"]).json()
    assert job["status"] == "SUCCEEDED", job["error"]
    assert [m["policy"] for m in job["result"]["metrics"]] == ["RULE_BASED", "OPTIMISATION"]

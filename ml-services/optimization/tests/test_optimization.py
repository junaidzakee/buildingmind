from __future__ import annotations

import copy
import json

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from bm_common.problems import ApiError
from optimization import clients, service, worker
from optimization.main import app
from optimization.objective import SAFETY_FACTOR, evaluate
from optimization.problem import SOLVERS, Weights, parse
from tests.conftest import REPO

OPENAPI = REPO / "contracts" / "openapi"
http = TestClient(app)


def assert_contract(body, ref: str):
    docs = {p.resolve().as_uri(): yaml.safe_load(p.read_text()) for p in OPENAPI.glob("*.v1.yaml")}
    reg = Registry().with_resources([(u, Resource.from_contents(d, default_specification=DRAFT202012)) for u, d in docs.items()])
    file, _, frag = ref.partition("#")
    errors = list(Draft202012Validator({"$ref": f"{(OPENAPI / file).resolve().as_uri()}#{frag}"}, registry=reg).iter_errors(body))
    assert not errors, [e.message for e in errors[:5]]


def request(**changes) -> dict:
    var = {"action_type": "HVAC_REDUCE", "min": 0.5, "max": 1.0, "step": 0.1, "duration_min": 60}
    body = {"building_id": "b-x", "start": "2020-07-15T08:00:00Z", "horizon_min": 240,
            "decision_variables": [{"zone_id": "z-a", **var}, {"zone_id": "z-b", **var}],
            "weights": {"alpha": 0.6, "beta": 0.3, "gamma": 0.1}, "random_seed": 1}
    return {**copy.deepcopy(body), **changes}


# ---------------------------------------------------------------- solvers

@pytest.mark.parametrize("solver", SOLVERS)
def test_every_solver_finds_the_known_best_and_answers_per_contract(twin, solver):
    r = http.post("/v1/optimize", json=request(solver=solver))
    assert r.status_code == 200, r.text
    body = r.json()
    assert_contract(body, "optimization.v1.yaml#/components/schemas/OptimizeResult")
    assert {a["zone_id"]: a["value"] for a in body["best"]["actions"]} == {"z-a": 0.5, "z-b": 0.5}
    assert body["best"]["expected_saving_pct"] == 12.5 and body["best"]["scenario_id"]
    assert body["solver"] == solver and body["evaluations"] <= 201
    assert body["best"]["objective"] < body["no_action_objective"]
    assert [x["objective"] for x in body["ranked"] if x["feasible"]] == sorted(x["objective"] for x in body["ranked"] if x["feasible"])


@pytest.mark.parametrize("solver", SOLVERS)
def test_every_solver_leaves_a_zone_alone_when_acting_there_would_break_comfort(twin, solver):
    twin.added = {"z-a": 0.25}
    body = http.post("/v1/optimize", json=request(solver=solver)).json()
    assert [a["zone_id"] for a in body["best"]["actions"]] == ["z-b"]
    bad = next(x for x in body["ranked"] if not x["feasible"])
    assert "outside the PMV limits" in bad["reasons"][0]


def test_the_result_is_reproducible_and_stored(twin, env):
    a, b = (http.post("/v1/optimize", json=request(solver="PSO")).json() for _ in range(2))
    assert a["best"]["actions"] == b["best"]["actions"] and a["evaluations"] == b["evaluations"]
    row = env.execute("SELECT solver, best, evaluations, request FROM opt.run WHERE id = %s", (a["run_id"],)).fetchone()
    assert row[0] == "PSO" and row[1] == a["best"] and row[2] == a["evaluations"] and row[3]["solver"] == "PSO"


@pytest.mark.parametrize("solver", ["DIFFERENTIAL_EVOLUTION", "PSO", "MILP", "GRID"])
def test_the_budget_is_never_exceeded(twin, solver):
    many = [{"zone_id": z, "action_type": "HVAC_REDUCE", "min": 0.0, "max": 1.0, "step": None, "duration_min": 60} for z in ("z-a", "z-b")]
    body = http.post("/v1/optimize", json=request(solver=solver, decision_variables=many, budget={"max_evaluations": 15})).json()
    assert body["evaluations"] <= 16                 # and doing nothing, which is always simulated


def test_exhaustive_refuses_what_it_cannot_finish(twin):
    r = http.post("/v1/optimize", json=request(solver="EXHAUSTIVE", budget={"max_evaluations": 10}))
    assert r.status_code == 400 and "36 evaluations" in r.json()["errors"][0]["message"]
    free = request(solver="EXHAUSTIVE")
    free["decision_variables"][0]["step"] = None
    assert "needs a step" in http.post("/v1/optimize", json=free).json()["errors"][0]["message"]


def test_seeds_are_evaluated_and_a_bad_seed_does_not_stop_the_others(twin):
    act = {"action_type": "HVAC_REDUCE", "value": 0.2, "duration_min": 60}
    seeds = [{"candidate_id": "llm-1", "actions": [{"zone_id": "z-a", **act}]},
             {"candidate_id": "llm-2", "actions": [{"zone_id": "z-ghost", **act}]}]
    body = http.post("/v1/optimize", json=request(seed_candidates=seeds, solver="EXHAUSTIVE")).json()
    ranked = {x["candidate_id"]: x for x in body["ranked"]}
    assert body["best"]["candidate_id"] == "llm-1" and body["best"]["expected_saving_pct"] == 16.0
    assert not ranked["llm-2"]["feasible"] and "refused by the digital twin" in ranked["llm-2"]["reasons"][0]


def test_doing_nothing_is_the_answer_when_no_action_is_feasible(twin):
    twin.in_distribution = False
    body = http.post("/v1/optimize", json=request()).json()
    assert body["best"]["candidate_id"] == "none" and body["best"]["actions"] == []
    assert body["best"]["expected_saving_pct"] == 0


# ---------------------------------------------------------------- objective

def scenario(**zone) -> dict:
    z = {"zone_id": "z-a", "max_abs_pmv": 0.4, "min_temp_degc": 22.0, "max_temp_degc": 24.0, "baseline_min_temp_degc": 22.0,
         "baseline_max_temp_degc": 24.0, "final_temp_delta_degc": 0.0, "comfort_violation_h": 1.0, **zone}
    return {"candidate_id": "c", "scenario_id": "s", "zones": [z], "in_distribution": True,
            "actions": [{"zone_id": "z-a", "action_type": "HVAC_OFF", "duration_min": 60}],
            "baseline": {"energy_kwh": 4.0}, "result": {"energy_kwh": 3.0, "comfort_violation_zone_h": 1.0},
            "delta": {"energy_pct": -25.0}, "comfort": {"added_violation_zone_h": 0.0}}


LIMIT = {"z-a": {"t_min_degc": 20.0, "t_max_degc": 26.0, "hard_t_min_degc": 18.0, "hard_t_max_degc": 28.0}}


def test_objective_parts_by_hand():
    o = evaluate(scenario(max_temp_degc=24.2), 240, LIMIT)
    assert (o.E, o.C, o.D) == (0.75, 0.25, pytest.approx(0.2 * SAFETY_FACTOR / 2))
    assert o.objective(Weights(0.6, 0.3, 0.1)) == pytest.approx(0.6 * 0.75 + 0.3 * 0.25 + 0.1 * 0.5)
    assert o.feasible and o.saving_pct == 25.0


def test_temperature_changes_are_judged_with_the_safety_factor():
    assert evaluate(scenario(max_temp_degc=24.3), 240, LIMIT).feasible                  # 25.5
    hot = evaluate(scenario(max_temp_degc=24.5), 240, LIMIT)                            # 26.5
    assert not hot.feasible and "26.5 degC, above the comfort band of 26" in hot.reasons[0]
    assert evaluate(scenario(max_temp_degc=24.5), 240, LIMIT, use_comfort=False).feasible
    assert not evaluate(scenario(min_temp_degc=21.0), 240, LIMIT, use_comfort=False).feasible     # 17 < 18
    assert not evaluate(scenario(final_temp_delta_degc=-0.5), 240, LIMIT).feasible       # 22 - 2.5


def test_a_zone_already_too_warm_may_not_get_noticeably_warmer():
    warm = {"baseline_max_temp_degc": 27.0}
    assert evaluate(scenario(**warm, max_temp_degc=27.01), 240, LIMIT).feasible
    assert not evaluate(scenario(**warm, max_temp_degc=27.05), 240, LIMIT).feasible


def test_a_building_without_an_energy_model_cannot_be_optimised(twin):
    twin.energy = False
    r = http.post("/v1/optimize", json=request())
    assert r.status_code == 422 and r.json()["code"] == "CAPABILITY_MISSING" and r.json()["missing"] == ["hvac_power"]


# ---------------------------------------------------------------- requests and calls

@pytest.mark.parametrize("change, field", [
    ({"start": "2020-07-15T08:00:00"}, "start"), ({"horizon_min": 50}, "horizon_min"), ({"decision_variables": []}, "decision_variables"),
    ({"weights": {"alpha": 0, "beta": 0, "gamma": 0}}, "weights"), ({"weights": {"alpha": 1}}, "weights"), ({"solver": "MAGIC"}, "solver"),
    ({"budget": {"max_evaluations": 0}}, "budget.max_evaluations"), ({"extra": 1}, "extra"), ({"seed_candidates": [{}]}, "seed_candidates"),
    ({"constraints": {"hard_temperature_limits": "no"}}, "constraints.hard_temperature_limits")])
def test_bad_requests_name_the_field(change, field):
    with pytest.raises(ApiError) as e:
        parse(request(**change))
    assert field in [x["field"] for x in e.value.errors]


@pytest.mark.parametrize("change", [{"min": 0.9, "max": 0.5}, {"min": -1}, {"zone_id": "z-b"}, {"duration_min": 300},
                                    {"action_type": "SCHEDULE_SHIFT"}, {"step": 0}])
def test_bad_variables_are_refused(change):
    body = request()
    body["decision_variables"][0].update(change)
    with pytest.raises(ApiError):
        parse(body)


def test_without_the_twin_there_is_no_answer(env):
    r = http.post("/v1/optimize", json=request(constraints={"use_comfort_constraints": False, "hard_temperature_limits": False}))
    assert r.status_code == 503 and r.json()["code"] == "DEPENDENCY_UNAVAILABLE"


@pytest.mark.parametrize("status, code", [(422, "OUT_OF_DISTRIBUTION"), (500, "DEPENDENCY_UNAVAILABLE"), (403, "DEPENDENCY_UNAVAILABLE")])
def test_errors_of_the_twin(env, monkeypatch, status, code):
    seen = []

    def answer(req: httpx.Request) -> httpx.Response:
        seen.append((req.url.path, json.loads(req.content)))
        return httpx.Response(status, json={"code": "OUT_OF_DISTRIBUTION", "detail": "no"})

    monkeypatch.setenv("BM_TWIN_URL", "http://twin")
    monkeypatch.setattr(clients, "_http", httpx.Client(transport=httpx.MockTransport(answer)))
    with pytest.raises(ApiError) as e:
        clients.simulate("b-x", "2020-07-15T08:00:00Z", 240, [])
    assert e.value.code == code
    assert seen[0][0] == "/v1/twin/scenarios:batch" and set(seen[0][1]) == {"building_id", "start", "horizon_min", "candidates", "store"}


def test_sweep_runs_as_a_job_and_gives_one_result_per_weight_set(twin, env):
    sets = [{"alpha": 1, "beta": 0, "gamma": 0}, {"alpha": 0, "beta": 0, "gamma": 1}]
    r = http.post("/v1/optimize/sweep", json=request(weight_sets=sets, solver="EXHAUSTIVE"))
    assert r.status_code == 202
    from bm_common import jobs
    assert jobs.run_worker(worker.HANDLERS, once=True) == 1
    job = http.get(f"/v1/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "SUCCEEDED", job["error"]
    first, second = job["result"]["results"]
    assert first["best"]["expected_saving_pct"] == 12.5 and second["best"]["actions"] == []
    assert http.post("/v1/optimize/sweep", json=request()).status_code == 400


def test_service_endpoints(env):
    assert http.get("/health").json() == {"status": "UP"}
    assert http.get("/ready").status_code == 200
    assert http.get("/v1/info").json()["contract_version"] == service.CONTRACT_VERSION


# ---------------------------------------------------------------- operating schedules: several windows per zone

def schedule(**changes) -> dict:
    var = {"action_type": "HVAC_REDUCE", "min": 0.5, "max": 1.0, "step": 0.25, "duration_min": 60}
    return request(solver="MILP", decision_variables=[{"zone_id": z, **var, "start_offset_min": s} for z in ("z-a", "z-b") for s in (0, 60, 120)], **changes)


def test_a_zone_may_have_one_variable_per_window(twin):
    body = http.post("/v1/optimize", json=schedule()).json()
    assert_contract(body, "optimization.v1.yaml#/components/schemas/OptimizeResult")
    got = {(a["zone_id"], a.get("start_offset_min", 0)): a["value"] for a in body["best"]["actions"]}
    assert got == {(z, s): 0.5 for z in ("z-a", "z-b") for s in (0, 60, 120)}


@pytest.mark.parametrize("offset", [30, 7, -15, 235])
def test_windows_that_overlap_or_leave_the_horizon_are_refused(twin, offset):
    body = request()
    body["decision_variables"] = [body["decision_variables"][0], {**body["decision_variables"][0], "start_offset_min": offset}]
    assert http.post("/v1/optimize", json=body).status_code == 400


def test_a_plan_can_be_judged_as_if_every_room_were_full(twin):
    http.post("/v1/optimize", json=schedule())
    assert twin.people is None
    assert http.post("/v1/optimize", json=schedule(constraints={"assume_occupied": True})).status_code == 200 and twin.people == service.FULL_ROOM


def test_milp_builds_a_plan_step_by_step_when_everything_together_is_too_much(twin):
    twin.warm = {"z-a": 1.1, "z-b": 1.1}        # each hour at half warms by 0.55 K, x5: one fits below 26 degC, two do not
    twin.accumulate = True
    acts = http.post("/v1/optimize", json=schedule(weights={"alpha": 1, "beta": 0, "gamma": 0})).json()["best"]["actions"]
    kept = {z: sum(1 - a["value"] for a in acts if a["zone_id"] == z) for z in ("z-a", "z-b")}
    assert kept == {"z-a": 0.5, "z-b": 0.5}

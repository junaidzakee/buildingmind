"""Runs an optimisation and stores it in opt.run."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import Any

from psycopg.types.json import Jsonb

from bm_common import db, validation
from bm_common.problems import ApiError
from optimization import CONTRACT_VERSION, SERVICE, VERSION, clients
from optimization.objective import SAFETY_FACTOR, Outcome
from optimization.problem import Problem, Weights, parse, weights
from optimization.solvers import Evaluator, solve

MAX_RANKED = 50
NOTES = ["energy, comfort and savings are simulated by the digital twin, not measured",
         f"temperature changes are multiplied by {SAFETY_FACTOR:g} before limits are checked: the twin understates how fast "
         "a room reacts"]


def optimise(body: Any) -> dict[str, Any]:
    return run(parse(body))


def run(problem: Problem, evaluator: Evaluator | None = None, w: Weights | None = None) -> dict[str, Any]:
    started = time.monotonic()
    w = w or problem.weights
    ev = evaluator or Evaluator(problem, limits(problem))
    ev.deadline = time.monotonic() + problem.max_seconds
    before = ev.evaluations
    solve(ev, w)
    result = _result(problem, ev, w, ev.evaluations - before, time.monotonic() - started)
    _store(problem, w, result)
    return result


FULL_ROOM = 20                  # people; from this count on the comfort service applies its strictest limits


def limits(problem: Problem) -> dict[str, dict]:
    if not (problem.use_comfort or problem.hard_limits):
        return {}
    zones = {v.zone_id for v in problem.variables} | {a["zone_id"] for s in problem.seeds for a in s["actions"]}
    out: dict[str, dict] = {}
    for z in sorted(zones):
        try:
            out[z] = clients.comfort_limits(z, problem.start, FULL_ROOM if problem.assume_occupied else None)
        except ApiError as exc:
            if exc.code != "NOT_FOUND" or any(v.zone_id == z for v in problem.variables):
                raise               # an unknown zone in a seed is that seed's fault and is reported with it
    return out


def _result(problem: Problem, ev: Evaluator, w: Weights, evaluations: int, seconds: float) -> dict[str, Any]:
    nothing = ev.seen[(0,) * len(problem.variables)]
    ranked = sorted([*ev.seeds, *ev.seen.values()], key=lambda o: o.rank(w))
    seeds = {o.candidate_id for o in ev.seeds}
    best = ranked[0] if ranked[0].feasible else None
    listed = [o for i, o in enumerate(ranked) if i < MAX_RANKED or o.candidate_id in seeds]
    return {
        "run_id": str(uuid.uuid4()),
        "best": None if best is None else {
            "candidate_id": best.candidate_id, "actions": list(best.actions), "objective": round(best.objective(w), 6),
            "components": {"E": round(best.E, 4), "C": round(best.C, 4), "D": round(best.D, 4)},
            "scenario_id": ev.stored(best) if best.actions else None, "expected_saving_pct": best.saving_pct, "feasible": True,
            "expected_comfort": {"max_abs_pmv": best.max_abs_pmv, "violation_zone_h": best.violation_zone_h}},
        "ranked": [_ranked(o, w) for o in listed],
        "evaluations": evaluations, "solver_seconds": round(seconds, 3), "solver": problem.solver,
        "no_action_objective": round(nothing.objective(w), 6), "notes": NOTES,
        "provenance": {"module": SERVICE, "model_version": VERSION, "contract_version": CONTRACT_VERSION,
                       "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z")}}


def _ranked(o: Outcome, w: Weights) -> dict[str, Any]:
    out = {"candidate_id": o.candidate_id, "objective": round(o.objective(w), 6), "feasible": o.feasible,
           "expected_saving_pct": o.saving_pct}
    return out if o.feasible else {**out, "reasons": list(o.reasons)}


def _store(problem: Problem, w: Weights, result: dict[str, Any]) -> None:
    with db.connect() as conn:
        conn.execute("""INSERT INTO opt.run (id, building_id, solver, weights, request, best, ranked, evaluations, solver_seconds)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                     (result["run_id"], problem.building_id, problem.solver, Jsonb(vars(w)), Jsonb(problem.raw),
                      None if result["best"] is None else Jsonb(result["best"]), Jsonb(result["ranked"]),
                      result["evaluations"], result["solver_seconds"]))


# ---------------------------------------------------------------- sweep

def parse_sweep(body: Any) -> tuple[Problem, list[Weights]]:
    if not isinstance(body, dict):
        raise ApiError("VALIDATION_FAILED", "Request body must be a JSON object")
    problem = parse({k: v for k, v in body.items() if k != "weight_sets"})
    raw, errors = body.get("weight_sets"), []
    if not isinstance(raw, list) or not 1 <= len(raw) <= 50:
        raise ApiError("VALIDATION_FAILED", "Invalid sweep", errors=[{"field": "weight_sets", "message": "1 to 50 weight sets"}])
    sets = [weights(w, f"weight_sets[{i}]", errors) for i, w in enumerate(raw)]
    validation.raise_if(errors, "Invalid sweep")
    return problem, [w for w in sets if w is not None]


def sweep(body: Any, progress=lambda _: None) -> dict[str, Any]:
    """One OptimizeResult per weight set. Every set has its own budget, so a set's answer does not depend on its place."""
    problem, sets = parse_sweep(body)
    zones, results = limits(problem), []
    for i, w in enumerate(sets):
        results.append({"weights": vars(w), **run(problem, Evaluator(problem, zones), w)})
        progress((i + 1) / len(sets))
    return {"results": results}

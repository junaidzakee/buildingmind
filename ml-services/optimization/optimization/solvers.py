"""Search over candidate vectors: one level index per decision variable (0 = leave the zone alone).

Every solver asks the same Evaluator, which simulates new candidates on the twin in batches, remembers all of them and
stops the search when the budget is used. The best candidate is always one the twin has simulated, never a prediction
of a surrogate.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable, Iterable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, differential_evolution, milp

from bm_common.problems import ApiError
from optimization import clients
from optimization.objective import Outcome, evaluate
from optimization.problem import Problem, Weights, named

Vector = tuple[int, ...]
INFEASIBLE = 1.0                    # added to J (which is at most the sum of the weights)
MILP_CUTS = 10


class BudgetUsed(Exception):
    pass


class Evaluator:
    def __init__(self, problem: Problem, limits: dict[str, dict]):
        self.problem, self.limits = problem, limits
        self.seen: dict[Vector, Outcome] = {}
        self.seeds: list[Outcome] = []
        self.evaluations = 0
        self.deadline = time.monotonic() + problem.max_seconds

    def _simulate(self, candidates: list[dict]) -> list[Outcome]:
        p = self.problem
        out: list[Outcome] = []
        for i in range(0, len(candidates), clients.MAX_BATCH):
            answer = clients.simulate(p.building_id, p.start, p.horizon_min, candidates[i:i + clients.MAX_BATCH])
            out += [evaluate(r, p.horizon_min, self.limits, p.use_comfort, p.hard_limits) for r in answer["results"]]
        self.evaluations += len(candidates)
        return out

    def ask(self, vectors: Iterable[Vector]) -> None:
        """Simulates the vectors not seen yet, as far as the budget goes; BudgetUsed when some had to be left out.
        Doing nothing is always simulated first and does not count against the budget."""
        new = [v for v in dict.fromkeys(vectors) if v not in self.seen]
        nothing = (0,) * len(self.problem.variables)
        first = nothing not in self.seen
        room = self.problem.max_evaluations - self.evaluations + (0 if first else 1)
        chosen = [v for v in new if v != nothing][:max(0, room)]
        if not first and time.monotonic() > self.deadline and chosen:
            raise BudgetUsed
        batch = ([nothing] if first else []) + chosen
        if batch:
            batched = [{"candidate_id": "none" if v == nothing else f"opt-{len(self.seen) + i}",
                      "actions": named(self.problem.variables, v)} for i, v in enumerate(batch)]
            self.seen.update(zip(batch, self._simulate(batched)))
        if len(chosen) < len([v for v in new if v != nothing]):
            raise BudgetUsed

    def _idle(self, acted: set[str]) -> list[dict]:
        """The other zones, named once each."""
        return [a for a in named(self.problem.variables, (0,) * len(self.problem.variables)) if a["zone_id"] not in acted]

    def ask_seeds(self) -> None:
        """Seeds as proposed. One the twin refuses is reported as infeasible, the others still count."""
        def fill(seed: dict) -> dict:
            acted = {a["zone_id"] for a in seed["actions"]}
            return {**seed, "actions": [*seed["actions"], *self._idle(acted)]}

        seeds = [fill(s) for s in self.problem.seeds]
        if not seeds:
            return
        try:
            self.seeds = self._simulate(seeds)
        except ApiError as exc:
            if exc.code not in ("VALIDATION_FAILED", "CAPABILITY_MISSING"):
                raise
            for seed in seeds:
                try:
                    self.seeds += self._simulate([seed])
                except ApiError as one:
                    if one.code not in ("VALIDATION_FAILED", "CAPABILITY_MISSING"):
                        raise
                    why = "; ".join(e["message"] for e in one.errors[:2]) or one.detail
                    actions = tuple(a for a in seed["actions"] if a.get("action_type") != "NO_ACTION")
                    self.seeds.append(Outcome(seed["candidate_id"], actions, 1.0, 1.0, 1.0, 0.0, math.inf, 0.0, None, False,
                                              (f"refused by the digital twin: {why}",)))

    def stored(self, o: Outcome) -> str | None:
        """Simulates the chosen candidate once more, stored, so that its scenario can be looked up."""
        p, acted = self.problem, {a["zone_id"] for a in o.actions}
        actions = [*o.actions, *self._idle(acted)]
        answer = clients.simulate(p.building_id, p.start, p.horizon_min, [{"candidate_id": o.candidate_id, "actions": actions}], store=True)
        return answer["results"][0]["scenario_id"]

    def score(self, v: Vector, w: Weights) -> float:
        o = self.seen.get(v)
        return math.inf if o is None else o.objective(w) + (0.0 if o.feasible else INFEASIBLE)


def solve(ev: Evaluator, w: Weights) -> None:
    """Runs the problem's solver; the candidates are in ev.seen and ev.seeds."""
    ev.ask([])                      # doing nothing
    ev.ask_seeds()
    try:
        SOLVER[ev.problem.solver](ev, w)
    except BudgetUsed:
        pass


def _exhaustive(ev: Evaluator, w: Weights) -> None:
    ev.ask(itertools.product(*(range(len(v.levels)) for v in ev.problem.variables)))


def _grid(ev: Evaluator, w: Weights) -> None:
    """The same number of evenly spread levels for every variable, as many as the budget allows."""
    sizes = [len(v.levels) for v in ev.problem.variables]
    k = max(sizes)
    while k > 2 and math.prod(min(k, s) for s in sizes) > ev.problem.max_evaluations:
        k -= 1
    axes = [sorted({round(x) for x in np.linspace(0, s - 1, min(k, s))}) for s in sizes]
    ev.ask(itertools.product(*axes))


def _differential_evolution(ev: Evaluator, w: Weights) -> None:
    """Evolutionary search (GA family) on the level indices."""
    sizes = [len(v.levels) for v in ev.problem.variables]
    population = max(5, min(24, ev.problem.max_evaluations // 4))

    def f(x: np.ndarray) -> np.ndarray:
        vectors = [tuple(int(round(c)) for c in column) for column in np.atleast_2d(x.T)]
        ev.ask(vectors)
        return np.array([ev.score(v, w) for v in vectors])

    if all(s == 1 for s in sizes):
        return
    rng = np.random.default_rng(ev.problem.seed)
    start = rng.integers(0, np.array(sizes), size=(population, len(sizes))).astype(float)
    start[0] = [s - 1 for s in sizes]
    start[1] = [min(1, s - 1) for s in sizes]
    differential_evolution(f, [(0, s - 1) for s in sizes], init=start, integrality=[True] * len(sizes), vectorized=True,
                           updating="deferred", polish=False, maxiter=200, tol=1e-6, rng=ev.problem.seed)


def _pso(ev: Evaluator, w: Weights, inertia: float = 0.7, own: float = 1.5, swarm: float = 1.5) -> None:
    """Particle swarm on the level indices, positions rounded when evaluated; ends after 8 rounds without a gain."""
    top = np.array([len(v.levels) - 1 for v in ev.problem.variables], dtype=float)
    rng = np.random.default_rng(ev.problem.seed)
    n = max(4, min(20, ev.problem.max_evaluations // 5))
    x = rng.random((n, len(top))) * top
    x[0] = top
    v = (rng.random(x.shape) - 0.5) * top
    best_x, best_f = x.copy(), np.full(n, math.inf)
    lead, idle = math.inf, 0
    while idle < 8:
        vectors = [tuple(int(c) for c in row) for row in np.rint(x)]
        ev.ask(vectors)
        f = np.array([ev.score(k, w) for k in vectors])
        better = f < best_f
        best_x[better], best_f[better] = x[better], f[better]
        idle = 0 if best_f.min() < lead - 1e-9 else idle + 1
        lead = min(lead, best_f.min())
        g = best_x[best_f.argmin()]
        v = inertia * v + own * rng.random(x.shape) * (best_x - x) + swarm * rng.random(x.shape) * (g - x)
        x = np.clip(x + v, 0, top)


def _milp(ev: Evaluator, w: Weights) -> None:
    """Mixed-integer linear programme on a linearised twin: every level of every variable is simulated alone, the
    changes of J are taken to add up, and HiGHS picks one level per variable. The twin then checks the answer; a
    combination it finds infeasible is cut off and the programme solved again. When every answer was infeasible, the levels are
    added one variable at a time, best first, keeping each that the twin finds feasible and better."""
    sizes = [len(v.levels) for v in ev.problem.variables]
    per = max(1, (ev.problem.max_evaluations - MILP_CUTS) // max(1, len(sizes)))
    choices = [sorted({0, *(round(x) for x in np.linspace(1, s - 1, min(per, s - 1)))}) if s > 1 else [0] for s in sizes]
    n = len(sizes)
    single = {(i, k): tuple(k if j == i else 0 for j in range(n)) for i in range(n) for k in choices[i]}
    ev.ask(single.values())
    nothing = ev.seen[(0,) * n].objective(w)
    keys = [key for key, v in single.items() if ev.seen[v].feasible]
    cost = np.array([ev.seen[single[key]].objective(w) - nothing for key in keys])
    rows = [LinearConstraint([[1.0 if key[0] == i else 0.0 for key in keys]], 1, 1) for i in range(n)]
    for _ in range(MILP_CUTS):
        answer = milp(cost, integrality=np.ones(len(keys)), bounds=Bounds(0, 1), constraints=rows)
        if answer.x is None:
            return
        on = [key for key, x in zip(keys, answer.x) if x > 0.5]
        vector = tuple(k for _, k in sorted(on))
        ev.ask([vector])
        if ev.seen[vector].feasible:
            return
        rows.append(LinearConstraint([[1.0 if key in on else 0.0 for key in keys]], 0, n - 1))
    kept, best = (0,) * n, nothing
    for _, (i, k) in sorted((c, key) for c, key in zip(cost, keys) if c < 0):
        if kept[i] == 0:
            vector = (*kept[:i], k, *kept[i + 1:])
            ev.ask([vector])
            if ev.seen[vector].feasible and ev.seen[vector].objective(w) < best:
                kept, best = vector, ev.seen[vector].objective(w)


SOLVER: dict[str, Callable[[Evaluator, Weights], None]] = {
    "EXHAUSTIVE": _exhaustive, "GRID": _grid, "DIFFERENTIAL_EVOLUTION": _differential_evolution, "PSO": _pso, "MILP": _milp}

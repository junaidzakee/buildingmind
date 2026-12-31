"""The comparison of the three policies (docs/research/S5_AGENTIC_AI.md section 3, fixed before the first run).

Every hour of a day each policy decides from the same measured state. Afterwards all actions of a policy's day are
simulated together over the 24 hours, which gives its energy, peak and comfort; the same day without one of the actions
gives that action's own effect. An action counts only in the zones where heating or cooling was measured as running during
it, because the simulated day can have it on when it was off (scoring 2). An exhaustive search at every decision time says how good each decision was.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from agentic.agents import specialists
from agentic.tools import cost
from agentic.tools.llm import Llm
from agentic.tools.services import Tools
from agentic.workflows import catalogue as cat
from agentic.workflows.cycle import DAY_MIN, CycleGraph
from agentic.workflows.state import iso, now_iso
from bm_common.problems import ApiError

log = logging.getLogger("agentic.experiment")
POLICIES = ("RULE_BASED", "OPTIMISATION", "AGENTIC")
MAX_COMBINATIONS = 200                  # of the exhaustive reference
STEPS = (0.1, 0.25, 0.5)
ACTION_MIN = 60
STEP_MIN = 15
SCORING = 2                             # 1 counted every action (until 2026-12-30)
PARALLEL_DAYS = 4
MAX_FALLBACK_SHARE = 0.05
NOTES = ["Simulated with the digital twin; nothing was measured or controlled.",
         "The twin understates how fast rooms react (safety factor 5 on temperature changes), so savings are optimistic.",
         "Weather of the hours ahead is the measured weather, for every policy.",
         "An action is one decision, whichever zones it covers.",
         "An action counts only in zones where heating or cooling was measured as running during it (scoring 2)."]


@dataclass
class Decision:
    offset_min: int
    actions: list[dict[str, Any]]
    expected_pct: float | None
    seconds: float
    fell_back: str | None               # why the language model was not used
    tokens_in: int
    tokens_out: int
    model: str | None = None
    correct: bool = False
    window_kwh: float = 0.0


@dataclass
class PolicyDay:
    decisions: list[Decision]
    kpis: dict[str, float] = field(default_factory=dict)
    own_pct: list[float] = field(default_factory=list)          # own effect of every action
    while_off: int = 0                                          # actions of which no zone counts


def reduce_step(zones: int) -> float:
    """The finest step whose combinations can all be tried."""
    for step in STEPS:
        if (round((1 - cat.REDUCE_MIN) / step) + 1) ** zones <= MAX_COMBINATIONS:
            return step
    raise ApiError("VALIDATION_FAILED", f"A comparison of {zones} zones has too many combinations for an exhaustive reference")


class Experiment:
    def __init__(self, request: dict[str, Any], tools: Tools | None = None, llm: Llm | None = None):
        self.r, self.tools = request, tools or Tools()
        self.graph = CycleGraph(self.tools, llm).graph
        self.interval = request.get("cycle_interval_min") or 60
        self.threshold = request.get("unnecessary_action_threshold_pct", 2.0)
        self.seed = request.get("random_seed") or 42
        self.offsets = range(0, DAY_MIN - cat.WINDOW_MIN + 1, self.interval)

    # ------------------------------------------------------------ one day
    def baseline(self, day: pd.Timestamp) -> dict[str, Any] | None:
        """The day without actions, or None when the twin cannot simulate it from midnight or from one of the decision times
        (incomplete measurements). Checked before any policy runs, so it is the same day for all of them."""
        nothing = [{"candidate_id": "none", "actions": []}]
        try:
            whole = self.tools.simulate(self.r["building_id"], iso(day), DAY_MIN, nothing, store=False)["baseline"]
            for offset in self.offsets:
                self.tools.simulate(self.r["building_id"], iso(day + pd.Timedelta(minutes=offset)), cat.WINDOW_MIN, nothing, store=False)
            return whole
        except ApiError as exc:
            if exc.code == "DEPENDENCY_UNAVAILABLE":
                raise
            return None

    def decide(self, policy: str, at: str, offset: int, weights: dict[str, float], setup: dict[str, Any]) -> Decision:
        request = {"building_id": self.r["building_id"], "trigger": {"type": "EXPERIMENT", "ref": self.r["experiment_id"]}, "policy": policy,
                   "autonomy_mode": "AUTO_WITHIN_LIMITS", "weights": weights, "simulation_time": at, "random_seed": self.seed, "experiment": setup}
        started = time.perf_counter()
        s = self.graph.invoke({"cycle_id": str(uuid.uuid4()), "request": request, "mode": "EXPERIMENT", "started_at": now_iso(), "status": "RUNNING", "steps": []})
        seconds = time.perf_counter() - started
        for step in s["steps"]:         # a module that is down would make a policy look bad: stop instead
            if (step.get("error") or {}).get("code") == "DEPENDENCY_UNAVAILABLE":
                raise ApiError("DEPENDENCY_UNAVAILABLE", f"{at} {step['node']}: {step['error']['detail']}")
        if s.get("fallback_reason"):
            log.warning("%s: decided without the language model: %s", at, s["fallback_reason"])
        acts = s["status"] == "COMPLETED"
        usage = [x["llm"] for x in s["steps"] if x.get("llm")]
        return Decision(offset, s["decision"]["actions"] if acts else [], s["decision"]["expected_saving_pct"] if acts else None, seconds,
                        s.get("fallback_reason"), sum(u["input_tokens"] for u in usage), sum(u["output_tokens"] for u in usage),
                        usage[0]["model"] if usage else None)

    def judge(self, at: str, weights: dict[str, float], setup: dict[str, Any], decisions: dict[str, Decision]) -> None:
        """Marks which decisions are within alpha x threshold of the best of all combinations."""
        zones = cat.variables([{"zone_id": z["zone_id"], "actions": {"HVAC_REDUCE": {"min": cat.REDUCE_MIN, "max": 1.0, "step": setup["reduce_step"]}}}
                               for z in setup["agent_policy"]["zones"]], None, ACTION_MIN)
        seeds = [{"candidate_id": p, "actions": d.actions} for p, d in decisions.items() if d.actions]
        result = self.tools.optimise({"building_id": self.r["building_id"], "start": at, "horizon_min": cat.WINDOW_MIN, "decision_variables": zones,
                                      "seed_candidates": seeds, "weights": weights, "solver": "EXHAUSTIVE",
                                      "budget": {"max_evaluations": MAX_COMBINATIONS, "max_seconds": 120}})
        ranked = {x["candidate_id"]: x for x in result["ranked"]}
        best = result["best"]["objective"] if result["best"] else result["no_action_objective"]
        for p, d in decisions.items():
            j, feasible = (ranked[p]["objective"], ranked[p]["feasible"]) if d.actions else (result["no_action_objective"], True)
            d.correct = feasible and j <= best + weights["alpha"] * self.threshold / 100 + 1e-9
        if seeds:
            base = self.tools.simulate(self.r["building_id"], at, cat.WINDOW_MIN, [{"candidate_id": "none", "actions": []}], store=False)["baseline"]
            for d in decisions.values():
                d.window_kwh = base["energy_kwh"]

    def day(self, day: pd.Timestamp, weights: dict[str, float], setup: dict[str, Any]) -> dict[str, PolicyDay]:
        out: dict[str, PolicyDay] = {p: PolicyDay([]) for p in self.r["policies"]}
        for offset in self.offsets:
            at = iso(day + pd.Timedelta(minutes=offset))
            decisions = {p: self.decide(p, at, offset, weights, setup) for p in out}
            self.judge(at, weights, setup, decisions)
            for p, d in decisions.items():
                out[p].decisions.append(d)
        running = {o: self.running(day + pd.Timedelta(minutes=o)) for o in self.offsets if any(d.actions for r in out.values() for d in r.decisions if d.offset_min == o)}
        for p, result in out.items():
            self.whole_day(day, result, running)
        return out

    def running(self, at: pd.Timestamp) -> set[str]:
        """Zones whose heating or cooling was measured as running at some time during an action that starts at `at`."""
        zones: set[str] = set()
        for minute in range(0, ACTION_MIN, STEP_MIN):
            state = self.tools.building_state(self.r["building_id"], iso(at + pd.Timedelta(minutes=minute)))
            zones |= specialists.running_zones(specialists.summarise_state(state))
        return zones

    def whole_day(self, day: pd.Timestamp, result: PolicyDay, running: dict[int, set[str]]) -> None:
        acts = [d for d in result.decisions if d.actions]
        counted = {id(d): [a for a in d.actions if a["zone_id"] in running[d.offset_min]] for d in acts}
        result.while_off = sum(not c for c in counted.values())

        def together(leave_out: Decision | None) -> list[dict[str, Any]]:
            return [{**a, "start_offset_min": d.offset_min} for d in acts if d is not leave_out for a in counted[id(d)]]

        candidates = [{"candidate_id": "all", "actions": together(None)}] + [
            {"candidate_id": f"without-{i}", "actions": together(d)} for i, d in enumerate(acts) if counted[id(d)]]
        full, *rest = self.tools.simulate(self.r["building_id"], iso(day), DAY_MIN, candidates, store=False)["results"]
        result.kpis = {**{k: full["result"][k] for k in ("energy_kwh", "peak_kw", "comfort_violation_zone_h")},
                       "added": full["comfort"].get("added_violation_zone_h", 0.0)}
        without = {w["candidate_id"]: w["result"]["energy_kwh"] for w in rest}
        for i, d in enumerate(acts):
            saved = without.get(f"without-{i}", full["result"]["energy_kwh"]) - full["result"]["energy_kwh"]
            result.own_pct.append(100 * saved / d.window_kwh if d.window_kwh > 0 else 0.0)

    # ------------------------------------------------------------ all of it
    def run(self, progress: Callable[[float], None] = lambda _: None) -> dict[str, Any]:
        start, end = (pd.Timestamp(self.r["period"][k]).tz_convert("UTC") for k in ("start", "end"))
        days = list(pd.date_range(start, end - pd.Timedelta(days=1), freq="D"))
        with ThreadPoolExecutor(PARALLEL_DAYS) as pool:
            baselines = dict(zip(days, pool.map(self.baseline, days)))
            used = [d for d in days if baselines[d] is not None]
            if not used:
                raise ApiError("VALIDATION_FAILED", "The digital twin can simulate no day of this period")
            if any(baselines[d]["energy_kwh"] is None for d in used):
                raise ApiError("CAPABILITY_MISSING", "This building has no HVAC energy model, so policies cannot be compared", missing=["hvac_power"])
            state = self.tools.building_state(self.r["building_id"], iso(used[0]))
            zones = [z["zone_id"] for z in state["zones"]]
            setup = {"reduce_step": reduce_step(len(zones)), "durations": [ACTION_MIN], "agent_policy": {
                "building_id": self.r["building_id"], "kill_switch": False, "unnecessary_action_threshold_pct": self.threshold,
                "zones": [{"zone_id": z, "autonomy_mode": "AUTO_WITHIN_LIMITS", "allowed_actions": ["HVAC_REDUCE"],
                           "hard_t_min_degc": 18.0, "hard_t_max_degc": 28.0} for z in zones]}}
            jobs = [(d, w) for w in self.r["weight_sets"] for d in used]
            results: list[dict[str, PolicyDay]] = []
            for one in pool.map(lambda job: self.day(*job, setup), jobs):
                results.append(one)
                progress(len(results) / len(jobs))
        base = {"energy_kwh": sum(baselines[d]["energy_kwh"] for d in used), "peak_demand_kw": max(baselines[d]["peak_kw"] for d in used),
                "comfort_violation_zone_h": sum(baselines[d]["comfort_violation_zone_h"] for d in used)}
        prices = [self.tools.price(self.r["building_id"], iso(d)) for d in used]
        base["cost"] = self.cost([baselines[d]["energy_kwh"] for d in used], prices)
        metrics = []
        for i, w in enumerate(self.r["weight_sets"]):
            part = results[i * len(used):(i + 1) * len(used)]
            for p in self.r["policies"]:
                m = self.metrics(p, w, [r[p] for r in part], base["energy_kwh"])
                spent = self.cost([r[p].kpis["energy_kwh"] for r in part], prices)
                metrics.append({**m, "cost": spent, "cost_savings": None if spent is None else round(base["cost"] - spent, 3)})
        notes = [*NOTES, f"Catalogue: HVAC_REDUCE {cat.REDUCE_MIN:g} to 1 in steps of {setup['reduce_step']:g}, {ACTION_MIN} min, {len(zones)} zones."]
        if (state.get("building") or {}).get("occupancy_synthetic") is not None:
            notes.append("Occupancy is not measured in this building; the rule uses a synthetic schedule.")
        return {"experiment_id": self.r["experiment_id"], "environment": self.r["environment"], "scoring": SCORING, "period": self.r["period"],
                "baseline": {k: None if v is None else round(v, 3) for k, v in base.items()},
                "currency": prices[0] and prices[0]["currency"], "cost_basis": " ".join(dict.fromkeys(cost.basis(p) for p in prices)), "metrics": metrics, "days_used": len(used),
                "days_skipped": [d.date().isoformat() for d in days if baselines[d] is None], "notes": notes}

    @staticmethod
    def cost(kwh: list[float], prices: list[dict[str, Any] | None]) -> float | None:
        """Heat per day at that day's price; None as soon as one day has no price."""
        parts = [cost.savings(k, p)["electricity_kwh"] * p["price_per_kwh"] for k, p in zip(kwh, prices) if p is not None]
        return round(sum(parts), 3) if len(parts) == len(kwh) else None

    def metrics(self, policy: str, weights: dict[str, float], days: list[PolicyDay], base_kwh: float) -> dict[str, Any]:
        decisions = [d for x in days for d in x.decisions]
        own = [p for x in days for p in x.own_pct]
        errors = [abs(d.expected_pct - p) for x in days for d, p in zip([d for d in x.decisions if d.actions], x.own_pct) if d.expected_pct is not None]
        energy, fallbacks = sum(x.kpis["energy_kwh"] for x in days), sum(d.fell_back is not None for d in decisions)
        if policy == "AGENTIC" and fallbacks > MAX_FALLBACK_SHARE * len(decisions):
            raise ApiError("DEPENDENCY_UNAVAILABLE", f"The language model could not be used in {fallbacks} of {len(decisions)} decisions; that is not an agentic result. "
                           + "; ".join(f"{n} x {why}" for why, n in Counter(d.fell_back for d in decisions if d.fell_back).most_common(3)))
        return {"policy": policy, "weights": weights, "energy_kwh": round(energy, 3), "energy_savings_pct": round(100 * (1 - energy / base_kwh), 2),
                "comfort_violation_zone_h": round(sum(x.kpis["comfort_violation_zone_h"] for x in days), 2),
                "added_comfort_violation_zone_h": round(sum(x.kpis["added"] for x in days), 2),
                "peak_demand_kw": round(max(x.kpis["peak_kw"] for x in days), 3), "unnecessary_actions": sum(p < self.threshold for p in own),
                "decision_accuracy_pct": round(100 * sum(d.correct for d in decisions) / len(decisions), 1),
                "mean_response_time_s": round(sum(d.seconds for d in decisions) / len(decisions), 3), "cycles": len(decisions),
                "actions": len(own), "actions_while_off": sum(x.while_off for x in days), "no_action_cycles": len(decisions) - len(own), "fallbacks": fallbacks,
                "mean_prediction_error_pct": round(sum(errors) / len(errors), 2) if errors else None,
                "llm_model": ", ".join(sorted({d.model for d in decisions if d.model})) or None, "llm_input_tokens": sum(d.tokens_in for d in decisions), "llm_output_tokens": sum(d.tokens_out for d in decisions)}

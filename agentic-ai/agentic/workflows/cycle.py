"""The decision cycle as a LangGraph graph (ARCHITECTURE section 6, docs/diagrams/03-agentic-workflow.mmd).

    observe -> reason.energy, reason.occupancy, reason.anomaly -> triage -> plan -> simulate -> validate_comfort
            -> optimise -> decide -> explain -> guard -> (approval) -> act -> evaluate

One graph serves the three policies: OPTIMISATION goes from observe straight to optimise; RULE_BASED goes from observe to
plan, where the rule takes the planner's place, and then to optimise, which only checks it. The language model is called in plan and
explain and nowhere else. A cycle of an experiment ends at the guard; a live one stores a recommendation and pauses for
an operator unless every zone involved may act within limits by itself.

A request's scope chooses what is decided: HVAC as above; HVAC_SCHEDULE lets the optimiser plan blocks of the next 24 hours;
LIGHTING goes from plan straight to decide, because switching lights off is measured and not simulated (workflows/scopes.py).
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agentic.agents import specialists
from agentic.settings import get_settings
from agentic.tools import cost
from agentic.tools.llm import Llm, LlmUnavailable
from agentic.tools.services import Tools
from agentic.workflows import catalogue as cat
from agentic.workflows import scopes
from agentic.workflows.scopes import HVAC, LIGHTING, SCHEDULE, WINDOWS, scope_of
from agentic.workflows.state import CycleState, iso, now_iso, shift
from bm_common.problems import ApiError

STALE_S = 3600                          # older than this, measurements are not "now"
RULE_VALUE, RULE_MIN = 0.5, 60
DAY_MIN = 24 * 60
Result = tuple[dict[str, Any], str, dict[str, Any]]


def _problem(exc: ApiError) -> dict[str, Any]:
    return {"type": f"https://buildingmind.ai/problems/{exc.code.lower().replace('_', '-')}", "title": "A module could not answer",
            "status": exc.status, "code": exc.code, "detail": exc.detail}


def _stop(reason: str, summary: str | None = None, **extra: Any) -> Result:
    return {"status": "NO_ACTION", "no_action_reason": reason}, summary or reason, extra


def describe(actions: list[dict[str, Any]]) -> str:
    def one(a: dict[str, Any]) -> str:
        what = {"HVAC_REDUCE": lambda: f"heating and cooling at {a['value']:.0%}", "HVAC_OFF": lambda: "heating and cooling off",
                "SET_SETPOINT": lambda: f"setpoint {a['value']:g} degC", "LIGHTING_OFF": lambda: "lights off"}[a["action_type"]]()
        return f"{a['zone_id']}: {what} for {a['duration_min']} min"
    return "; ".join(one(a) for a in actions)


class CycleGraph:
    def __init__(self, tools: Tools | None = None, llm: Llm | None = None, checkpointer: Any = None):
        self.tools, self.llm = tools or Tools(), llm or Llm()
        g = StateGraph(CycleState)
        nodes = {"observe": self.observe, "reason.energy": self.reason_energy, "reason.occupancy": self.reason_occupancy,
                 "reason.anomaly": self.reason_anomaly, "triage": self.triage, "plan": self.plan, "simulate": self.simulate,
                 "validate_comfort": self.validate_comfort, "optimise": self.optimise, "decide": self.decide,
                 "explain": self.explain, "guard": self.guard, "act": self.act, "evaluate": self.evaluate}
        for name, fn in nodes.items():
            g.add_node(name, self._step(name, fn))
        g.add_node("approval", self.approval)
        g.add_edge(START, "observe")
        reasons = ["reason.energy", "reason.occupancy", "reason.anomaly"]
        g.add_conditional_edges("observe", self._after_observe, [*reasons, "plan", "optimise", END])
        g.add_edge(reasons, "triage")

        def go(then: str | Callable[[CycleState], str]):
            return lambda s: END if s.get("status") == "NO_ACTION" else then if isinstance(then, str) else then(s)

        g.add_conditional_edges("triage", go("plan"), ["plan", END])
        # Candidates are starting points. Without any (language model unavailable, or none that is allowed, can be simulated and
        # keeps comfort) the optimiser searches from nothing.
        g.add_conditional_edges("plan", go(lambda s: "decide" if scope_of(s["request"]) == LIGHTING else "optimise"
                                           if not s["candidates"] or s["request"]["policy"] == "RULE_BASED" else "simulate"), ["simulate", "optimise", "decide", END])
        g.add_conditional_edges("simulate", go(lambda s: "validate_comfort" if s["candidates"] else "optimise"), ["validate_comfort", "optimise", END])
        for a, b in (("validate_comfort", "optimise"), ("optimise", "decide"),
                     ("decide", "explain"), ("explain", "guard")):
            g.add_conditional_edges(a, go(b), [b, END])
        g.add_conditional_edges("guard", go(lambda s: END if s["mode"] == "EXPERIMENT" else "approval"), ["approval", END])
        g.add_conditional_edges("approval", go("act"), ["act", END])
        g.add_conditional_edges("act", go("evaluate"), ["evaluate", END])
        g.add_edge("evaluate", END)
        self.graph = g.compile(checkpointer=checkpointer)

    @staticmethod
    def _after_observe(s: CycleState):
        if s.get("status") == "NO_ACTION":
            return END
        return {"RULE_BASED": "plan", "OPTIMISATION": "optimise"}.get(
            s["request"]["policy"], ["reason.energy", "reason.occupancy", "reason.anomaly"])

    @staticmethod
    def _step(name: str, fn: Callable[[CycleState], Result]) -> Callable[[CycleState], dict[str, Any]]:
        def run(state: CycleState) -> dict[str, Any]:
            t = time.perf_counter()
            update, summary, extra = fn(state)
            if update.get("status") == "NO_ACTION" and not state.get("decided_at"):
                update = {"decided_at": now_iso(), **update}
            step = {"node": name, "duration_ms": round((time.perf_counter() - t) * 1000), "summary": summary[:1000], **extra}
            return {**update, "steps": [step]}
        return run

    # ------------------------------------------------------------ observe
    def observe(self, s: CycleState) -> Result:
        r = s["request"]
        building, experiment = r["building_id"], r.get("experiment")
        if r["autonomy_mode"] == "OFF":
            return _stop("autonomy is off for this request")
        try:
            policy = experiment["agent_policy"] if experiment else self.tools.policy(building)
            if policy["kill_switch"]:
                return _stop("the kill switch of this building is on")
            at = r.get("simulation_time")
            if at is None and r["trigger"]["type"] == "ANOMALY" and r["trigger"].get("ref"):
                at = self.tools.anomaly(r["trigger"]["ref"])["started_at"]
            at = None if at is None else iso(pd.Timestamp(at).ceil("15min"))
            lights = scope_of(r) == LIGHTING            # decided from the last complete step, the one before `at`
            raw = self.tools.building_state(building, shift(at, -scopes.STEP_MIN) if at and lights else at)
        except ApiError as exc:
            return _stop(f"the building cannot be observed: {exc.detail}", error=_problem(exc))
        o = specialists.summarise_state(raw)
        if o["freshness_s"] > STALE_S:
            return _stop(f"the newest measurements are {o['freshness_s'] / 3600:.0f} hours older than the time asked for")
        catalogue = scopes.lighting_catalogue(raw, policy) if lights else cat.build(o["zones"], policy, (experiment or {}).get("reduce_step", 0.1))
        if lights:
            o["at"] = shift(o["at"], scopes.STEP_MIN)
        update = {"at": iso(o["at"]), "agent_policy": policy, "observation": o, "catalogue": catalogue,
                  "replay": pd.Timestamp(o["at"]) < pd.Timestamp.now("UTC") - pd.Timedelta(minutes=WINDOWS[scope_of(r)])}
        if not catalogue:
            why = "no zone with measured lighting and occupancy may be acted on" if lights else "no zone may be acted on"
            return {**update, "status": "NO_ACTION", "no_action_reason": why}, why, {}
        temps = [z["air_temperature_degc"] for z in o["zones"] if z["air_temperature_degc"] is not None]
        shown = [f"{len(o['zones'])} zones" + (f" at {min(temps):.1f} to {max(temps):.1f} degC" if temps else "")]
        if o["hvac_kw"] is not None:
            shown.append(f"heating and cooling {o['hvac_kw']:.2f} kW")
        if lights:
            shown.append(f"lights {sum(c['lighting_kw'] for c in catalogue):.2f} kW, {sum(not c['occupied'] for c in catalogue)} rooms empty")
        if o["outdoor_temperature_degc"] is not None:
            shown.append(f"outside {o['outdoor_temperature_degc']:.1f} degC")
        return update, ", ".join(shown), {}

    # ------------------------------------------------------------ reason (three agents, in parallel)
    @staticmethod
    def _finding(key: str, ask: Callable[[], tuple[Any, str]]) -> Result:
        try:
            finding, summary = ask()
        except ApiError as exc:
            return {"findings": {key: None}}, f"no finding: {exc.detail}", {"error": _problem(exc)}
        return {"findings": {key: finding}}, summary, {}

    def reason_energy(self, s: CycleState) -> Result:
        return self._finding("energy", lambda: specialists.energy(self.tools, s["request"]["building_id"], s["at"], s["observation"]))

    def reason_occupancy(self, s: CycleState) -> Result:
        zones = [c["zone_id"] for c in s["catalogue"]]
        update, summary, extra = self._finding(
            "occupancy", lambda: specialists.occupancy(self.tools, s["request"]["building_id"], zones, s["at"]))
        limits, more, _ = self._finding("comfort_limits", lambda: (specialists.limits(self.tools, zones, s["at"]), "comfort limits known"))
        return {"findings": {**update["findings"], **limits["findings"]}}, f"{summary}; {more}", extra

    def reason_anomaly(self, s: CycleState) -> Result:
        trigger = s["request"]["trigger"]
        ref = trigger.get("ref") if trigger["type"] == "ANOMALY" else None
        return self._finding("anomalies", lambda: specialists.anomalies(self.tools, s["request"]["building_id"], s["at"], ref))

    def triage(self, s: CycleState) -> Result:
        if scope_of(s["request"]) != HVAC:
            return {}, "worth looking at: asked for " + ("an operating schedule" if scope_of(s["request"]) == SCHEDULE else "lighting"), {}
        worth, reason = specialists.worth_acting(s["observation"], s["findings"])
        return ({}, f"worth acting: {reason}", {}) if worth else _stop(reason)

    # ------------------------------------------------------------ plan
    def plan(self, s: CycleState) -> Result:
        if scope_of(s["request"]) == LIGHTING:
            return self._lights(s)
        if scope_of(s["request"]) == SCHEDULE:
            return {"candidates": []}, f"blocks of {scopes.BLOCK_MIN // 60} hours over the next 24 hours; the optimiser searches them", {}
        if s["request"]["policy"] == "RULE_BASED":
            return self._rule(s)
        experiment = s["request"].get("experiment")
        durations = (experiment or {}).get("durations", cat.DURATIONS)
        try:
            memory = [] if experiment else self.tools.outcome_statistics(s["request"]["building_id"])
        except ApiError:
            memory = []                 # helpful, not needed
        data = {"time_utc": s["at"], "building_state": s["observation"], "findings": s["findings"], "earlier_outcomes": memory,
                "action_catalogue": s["catalogue"], "durations_min": durations,
                "smallest_useful_saving_pct": s["agent_policy"]["unnecessary_action_threshold_pct"]}
        plan, update, extra, why = self._ask(s, lambda: self.llm.plan(data))
        if plan is None:
            return {**update, "candidates": None, "fallback_reason": why}, f"no language model used, optimiser only: {why}", extra
        good, refused = [], []
        for i, c in enumerate(plan.candidates[:10]):
            actions, reason = cat.check([a.model_dump() for a in c.actions], s["catalogue"], durations)
            if reason:
                refused.append(reason)
            else:
                good.append({"candidate_id": f"plan-{i + 1}", "actions": actions})
        dropped = f"; {len(refused)} refused: {'; '.join(refused)}" if refused else ""
        return {**update, "candidates": good}, f"{len(good)} candidates{dropped}. {plan.assessment}", extra

    @staticmethod
    def _lights(s: CycleState) -> Result:
        """Lights off where nobody was measured; the agent also asks whether somebody is expected."""
        predicted = None
        if s["request"]["policy"] == "AGENTIC":
            predicted = s["findings"].get("occupancy")
            if predicted is None:
                return _stop("whether somebody is expected in the empty rooms is not known")
        actions = scopes.lights_off(s["catalogue"], predicted)
        if not actions:
            return _stop("no empty room has its lights on" + (" and is expected to stay empty" if predicted is not None else ""))
        return {"candidates": [], "decision": scopes.lighting_decision(s["catalogue"], actions)}, f"lights off in {', '.join(a['zone_id'] for a in actions)}", {}

    @staticmethod
    def _rule(s: CycleState) -> Result:
        """IF occupancy < 5 THEN reduce HVAC."""
        o, allowed = s["observation"], {c["zone_id"] for c in s["catalogue"] if "HVAC_REDUCE" in c["actions"]}
        counts = {z["zone_id"]: specialists.people(z, o["occupancy_synthetic"]) for z in o["zones"] if z["zone_id"] in allowed}
        fires = [z for z, n in counts.items() if n is not None and n < specialists.RULE_PEOPLE]
        if not fires:
            return _stop(f"the rule does not fire: no zone is known to have fewer than {specialists.RULE_PEOPLE} people")
        actions = [{"zone_id": z, "action_type": "HVAC_REDUCE", "value": RULE_VALUE, "duration_min": RULE_MIN} for z in fires]
        return {"candidates": [{"candidate_id": "rule", "actions": actions}]}, f"the rule fires in {', '.join(fires)}", {}

    def _ask(self, s: CycleState, call: Callable[[], tuple[Any, dict[str, Any]]]) -> tuple[Any, dict[str, Any], dict[str, Any], str | None]:
        """(answer, state update with the usage, step extras, why there is no answer), within the cycle's cost guard."""
        limits, calls, tokens = get_settings(), s.get("llm_calls", 0), s.get("llm_tokens", 0)
        if calls >= limits.llm_max_calls or tokens >= limits.llm_max_tokens_per_cycle:
            return None, {}, {}, "the cost limit of this cycle is reached"
        try:
            answer, usage = call()
            why = None
        except LlmUnavailable as exc:
            answer, usage, why = None, getattr(exc, "usage", None), str(exc)
        if usage is None:
            return answer, {}, {}, why
        return answer, {"llm_calls": calls + 1, "llm_tokens": tokens + usage["input_tokens"] + usage["output_tokens"]}, {"llm": usage}, why

    # ------------------------------------------------------------ simulate, validate comfort
    def simulate(self, s: CycleState) -> Result:
        """Every candidate on the twin. One the twin refuses is left out; the others go on."""
        building = s["request"]["building_id"]
        refused = ("VALIDATION_FAILED", "CAPABILITY_MISSING")       # e.g. SolAce's twin cannot simulate setpoints

        def run(candidates):
            return self.tools.simulate(building, s["at"], cat.WINDOW_MIN, candidates, store=s["mode"] == "LIVE")["results"]

        try:
            try:
                results = run(s["candidates"])
            except ApiError as exc:
                if exc.code not in refused:
                    raise
                results = []
                for c in s["candidates"]:
                    try:
                        results += run([c])
                    except ApiError as one:
                        if one.code not in refused:
                            raise
        except ApiError as exc:
            return _stop(f"the digital twin cannot simulate this moment: {exc.detail}", error=_problem(exc))
        if not results:
            return {"candidates": []}, "the digital twin can simulate none of the candidates; the optimiser searches without them", {}
        found = {r["candidate_id"]: r for r in results}
        keep = [{**c, "simulated": {"saving_pct": None if (p := found[c["candidate_id"]]["delta"]["energy_pct"]) is None else -p,
                                    "added_violation_zone_h": found[c["candidate_id"]]["comfort"].get("added_violation_zone_h", 0.0),
                                    "in_distribution": found[c["candidate_id"]]["in_distribution"]}}
                for c in s["candidates"] if c["candidate_id"] in found]
        shown = ", ".join(f"{c['candidate_id']} saves {c['simulated']['saving_pct']:.1f}%" if c["simulated"]["saving_pct"] is not None
                          else f"{c['candidate_id']} saving unknown" for c in keep)
        return {"candidates": keep}, f"{len(keep)} of {len(s['candidates'])} candidates simulated: {shown}", {}

    def validate_comfort(self, s: CycleState) -> Result:
        """No added time outside the PMV limits, inside the twin's training range. The temperature limits, with the
        safety factor for what the twin understates, are checked by the optimiser for every candidate."""
        ok = [c for c in s["candidates"] if c["simulated"]["added_violation_zone_h"] <= 0 and c["simulated"]["in_distribution"]]
        return {"candidates": ok}, f"{len(ok)} of {len(s['candidates'])} candidates keep comfort", {}

    # ------------------------------------------------------------ optimise, decide
    def optimise(self, s: CycleState) -> Result:
        r, settings = s["request"], get_settings()
        rule = r["policy"] == "RULE_BASED"
        candidates = s.get("candidates")
        seeds = [{"candidate_id": c["candidate_id"], "actions": c["actions"]} for c in candidates or []]
        body = {"building_id": r["building_id"], "start": s["at"], "horizon_min": cat.WINDOW_MIN, "weights": r["weights"],
                "seed_candidates": seeds, "random_seed": r.get("random_seed") or 42, "solver": settings.solver,
                "budget": {"max_evaluations": settings.solver_evaluations, "max_seconds": 60}}
        if scope_of(r) == SCHEDULE:
            body |= {"horizon_min": scopes.DAY_MIN, "solver": "MILP", "decision_variables": scopes.blocks(s["catalogue"]),
                     "constraints": {"assume_occupied": True},          # nobody knows a day ahead who will be there
                     "budget": {"max_evaluations": settings.schedule_evaluations, "max_seconds": 90}}
        elif rule:                      # nothing to vary: only the hard limits and the training range are checked
            body |= {"constraints": {"use_comfort_constraints": False, "hard_temperature_limits": True},
                     "decision_variables": [{"zone_id": a["zone_id"], "action_type": "HVAC_REDUCE", "min": 1, "max": 1, "step": None,
                                             "duration_min": a["duration_min"]} for a in seeds[0]["actions"]]}
        else:
            body["decision_variables"] = cat.variables(s["catalogue"], candidates)
        if not body["decision_variables"]:
            return _stop("no zone allows an action the optimiser can vary")
        try:
            result = self.tools.optimise(body)
            if rule:
                return self._checked_rule(s, result, seeds[0])
        except ApiError as exc:
            return _stop(f"no optimisation possible: {exc.detail}", error=_problem(exc))
        best = result["best"]
        update = {"optimisation": {"run_id": result["run_id"], "no_action_objective": result["no_action_objective"]}}
        if best is None:
            return {**update, "status": "NO_ACTION", "no_action_reason": "no feasible action"}, "no feasible action", {}
        return ({**update, "decision": best}, f"best J {best['objective']:.3f} ({best['candidate_id']}, {result['evaluations']} options "
                f"simulated), doing nothing {result['no_action_objective']:.3f}", {})

    def _checked_rule(self, s: CycleState, result: dict[str, Any], seed: dict[str, Any]) -> Result:
        row = next(x for x in result["ranked"] if x["candidate_id"] == seed["candidate_id"])
        decision = {**row, "actions": seed["actions"], "scenario_id": None, "expected_comfort": None}
        if s["mode"] == "LIVE":         # what a recommendation needs to show
            shown = self.tools.simulate(s["request"]["building_id"], s["at"], cat.WINDOW_MIN, [seed])["results"][0]
            pmv = [z["max_abs_pmv"] for z in shown["zones"] if z.get("max_abs_pmv") is not None]
            decision |= {"scenario_id": shown["scenario_id"], "expected_comfort": {
                "max_abs_pmv": max(pmv) if pmv else None, "violation_zone_h": shown["result"]["comfort_violation_zone_h"]}}
        return {"optimisation": {"run_id": result["run_id"], "no_action_objective": result["no_action_objective"]},
                "decision": decision}, "limits of the rule's action checked, nothing optimised", {}

    def decide(self, s: CycleState) -> Result:
        d, threshold = s["decision"], s["agent_policy"]["unnecessary_action_threshold_pct"]
        if s["request"]["policy"] == "RULE_BASED" and scope_of(s["request"]) == HVAC:
            return {}, "act: the rule fired", {}
        if not d["actions"]:
            return _stop("leaving everything alone is the best option")
        if d["expected_saving_pct"] < threshold:
            return _stop(f"the expected saving of {d['expected_saving_pct']:.1f}% is below {threshold:g}%")
        return {}, f"act: expected saving {d['expected_saving_pct']:.1f}% >= {threshold:g}%", {}

    # ------------------------------------------------------------ explain, guard
    def _savings(self, s: CycleState) -> dict[str, Any] | None:
        """The expected saving in energy and money; None when the twin gives no energy."""
        d, building, scope = s["decision"], s["request"]["building_id"], scope_of(s["request"])
        if scope == LIGHTING:
            kwh = d["energy_kwh"]
        else:
            try:
                r = self.tools.simulate(building, s["at"], WINDOWS[scope], [{"candidate_id": "chosen", "actions": d["actions"]}], store=False)["results"][0]
            except ApiError:
                return None             # shown with the recommendation, not needed for the decision
            if r["result"]["energy_kwh"] is None:
                return None
            kwh = r["baseline"]["energy_kwh"] - r["result"]["energy_kwh"]
        return cost.savings(kwh, self.tools.price(building, s["at"]), lighting=scope == LIGHTING)

    def explain(self, s: CycleState) -> Result:
        d = s["decision"]
        scope = scope_of(s["request"])
        hours, live = WINDOWS[scope] // 60, s["mode"] != "EXPERIMENT"
        savings = self._savings(s) if live else None
        what = scopes.describe_schedule(s["at"], d["actions"]) if scope == SCHEDULE else describe(d["actions"])
        share = (f"{d['expected_saving_pct']:.1f}% of the building's lighting energy of the next hour, if the lights had stayed as they are and nobody comes in"
                 if scope == LIGHTING else f"{d['expected_saving_pct']:.1f}% of the heating and cooling energy of the next {hours} hours, simulated by the digital twin")
        money = (f" Money saved: about {savings['cost']:.2f} {savings['currency']} ({'' if scope == LIGHTING else f'assuming {get_settings().hvac_cop:g} units of heat per unit of electricity, '}"
                 f"price {savings['price_per_kwh']:.3f} {savings['currency']}/kWh).") if savings and savings["cost"] is not None else ""
        plain = f"{what}. Expected saving {share}.{money}"
        done = {"expected_savings": savings}
        if s["request"]["policy"] != "AGENTIC" or s.get("fallback_reason") or not live:
            return {"recommendation": {"rationale": plain, **done}}, "standard text", {}
        data = {"time_utc": s["at"], "building_state": s["observation"], "findings": s["findings"],
                "decision": {k: d[k] for k in ("actions", "expected_saving_pct", "expected_comfort")},
                "schedule": what if scope == SCHEDULE else None, "window_hours": hours}
        text, update, extra, why = self._ask(s, lambda: self.llm.explain(data))
        return ({**update, "recommendation": {"rationale": text + money + (f" Schedule: {what}." if scope == SCHEDULE else "") if text else plain, **done}}, f"explained by {extra['llm']['model']}" if text else f"standard text: {why}", extra)

    def guard(self, s: CycleState) -> Result:
        """The deterministic last check before anything is recommended. The backend checks again before it acts."""
        d, zones = s["decision"], {c["zone_id"]: c["actions"] for c in s["catalogue"]}
        problems = [f"{a['action_type']} is not allowed in {a['zone_id']}" for a in d["actions"] if a["action_type"] not in zones.get(a["zone_id"], {})]
        if not d["feasible"]:
            problems += d.get("reasons") or ["the action is not feasible"]
        if problems:
            return _stop("stopped by the safety guard: " + "; ".join(problems))
        done = {"decided_at": now_iso()}
        if s["mode"] == "EXPERIMENT":
            return {**done, "status": "COMPLETED"}, "passed", {}
        findings = s.get("findings") or {}
        acted = {a["zone_id"] for a in d["actions"]}
        anomalies = findings.get("anomalies") or []
        anomaly = next((a["id"] for a in anomalies if a["zone_id"] in acted or a["zone_id"] is None), None)
        recommendation = {
            "id": str(uuid.uuid5(uuid.UUID(s["cycle_id"]), "recommendation")), "cycle_id": s["cycle_id"], "actions": d["actions"],
            "expected_saving_pct": d["expected_saving_pct"], "expected_comfort": d.get("expected_comfort") or {},
            "expected_savings": s["recommendation"].get("expected_savings"), "rationale": s["recommendation"]["rationale"],
            "evidence": {"anomaly_id": anomaly, "scenario_id": d.get("scenario_id"), "optimisation_run_id": (s.get("optimisation") or {}).get("run_id"),
                         "forecast_issue_time": s["at"] if findings.get("energy") else None}}
        try:
            stored = self.tools.store_recommendation(recommendation)
        except ApiError as exc:
            return _stop(f"the recommendation could not be stored: {exc.detail}", error=_problem(exc))
        return {**done, "recommendation": {**recommendation, **stored}, "status": "ACTING"}, "passed", {}

    # ------------------------------------------------------------ approval, act, evaluate
    def approval(self, s: CycleState) -> dict[str, Any]:
        """Pauses until the backend passes on the operator's answer; no pause when every zone involved may act alone."""
        acted = {a["zone_id"] for a in s["decision"]["actions"]}
        alone = s["request"]["autonomy_mode"] == "AUTO_WITHIN_LIMITS" and all(
            z["autonomy_mode"] == "AUTO_WITHIN_LIMITS" for z in s["agent_policy"]["zones"] if z["zone_id"] in acted)
        if alone:
            return {}
        answer = interrupt({"waiting_for": "APPROVAL"})
        recommendation = {**s["recommendation"], "status": answer["decision"]}
        if answer["decision"] == "APPROVED":
            return {"recommendation": recommendation}
        reason = "the operator rejected the recommendation" if answer["decision"] == "REJECTED" else "the recommendation expired"
        return {"recommendation": recommendation, "status": "NO_ACTION", "no_action_reason": reason}

    def act(self, s: CycleState) -> Result:
        """Asks the backend to apply the recommendation; it checks the safety policy again and may refuse."""
        try:
            result = self.tools.request_action(s["recommendation"]["id"], s["cycle_id"])
        except ApiError as exc:
            return _stop(f"the action could not be requested: {exc.detail}", error=_problem(exc))
        recommendation = {**s["recommendation"], "status": result["status"]}
        if result["status"] == "BLOCKED":
            return ({"action": result, "recommendation": recommendation, "status": "NO_ACTION",
                     "no_action_reason": f"blocked by the safety policy: {', '.join(result['blocked_reasons'])}"},
                    f"blocked: {', '.join(result['blocked_reasons'])}", {})
        return ({"action": result, "recommendation": recommendation, "status": "EVALUATING"},
                f"applied to {result['target']}: {describe(s['decision']['actions'])}", {})

    def evaluate(self, s: CycleState) -> Result:
        """Predicted against realised saving. A replayed moment is evaluated at once, a live one after its window."""
        if not s["replay"]:
            interrupt({"waiting_for": "OUTCOME", "resume_after": shift(s["at"], WINDOWS[scope_of(s["request"])])})
        actions, building, scope = s["decision"]["actions"], s["request"]["building_id"], scope_of(s["request"])
        try:
            if scope == LIGHTING:
                effect = scopes.realised_lighting(self.tools, building, s["at"], [c["zone_id"] for c in s["catalogue"]], actions)
            else:
                effect = (scopes.realised_schedule if scope == SCHEDULE else realised)(self.tools, building, s["at"], actions)
        except ApiError as exc:
            return {"status": "COMPLETED"}, f"the outcome could not be evaluated: {exc.detail}", {"error": _problem(exc)}
        if effect is None:
            return {"status": "COMPLETED"}, "the outcome could not be evaluated: almost no energy is used in this window", {}
        threshold = s["agent_policy"]["unnecessary_action_threshold_pct"]
        outcome = {"action_id": s["action"]["action_id"], "predicted_saving_pct": s["decision"]["expected_saving_pct"],
                   "realised_saving_pct": effect["saving_pct"], "comfort_violation_zone_h": effect["added_violation_zone_h"],
                   "unnecessary": effect["saving_pct"] < threshold, "evaluated_with": "DATA_DRIVEN_TWIN", "evaluated_at": now_iso()}
        update: dict[str, Any] = {"status": "COMPLETED", "outcome": outcome}
        if scope == LIGHTING:
            outcome["evaluated_with"] = "MEASURED"          # the lighting power and occupancy are; that the lights went off is assumed
        how = "measured lighting while empty" if scope == LIGHTING else f"simulated over {effect['hours']} h"
        summary = (f"expected {outcome['predicted_saving_pct']:.1f}%, {how} {outcome['realised_saving_pct']:.1f}%, "
                   f"added comfort violations {outcome['comfort_violation_zone_h']:g} zone-hours")
        try:
            self.tools.store_outcome(outcome)
        except ApiError as exc:
            return update, f"{summary}; not stored: {exc.detail}", {"error": _problem(exc)}
        return update, summary, {}


def realised(tools: Tools, building_id: str, at: str, actions: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The energy the actions save over the 24 h from their start (so energy made up later counts), as a share of the
    energy of the decision's 4-hour window, the unit of the expected saving. Over the window alone when the twin cannot
    simulate 24 h from there. None when the window uses next to no energy."""
    candidate = [{"candidate_id": "done", "actions": actions}]
    window = tools.simulate(building_id, at, cat.WINDOW_MIN, candidate)["results"][0]
    if window["delta"]["energy_pct"] is None:
        return None
    result, hours = window, cat.WINDOW_MIN // 60
    try:
        result, hours = tools.simulate(building_id, at, DAY_MIN, candidate)["results"][0], 24
    except ApiError as exc:
        if exc.code == "DEPENDENCY_UNAVAILABLE":
            raise
    saved = result["baseline"]["energy_kwh"] - result["result"]["energy_kwh"]
    return {"saving_pct": round(100 * saved / window["baseline"]["energy_kwh"], 2) + 0.0, "hours": hours,
            "added_violation_zone_h": result["comfort"].get("added_violation_zone_h", 0.0)}

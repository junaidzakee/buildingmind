"""Real PostgreSQL with all migrations, connected as the least-privilege bm_agent login, and stand-ins for the other
modules and for the language model. All values are made up for these tests; no test calls a real one."""

from __future__ import annotations

import itertools
import uuid
import warnings
from pathlib import Path

import psycopg
import pytest

from agentic.tools.llm import LlmUnavailable, Plan
from bm_common.problems import ApiError

REPO = Path(__file__).resolve().parents[2]
MIGRATIONS = sorted((REPO / "infrastructure" / "database" / "migrations").glob("V*.sql"), key=lambda p: int(p.name[1:].split("__")[0]))
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from testcontainers.postgres import PostgresContainer

ZONES = {"z-a": 4.0, "z-b": 1.0}        # kWh of each zone per 4 hours
AT = "2020-11-24T10:00:00Z"
W = {"alpha": 0.6, "beta": 0.3, "gamma": 0.1}


@pytest.fixture(scope="session")
def pg():
    with PostgresContainer("postgres:16.16-alpine", username="postgres", password="postgres", dbname="buildingmind") as c:
        admin = psycopg.connect(host=c.get_container_host_ip(), port=c.get_exposed_port(5432), user="postgres",
                                password="postgres", dbname="buildingmind", autocommit=True)
        admin.execute("CREATE ROLE bm_agent LOGIN PASSWORD 'agent-test'")
        for m in MIGRATIONS:
            admin.execute(m.read_text())
        yield {"BM_DB_HOST": c.get_container_host_ip(), "BM_DB_PORT": str(c.get_exposed_port(5432)), "admin": admin}
        admin.close()


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "BM_LLM_PROVIDER", "BM_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture()
def env(pg, monkeypatch):
    from bm_common.settings import get_settings
    for k, v in {**{k: v for k, v in pg.items() if k != "admin"}, "BM_DB_USER": "bm_agent", "BM_DB_PASSWORD": "agent-test",
                 "BM_AUTH_ENABLED": "false"}.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    pg["admin"].execute("TRUNCATE agent_graph.cycle")
    yield pg["admin"]
    get_settings.cache_clear()


class FakeTools:
    """A building whose zones use ZONES[z] kWh per 4 h; keeping the fraction v of a zone's HVAC for an hour saves
    (1 - v) x a quarter of that. Records every call by name."""

    def __init__(self):
        self.calls: list[str] = []
        self.down: dict[str, ApiError] = {}         # tool name -> error it raises
        self.stored_cycles: list[dict] = []
        self.recommendations: list[dict] = []
        self.outcomes: list[dict] = []
        self.presence = {"z-a": False, "z-b": True}
        self.hvac_kw = 1.4
        self.events: list[dict] = []
        self.blocked: list[str] = []
        self.added = 0.0
        self.uncomfortable: set[str] = set()        # zones where acting adds violations
        self.rebound = 0.0                          # share of the saving used again later in the day
        self.incomplete_days: set[str] = set()
        self.no_setpoints = False
        self.valves: dict[str, float] = {}
        self.lights: dict[str, float] = {}          # kW, only in buildings that measure it
        self.enters: dict[str, str] = {}            # zone -> time from which somebody is there
        self.tariff = {"price_per_kwh": 0.2, "currency": "CHF", "category": "H4-standard", "source": "elcom", "year": 2020}
        self.agent_policy = {"building_id": "b-x", "kill_switch": False, "unnecessary_action_threshold_pct": 2.0, "zones": [
            {"zone_id": z, "autonomy_mode": "RECOMMEND", "allowed_actions": ["HVAC_REDUCE", "SET_SETPOINT", "NO_ACTION"],
             "hard_t_min_degc": 18.0, "hard_t_max_degc": 28.0, "max_actions_per_hour": 2} for z in ZONES]}

    def _called(self, name):
        self.calls.append(name)
        if name in self.down:
            raise self.down[name]

    def policy(self, building_id):
        self._called("policy")
        return self.agent_policy

    def building_state(self, building_id, at):
        self._called("building_state")
        return {"building_id": building_id, "at": at or AT, "freshness_s": 0 if at else 10**8, "weather": {"outdoor_temperature_degc": 3.3},
                "building": {"electric_power_kw": 0.29, "electric_power_gross_kw": 0.34, "heating_power_kw": self.hvac_kw, "cooling_power_kw": 0.0},
                "zones": [{"zone_id": z, "air_temperature_degc": 21.8, "setpoint_degc": 22.5, "hvac_mode": "HEATING", "valve_position": self.valves.get(z, 0.7),
                           "occupancy": {"count": None, "presence": p or (at or AT) >= self.enters.get(z, "9"), "source": "MEASURED_PRESENCE"},
                           **({"equipment": {"lighting_power_kw": self.lights[z]}} if z in self.lights else {})} for z, p in self.presence.items()]}

    def price(self, building_id, at):
        return self.tariff

    def forecast(self, building_id, target, issue_time, horizons):
        self._called("forecast")
        return {"forecasts": [{"horizon_min": h, "target_time": issue_time, "value": 0.3, "lower": 0.2, "upper": 0.4} for h in horizons]}

    def occupancy(self, building_id, zones, issue_time, horizons):
        self._called("occupancy")
        return {"predictions": [{"zone_id": z, "current": {"presence": self.presence[z], "count": None}, "forecast": [
            {"horizon_min": h, "presence_prob": 0.9 if self.presence[z] else 0.1} for h in horizons]} for z in zones]}

    def comfort_limits(self, zone_id, time):
        self._called("comfort_limits")
        return {"zone_id": zone_id, "t_min_degc": 20.0, "t_max_degc": 26.0, "hard_t_min_degc": 18.0, "hard_t_max_degc": 28.0,
                "strictness": "OCCUPIED_LOW", "basis": "x"}

    def anomalies(self, building_id, since):
        self._called("anomalies")
        return self.events

    def anomaly(self, anomaly_id):
        self._called("anomaly")
        return {"id": anomaly_id, "zone_id": "z-a", "anomaly_type": "EMPTY_ROOM_LOAD", "severity": "HIGH", "started_at": "2020-11-24T09:50:00Z"}

    # -------------------------------------------------------- twin and optimiser
    @staticmethod
    def kept(a):
        return {"NO_ACTION": 1.0, "HVAC_OFF": 0.0, "SET_SETPOINT": 0.8}.get(a["action_type"], a.get("value"))

    def simulate(self, building_id, start, horizon_min, candidates, store=True):
        self._called("simulate")
        if start.startswith(tuple(self.incomplete_days)):
            raise ApiError("OUT_OF_DISTRIBUTION", "insufficient measured history at this start")
        base, out = sum(ZONES.values()) * horizon_min / 240, []
        for c in candidates:
            if any(a["zone_id"] not in ZONES for a in c["actions"]):
                raise ApiError("VALIDATION_FAILED", "zone not in the pairing's scope")
            if self.no_setpoints and any(a["action_type"] == "SET_SETPOINT" for a in c["actions"]):     # as SolAce's twin
                raise ApiError("CAPABILITY_MISSING", "Scenario request needs a capability the twin does not have")
            saved = sum(ZONES[a["zone_id"]] * 0.25 * (1 - self.kept(a)) for a in c["actions"])
            saved *= 1 - self.rebound if horizon_min > 240 else 1
            added = self.added + 0.25 * sum(a["zone_id"] in self.uncomfortable for a in c["actions"])
            out.append({"scenario_id": str(uuid.uuid4()) if store else None, "candidate_id": c["candidate_id"], "actions": c["actions"],
                        "baseline": {"energy_kwh": base, "peak_kw": 2.0, "comfort_violation_zone_h": 1.0},
                        "result": {"energy_kwh": base - saved, "peak_kw": 2.0 if not saved else 1.5, "comfort_violation_zone_h": 1.0 + added},
                        "delta": {"energy_kwh": -saved, "energy_pct": round(-100 * saved / base, 2)},
                        "zones": [{"zone_id": z, "max_abs_pmv": 0.3} for z in ZONES], "in_distribution": True,
                        "comfort": {"assessment": "ACCEPTABLE", "added_violation_zone_h": added}})
        return {"baseline": out[0]["baseline"], "results": out}

    def optimise(self, body):
        """Tries every combination; J = alpha x energy ratio, so more reduction is always better."""
        self._called("optimise")
        self.last_optimise = body
        variables = body["decision_variables"]
        steps = [[v["min"] + i * v["step"] for i in range(round((v["max"] - v["min"]) / v["step"]) + 1)] if v["step"] else [1.0] for v in variables]
        if len(variables) > 6:          # a schedule: too many combinations to try, and more reduction is always better
            steps = [[s[0]] for s in steps]
        every = [{"candidate_id": f"opt-{i}", "actions": [{"zone_id": v["zone_id"], "action_type": v["action_type"], "value": round(x, 4), "duration_min": v["duration_min"],
                                                                **({"start_offset_min": v["start_offset_min"]} if v.get("start_offset_min") else {})}
                                                          for v, x in zip(variables, xs) if x < 1]} for i, xs in enumerate(itertools.product(*steps))]
        rows = []
        for c in [*body["seed_candidates"], *every]:
            saved = 100 * sum(ZONES[a["zone_id"]] * 0.25 * (1 - self.kept(a)) for a in c["actions"]) / sum(ZONES.values())
            bad = any(a["zone_id"] in self.uncomfortable for a in c["actions"])
            rows.append({**c, "objective": round(body["weights"]["alpha"] * (1 - saved / 100), 6), "feasible": not bad, "expected_saving_pct": round(saved, 2),
                         **({"reasons": ["could get too cold"]} if bad else {})})
        rows.sort(key=lambda r: (not r["feasible"], r["objective"], len(r["actions"])))
        best = {**rows[0], "components": {}, "scenario_id": str(uuid.uuid4()), "expected_comfort": {"max_abs_pmv": 0.3, "violation_zone_h": 0.0}}
        return {"run_id": str(uuid.uuid4()), "best": best, "ranked": [{k: v for k, v in r.items() if k != "actions"} for r in rows],
                "evaluations": len(rows), "no_action_objective": body["weights"]["alpha"], "solver_seconds": 0.0}

    # -------------------------------------------------------- backend
    def outcome_statistics(self, building_id):
        self._called("outcome_statistics")
        return [{"zone_id": "z-a", "action_type": "HVAC_REDUCE", "actions": 3, "mean_realised_saving_pct": 8.0, "unnecessary": 0}]

    def store_cycle(self, cycle):
        self._called("store_cycle")
        self.stored_cycles.append(cycle)

    def store_recommendation(self, recommendation):
        self._called("store_recommendation")
        self.recommendations.append(recommendation)
        return {**recommendation, "status": "PENDING", "expires_at": "2099-01-01T00:00:00Z"}

    def request_action(self, recommendation_id, cycle_id):
        self._called("request_action")
        return {"action_id": None if self.blocked else str(uuid.uuid4()), "status": "BLOCKED" if self.blocked else "APPLIED", "target": "SIMULATION",
                "applied_at": None, "revert_at": None, "blocked_reasons": self.blocked}

    def store_outcome(self, outcome):
        self._called("store_outcome")
        self.outcomes.append(outcome)


class FakeLlm:
    """Stands in for agentic.tools.llm.Llm with a fixed answer."""

    def __init__(self, *candidates, fail: str | None = None):
        self.candidates = candidates or ([("z-a", "HVAC_REDUCE", 0.6, 60)],)
        self.fail, self.seen = fail, []

    def problem(self):
        return self.fail

    usage = {"model": "stand-in", "input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 0, "stop_reason": "end_turn"}

    def plan(self, data):
        self.seen.append(data)
        if self.fail:
            raise LlmUnavailable(self.fail)
        return Plan.model_validate({"assessment": "Zone z-a is empty.", "candidates": [
            {"reason": "x", "actions": [dict(zip(("zone_id", "action_type", "value", "duration_min"), a)) for a in c]} for c in self.candidates]}), dict(self.usage)

    def explain(self, data):
        self.seen.append(data)
        return "Zone z-a is empty, so its heating can be reduced.", dict(self.usage)


@pytest.fixture()
def tools():
    return FakeTools()


def request(**changes):
    return {"building_id": "b-x", "trigger": {"type": "OPERATOR", "ref": None}, "policy": "AGENTIC", "autonomy_mode": "RECOMMEND",
            "weights": W, "simulation_time": AT, **changes}

"""Real PostgreSQL with all migrations, connected as the least-privilege bm_optimization login, and a small stand-in for
the digital twin and S2 whose best answer is known (all values made up for these tests)."""

from __future__ import annotations

import uuid
import warnings
from pathlib import Path

import psycopg
import pytest

from bm_common.problems import ApiError

REPO = Path(__file__).resolve().parents[3]
MIGRATIONS = sorted((REPO / "infrastructure" / "database" / "migrations").glob("V*.sql"),
                    key=lambda p: int(p.name[1:].split("__")[0]))
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from testcontainers.postgres import PostgresContainer

ZONES = {"z-a": 4.0, "z-b": 1.0}            # kWh of each zone over the horizon


@pytest.fixture(scope="session")
def pg():
    with PostgresContainer("postgres:16.16-alpine", username="postgres", password="postgres", dbname="buildingmind") as c:
        admin = psycopg.connect(host=c.get_container_host_ip(), port=c.get_exposed_port(5432), user="postgres",
                                password="postgres", dbname="buildingmind", autocommit=True)
        admin.execute("CREATE ROLE bm_optimization LOGIN PASSWORD 'opt-test'")
        for m in MIGRATIONS:
            admin.execute(m.read_text())
        admin.execute("INSERT INTO core.building (id, name, timezone) VALUES ('b-x', 'X', 'UTC')")
        for z in ZONES:
            admin.execute("INSERT INTO core.zone (id, building_id, code) VALUES (%s, 'b-x', %s)", (z, z))
        yield {"BM_DB_HOST": c.get_container_host_ip(), "BM_DB_PORT": str(c.get_exposed_port(5432)), "admin": admin}
        admin.close()


@pytest.fixture()
def env(pg, monkeypatch):
    from bm_common.settings import get_settings
    for k, v in {**{k: v for k, v in pg.items() if k != "admin"}, "BM_DB_USER": "bm_optimization",
                 "BM_DB_PASSWORD": "opt-test", "BM_AUTH_ENABLED": "false"}.items():
        monkeypatch.setenv(k, v)
    for k in ("BM_TWIN_URL", "BM_OCCUPANCY_URL", "BM_CLIENT_ID", "BM_CLIENT_SECRET"):
        monkeypatch.delenv(k, raising=False)
    get_settings.cache_clear()
    yield pg["admin"]
    get_settings.cache_clear()


class FakeTwin:
    """Each zone uses ZONES[z] kWh; keeping the fraction v of its HVAC saves (1 - v) of a quarter of it and warms the
    room by warm[z] x (1 - v). Zones start at 23 degC."""

    def __init__(self):
        self.calls: list[int] = []
        self.warm = {"z-a": 0.02, "z-b": 0.02}
        self.added = {}                         # zone -> added violation hours when acted on
        self.limit = {"t_min_degc": 20.0, "t_max_degc": 26.0, "hard_t_min_degc": 18.0, "hard_t_max_degc": 28.0}
        self.in_distribution = True
        self.accumulate = False
        self.energy = True

    def comfort_limits(self, zone_id, time, people=None):
        self.people = people
        if zone_id not in ZONES:
            raise ApiError("NOT_FOUND", f"Zone '{zone_id}' not found")
        return self.limit

    def simulate(self, building_id, start, horizon_min, candidates, store=False):
        self.calls.append(len(candidates))
        base, results = sum(ZONES.values()), []
        for c in candidates:
            energy, added, zones = base, 0.0, []
            for a in c["actions"]:
                if a["zone_id"] not in ZONES:
                    raise ApiError("VALIDATION_FAILED", "Scenario request does not match the pairing",
                                   errors=[{"field": "x", "message": "zone not in the pairing's scope"}])
                kept = {"NO_ACTION": 1.0, "HVAC_OFF": 0.0}.get(a["action_type"], a.get("value"))
                energy -= ZONES[a["zone_id"]] * 0.25 * (1 - kept)
                rise = self.warm[a["zone_id"]] * (1 - kept)
                hours = self.added.get(a["zone_id"], 0.0) if kept < 1 else 0.0
                added += hours
                zones.append({"zone_id": a["zone_id"], "max_abs_pmv": 0.2, "min_temp_degc": 23.0, "max_temp_degc": 23.0 + rise,
                              "baseline_min_temp_degc": 23.0, "baseline_max_temp_degc": 23.0, "final_temp_delta_degc": 0.0,
                              "comfort_violation_h": hours, "baseline_comfort_violation_h": 0.0})
            if self.accumulate:             # several windows of a zone warm it together
                rise = {z: sum(x["max_temp_degc"] - 23.0 for x in zones if x["zone_id"] == z) for z in ZONES}
                zones = [{**z, "max_temp_degc": 23.0 + rise[z["zone_id"]]} for z in {z["zone_id"]: z for z in zones}.values()]
            kpi = {"peak_kw": 1.0, "comfort_violation_zone_h": 0.0}
            results.append({"scenario_id": str(uuid.uuid4()) if store else None, "candidate_id": c["candidate_id"], "actions": c["actions"],
                            "baseline": {**kpi, "energy_kwh": base if self.energy else None},
                            "result": {**kpi, "energy_kwh": energy if self.energy else None, "comfort_violation_zone_h": added},
                            "delta": {"energy_kwh": energy - base, "energy_pct": round(100 * (energy - base) / base, 2)},
                            "zones": zones, "in_distribution": self.in_distribution,
                            "comfort": {"assessment": "WORSE" if added else "ACCEPTABLE", "added_violation_zone_h": added}})
        return {"baseline": results[0]["baseline"], "results": results}


@pytest.fixture()
def twin(env, monkeypatch):
    from optimization import clients
    fake = FakeTwin()
    monkeypatch.setattr(clients, "simulate", fake.simulate)
    monkeypatch.setattr(clients, "comfort_limits", fake.comfort_limits)
    return fake



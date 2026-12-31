#!/usr/bin/env python3
"""Compares the rule, the optimiser and the agent on the running local stack, and shows finished comparisons.

    python3 tests/e2e/compare-policies.py run b-solace 2020-08-17 2020-08-24 RULE_BASED OPTIMISATION
    python3 tests/e2e/compare-policies.py run b-solace 2020-08-17 2020-08-18 RULE_BASED OPTIMISATION AGENTIC   # needs a key; up to 21 calls to the language model a day
    python3 tests/e2e/compare-policies.py table

A week takes about five minutes without a language model. All numbers are simulations with the digital twin. The table adds up
the finished comparisons of each building and policy; a period that was run twice counts once (the newest), and a day that
is also part of a longer finished period counts with that. Every language model has its own AGENTIC row.
Only results of the current scoring count (docs/research/S5_AGENTIC_AI.md, "Scoring 2").
Reads BM_DEV_USER_PASSWORD from .env; prints no secret.
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "http://localhost:8080/api/v1"
TOKEN = "http://localhost:8081/realms/buildingmind/protocol/openid-connect/token"
CLIENT = "buildingmind-dev-cli"
env = dict(line.split("=", 1) for line in Path(__file__).resolve().parents[2].joinpath(".env").read_text().splitlines()
           if "=" in line and not line.startswith("#"))

def token(user):
    form = urllib.parse.urlencode({"grant_type": "password", "client_id": CLIENT, "username": user,
                                   "password": env["BM_DEV_USER_PASSWORD"].strip()}).encode()
    return json.load(urllib.request.urlopen(TOKEN, form, timeout=20))["access_token"]


def call(method, path, user_token, body=None):
    request = urllib.request.Request(API + path, None if body is None else json.dumps(body).encode(), method=method,
                                     headers={"Authorization": f"Bearer {user_token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=150) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def run(building, start, end, *policies):
    status, e = call("POST", "/experiments", token("researcher"), {
        "name": f"{building} {start} to {end}", "building_id": building, "environment": "DATA_DRIVEN_TWIN",
        "period": {"start": f"{start}T00:00:00Z", "end": f"{end}T00:00:00Z"}, "policies": list(policies) or ["RULE_BASED", "OPTIMISATION"],
        "weight_sets": [{"alpha": 0.6, "beta": 0.3, "gamma": 0.1}]})
    if status != 202:
        sys.exit(f"Refused ({status}): {e.get('detail')} {e.get('errors') or ''}")
    while e["status"] in ("QUEUED", "RUNNING"):
        time.sleep(5)
        e = call("GET", f"/experiments/{e['id']}", token("viewer"))[1]
    if e["status"] != "SUCCEEDED":
        sys.exit(f"The comparison ended as {e['status']}: {call('GET', '/jobs/' + e['job_id'], token('viewer'))[1].get('error')}")
    show([e])


def table():
    show(call("GET", "/experiments", token("viewer"))[1]["experiments"])


SCORING = 2


def once(rows):
    """{period: value} without the periods that lie inside a longer one of the same row."""
    return [v for (a, b), v in rows.items() if not any((c, d) != (a, b) and c <= a and b <= d for c, d in rows)]


def heat_price(experiments):
    """{(building, period): money per kWh of heat}, from the results that have a cost. It is the same for every policy of a period
    within one year, so it also gives the cost of results stored before costs were."""
    out = {}
    for e in experiments:
        r = e.get("result") or {}
        base = r.get("baseline") or {}
        if base.get("cost") is not None and base.get("energy_kwh") and r["period"]["start"][:4] == r["period"]["end"][:4]:
            out[e["building_id"], r["period"]["start"][:4]] = base["cost"] / base["energy_kwh"], r["currency"], r["cost_basis"]
    return out


def show(experiments):
    prices, used = heat_price(experiments), {}
    table = {}                                  # (building, policy, model) -> {(start, end): (result, metrics)}
    for e in experiments:                       # newest first
        result = e.get("result") or {}
        if result.get("scoring", 1) != SCORING:
            continue
        for m in result.get("metrics", []):
            if m["weights"] == {"alpha": 0.6, "beta": 0.3, "gamma": 0.1}:
                period = result["period"]["start"], result["period"]["end"]
                for row in ((e["building_id"], "NO ACTION", ""), (e["building_id"], m["policy"], m.get("llm_model") or "")):
                    table.setdefault(row, {}).setdefault(period, (result, m))
    print(f"{'building':10} {'policy':13} {'days':>4} {'energy kWh':>11} {'saving %':>9} {'added viol. zone-h':>19} {'peak kW':>8} "
          f"{'saved CHF':>10} {'actions':>8} {'unnecessary':>12} {'accuracy %':>11} {'response s':>11}")
    for building in sorted({k[0] for k in table}):
        spans = set()
        for policy in ("NO ACTION", "RULE_BASED", "OPTIMISATION", "AGENTIC"):
            found = sorted(k for k in table if k[:2] == (building, policy))
            if not found:
                print(f"{building:10} {policy:13} not run")
            for key in found:
                rows = once(table[key])
                days = sum(r["days_used"] for r, _ in rows)
                spans.add(days)
                if policy == "NO ACTION":       # the same periods without actions
                    b = [r["baseline"] for r, _ in rows]
                    print(f"{building:10} {policy:13} {days:4} {sum(x['energy_kwh'] for x in b):11.1f} {0:9.1f} {0:19.2f} {max(x['peak_demand_kw'] for x in b):8.2f} {'0.00':>10}")
                    continue
                m, n = [x for _, x in rows], sum(x["cycles"] for _, x in rows)
                base, energy = sum(r["baseline"]["energy_kwh"] for r, _ in rows), sum(x["energy_kwh"] for x in m)
                parts = [((r["baseline"]["energy_kwh"] - x["energy_kwh"]), prices.get((building, r["period"]["start"][:4]))) for r, x in rows]
                money = f"{sum(k * p[0] for k, p in parts):.2f}" if all(p for _, p in parts) else "-"
                used.update({(building, p[2]): p[1] for _, p in parts if p})
                mean = lambda k: sum(x[k] * x["cycles"] for x in m) / n
                print(f"{building:10} {policy:13} {days:4} {energy:11.1f} {100 * (1 - energy / base):9.1f} "
                      f"{sum(x['added_comfort_violation_zone_h'] for x in m):19.2f} {max(x['peak_demand_kw'] for x in m):8.2f} {money:>10} {sum(x['actions'] for x in m):8} "
                      f"{sum(x['unnecessary_actions'] for x in m):12} {mean('decision_accuracy_pct'):11.1f} {mean('mean_response_time_s'):11.2f}"
                      f"{'  ' + key[2] if key[2] else ''}")
        if len(spans) > 1:
            print(f"{building:10} The rows cover different days, so do not compare them with each other. 'run' shows one period for all its policies.")
    print("Simulated with the digital twin; no building was controlled.")
    for (building, basis) in sorted(used):
        print(f"Cost, {building}: {basis}")


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "run":
        run(*sys.argv[2:])
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        sys.exit(__doc__)

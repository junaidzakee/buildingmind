#!/usr/bin/env python3
"""Checks the digital twin on the running local stack, end to end and as real users: the building state, the
project's what-if questions (cooling setpoint 23 or 24 degC, HVAC reduced for 30 minutes) with energy and comfort,
a small and a large batch, and the refusals.

    python3 tests/e2e/check-digital-twin.py                                      # the DFAB unit, 2020-07-15 08:00
    python3 tests/e2e/check-digital-twin.py b-dfab z-dfab-474 2020-07-15T08:00:00Z

Scenario dates must lie in the training period (NEST: July 2019 to June 2021). Results are simulations; they stay
stored. Reads BM_DEV_USER_PASSWORD from .env; prints no secret.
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
failures = 0


def check(name, ok, seen=""):
    global failures
    failures += not ok
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}{'' if ok else f': {seen}'}")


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


def main(building="b-dfab", zone="z-dfab-474", start="2020-07-15T08:00:00Z"):
    viewer, researcher = token("viewer"), token("researcher")

    print("Building state")
    status, state = call("GET", "/twin/state?" + urllib.parse.urlencode({"building_id": building, "at": start}), viewer)
    check(f"a viewer reads the state of {building} at {start}", status == 200, (status, state.get("detail")))
    for z in state.get("zones", []):
        print(f"        {z['zone_id']}: {z['air_temperature_degc']} degC, setpoint {z['setpoint_degc']}, HVAC {z['hvac_mode']}")

    print("What if?")
    def act(kind, value, minutes):
        return [{"zone_id": zone, "action_type": kind, "duration_min": minutes, **({} if value is None else {"value": value})}]
    questions = {"setpoint-23": ("setpoint 23 degC for 60 min", act("SET_SETPOINT", 23.0, 60)),
                 "setpoint-24": ("setpoint 24 degC for 60 min", act("SET_SETPOINT", 24.0, 60)),
                 "reduce-30min": ("HVAC halved for 30 min", act("HVAC_REDUCE", 0.5, 30)),
                 "off-30min": ("HVAC off for 30 min", act("HVAC_OFF", None, 30)),
                 "nothing": ("no change", [])}
    common = {"building_id": building, "start": start, "horizon_min": 120}
    batch = {**common, "candidates": [{"candidate_id": k, "actions": a} for k, (_, a) in questions.items()]}
    check("a viewer may not simulate", call("POST", "/twin/scenarios/batch", viewer, batch)[0] == 403)
    status, answer = call("POST", "/twin/scenarios/batch", researcher, batch)
    check("a researcher gets an answer to every question", status == 200 and len(answer.get("results", [])) == len(questions),
          (status, answer.get("detail"), answer.get("errors")))
    results = {r["candidate_id"]: r for r in answer.get("results", [])}
    for k, r in results.items():
        d, pct = r["delta"]["energy_kwh"], r["delta"]["energy_pct"]
        energy = "energy unknown (no meter)" if d is None else f"energy {d:+.3f} kWh ({'-' if pct is None else f'{pct:+.1f} %'})"
        seen = "" if r["in_distribution"] else "   [outside the training range]"
        warm = next((z["final_temp_delta_degc"] for z in r["zones"] if z["zone_id"] == zone), 0)
        print(f"        {questions[k][0]:28} {energy}, zone {warm:+.2f} K, comfort {r['comfort']['assessment']}{seen}")
    if "nothing" in results:
        check("changing nothing changes nothing", results["nothing"]["delta"]["energy_kwh"] in (0, None))
        check("every answer starts from the same baseline", len({json.dumps(r["baseline"]) for r in results.values()}) == 1)
        one = results["reduce-30min"]
        status, stored = call("GET", f"/twin/scenarios/{one['scenario_id']}", viewer)
        check("a viewer reads a stored answer back unchanged", status == 200 and stored == one, status)
        status, single = call("POST", "/twin/scenarios", researcher, {**common, "actions": questions["reduce-30min"][1],
                                                                     "include_trajectories": True})
        check("asked alone, the same question changes energy by the same amount",
              status == 200 and single["delta"]["energy_kwh"] == one["delta"]["energy_kwh"], (status, single.get("detail")))
        steps = {len(z["trajectory"]["result_temperature_degc"]) for z in single.get("zones", []) if z.get("trajectory")}
        check("and shows the 8 quarter-hours of its course", steps == {8}, steps)

    print("Large batch, in the background")
    many = {**common, "candidates": [{"candidate_id": f"c{i}", "actions": act("HVAC_REDUCE", round(i / 201, 4), 30)} for i in range(201)]}
    status, job = call("POST", "/twin/scenarios/batch", researcher, many)
    check("201 candidates become a job", status == 202, (status, job.get("detail")))
    deadline = time.time() + 90
    while status == 202 and time.time() < deadline:
        job = call("GET", f"/jobs/{job['job_id']}", researcher)[1]
        if job["status"] in ("SUCCEEDED", "FAILED"):
            break
        time.sleep(1)
    check("the job finishes with 201 answers", job.get("status") == "SUCCEEDED" and len(job["result"]["results"]) == 201,
          (job.get("status"), job.get("error")))

    print("Refusals")
    for name, body, want in (
            ("a date in the locked test year", {**common, "start": "2022-09-01T08:00:00Z", "actions": []}, 400),
            ("a setpoint of 60 degC", {**common, "actions": act("SET_SETPOINT", 60.0, 60)}, 400),
            ("a setpoint where it cannot be modelled (SolAce)",
             {"building_id": "b-solace", "start": "2020-07-15T08:00:00Z", "horizon_min": 120, "actions": [
                 {"zone_id": "z-solace-living", "action_type": "SET_SETPOINT", "value": 24.0, "duration_min": 60}]}, 422),
            ("a building without a twin (ROBOD)", {**common, "building_id": "b-robod", "actions": []}, 409),
            ("an unknown building", {**common, "building_id": "b-none", "actions": []}, 404)):
        status, problem = call("POST", "/twin/scenarios", researcher, body)
        check(f"{name}: {want}", status == want, (status, problem.get("detail"), problem.get("errors")))
    print(f"{failures} failures")
    return failures


if __name__ == "__main__":
    sys.exit(1 if main(*sys.argv[1:4]) else 0)

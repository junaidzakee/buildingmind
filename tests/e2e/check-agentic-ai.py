#!/usr/bin/env python3
"""Checks the decision agent on the running local stack, end to end and as real users: a cycle is started, recommends an
action, waits for the operator, is applied in simulation and evaluated; a second one is rejected; the kill switch stops it.

    python3 tests/e2e/check-agentic-ai.py                                        # SolAce, 2020-07-06 10:00, without Claude
    python3 tests/e2e/check-agentic-ai.py b-dfab 2020-07-06T10:00:00Z AGENTIC    # with Claude (needs the key; billed)

Dates must lie in the digital twin's training period (July 2019 to June 2021). Actions are simulated: no building is
controlled. The cycles stay stored. Reads BM_DEV_USER_PASSWORD from .env; prints no secret.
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


def wait_for(cycle, user_token, *states):
    for _ in range(180):
        status, c = call("GET", f"/agent/cycles/{cycle}", user_token)
        if status == 200 and c["status"] in states:
            return c
        time.sleep(1)
    return c


def main(building="b-solace", at="2020-07-06T10:00:00Z", policy="OPTIMISATION"):
    viewer, operator, admin = token("viewer"), token("operator"), token("admin")
    ended = ("COMPLETED", "FELL_BACK", "NO_ACTION", "FAILED")
    request = {"building_id": building, "policy": policy, "simulation_time": at}
    before = call("GET", f"/agent/policy?building_id={building}", viewer)[1]

    print("Recommendation")
    check("a viewer may not start a cycle", call("POST", "/agent/cycles", viewer, request)[0] == 403)
    status, answer = call("POST", "/agent/cycles", operator, request)
    check(f"an operator starts a cycle for {building} at {at}", status == 202, (status, answer))
    if status != 202:
        return
    c = wait_for(answer["cycle_id"], viewer, "AWAITING_APPROVAL", *ended)
    for s in c["steps"]:
        print(f"        {s['node']}: {s['summary']}")
    check("it recommends an action and waits for the operator", c["status"] == "AWAITING_APPROVAL", (c["status"], c.get("no_action_reason")))
    if c["status"] != "AWAITING_APPROVAL":
        return
    r = c["recommendation"]
    print(f"        {r['rationale']}")
    print(f"        expected saving {r['expected_saving_pct']} %")

    print("Approval, action, evaluation")
    status, _ = call("POST", f"/agent/recommendations/{r['id']}/decision", viewer, {"decision": "APPROVED"})
    check("a viewer may not approve", status == 403, status)
    status, answer = call("POST", f"/agent/recommendations/{r['id']}/decision", operator, {"decision": "APPROVED", "note": "live check"})
    check("the operator approves", status == 200, (status, answer))
    c = wait_for(c["cycle_id"], viewer, *ended)
    check("the action was applied and evaluated", c["status"] in ("COMPLETED", "FELL_BACK") and c.get("outcome"),
          (c["status"], c.get("no_action_reason"), c["steps"][-1:]))
    if c.get("outcome"):
        o = c["outcome"]
        print(f"        predicted {o['predicted_saving_pct']} %, realised {o['realised_saving_pct']} % (simulated), "
              f"comfort violations {o['comfort_violation_zone_h']} zone-h, unnecessary: {o['unnecessary']}")

    print("Limits")
    status, answer = call("POST", "/agent/cycles", operator, request)
    c = wait_for(answer.get("cycle_id", ""), viewer, "AWAITING_APPROVAL", *ended)
    if c.get("recommendation"):
        call("POST", f"/agent/recommendations/{c['recommendation']['id']}/decision", operator, {"decision": "APPROVED"})
        c = wait_for(c["cycle_id"], viewer, *ended)
        check("a second action while the first still runs is blocked", c["status"] == "NO_ACTION" and c["recommendation"]["status"] == "BLOCKED",
              (c["status"], c["recommendation"]["status"]))
        print(f"        {c['no_action_reason']}")
    try:
        check("only an admin sets the kill switch", call("PUT", "/agent/policy", operator, {"building_id": building, "kill_switch": True})[0] == 403)
        call("PUT", "/agent/policy", admin, {"building_id": building, "kill_switch": True})
        check("with the kill switch on, no cycle starts", call("POST", "/agent/cycles", operator, request)[0] == 409)
    finally:
        call("PUT", "/agent/policy", admin, before)


if __name__ == "__main__":
    main(*sys.argv[1:])
    print("All checks passed." if not failures else f"{failures} check(s) FAILED.")
    sys.exit(1 if failures else 0)

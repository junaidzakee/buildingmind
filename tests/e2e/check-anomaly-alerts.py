#!/usr/bin/env python3
"""Checks anomaly alerts on the running local stack, end to end and as real users: open the event stream, run a
detection through the backend, and compare the alerts that arrive with the anomalies that were stored.

    python3 tests/e2e/check-anomaly-alerts.py b-robod 2021-10-04T00:00:00Z 2021-10-11T00:00:00Z

The window is at most 7 days. Detected anomalies stay stored. Running the same window again must announce nothing
new. Reads BM_DEV_USER_PASSWORD from .env; prints no secret.
"""
import json
import sys
import threading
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
        with urllib.request.urlopen(request, timeout=90) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def main(building, start, end):
    viewer, researcher, operator = token("viewer"), token("researcher"), token("operator")
    status, ticket = call("POST", "/events/ticket", viewer)
    check("a viewer gets a ticket", status == 201, status)
    alerts, connected = [], threading.Event()

    def listen():
        url = f"{API}/events/stream?" + urllib.parse.urlencode({"ticket": ticket["ticket"], "building_id": building})
        with urllib.request.urlopen(url, timeout=60) as stream:
            for line in stream:
                connected.set()
                if line.startswith(b"data:"):
                    alerts.append(json.loads(line[5:]))

    threading.Thread(target=listen, daemon=True).start()
    check("the event stream opens", connected.wait(10))
    query = "/anomalies?" + urllib.parse.urlencode({"building_id": building, "since": start, "limit": 500})
    before = {e["id"] for e in call("GET", query, viewer)[1].get("events", [])}
    status, found = call("POST", "/anomalies/detect", researcher, {"building_id": building, "window": {"start": start, "end": end}})
    check("detection answers with the building's active model", status == 200, (status, found.get("detail")))
    events = {e["id"]: e for e in found.get("events", [])}
    new = events.keys() - before
    deadline = time.time() + 15
    while time.time() < deadline and len(alerts) < len(new):
        time.sleep(0.2)
    time.sleep(1)
    check(f"{len(new)} new of {len(events)} anomalies: each announced exactly once",
          sorted(a["data"]["anomaly_id"] for a in alerts) == sorted(new), len(alerts))
    check("every alert names S3 and its building", all(a["source"] == "/anomaly-detection" and a["data"]["building_id"] == building
                                                       for a in alerts))
    stored = {e["id"] for e in call("GET", query, viewer)[1].get("events", [])}
    check("the anomalies are listed for a viewer", events.keys() <= stored, len(stored))
    if events:
        one = next(iter(events))
        check("a viewer may not acknowledge", call("PATCH", f"/anomalies/{one}", viewer, {"status": "ACKNOWLEDGED"})[0] == 403)
        status, _ = call("PATCH", f"/anomalies/{one}", operator, {"status": "UNKNOWN"})
        check("an operator reaches S3, which refuses an unknown status", status == 400, status)
    for e in sorted(events.values(), key=lambda e: -(e["wasted_kwh"] or 0))[:3]:
        print(f"        {e['severity']:8} {e['anomaly_type']}: {e['explanation']['summary'][:170]}")
    print(f"{failures} failures")
    return failures


if __name__ == "__main__":
    sys.exit(1 if main(*sys.argv[1:4]) else 0)

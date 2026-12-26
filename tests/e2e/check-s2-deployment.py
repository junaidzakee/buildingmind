#!/usr/bin/env python3
"""End-to-end check of S2 behind the backend (docs/integration/S2_DEPLOYMENT.md). Standard library only.

    python3 tests/e2e/check-s2-deployment.py snapshot before.json    # what S1 and S3 answer now
    python3 tests/e2e/check-s2-deployment.py check before.json       # after the deployment

check: a normal user (viewer) asks the backend for occupancy, comfort forecast and comfort score of one ROBOD and
one SolAce zone; every answer must equal a direct call to S2 and come from the chosen models. Then S1 and S3 must
answer as in the snapshot. All times lie in the validation periods. Run it from the repository root; the
containers must be up. Tokens and passwords are never printed or put on a command line.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENV = dict(line.split("=", 1) for line in (ROOT / ".env").read_text().splitlines() if "=" in line and not line.startswith("#"))
API = os.environ.get("API", "http://localhost:8080/api/v1")
KC = os.environ.get("KC", "http://localhost:8081") + "/realms/buildingmind/protocol/openid-connect/token"
CHOSEN = {"b-robod": ("050545f5-e809-4131-84c7-71967d8de879", "33af2550-5236-4b39-bf2d-cde61f86d499"),
          "b-solace": ("701dc31e-2373-47f9-b3af-dc88391c833b", "bbaea95e-9fc2-4eb4-b461-b82170c75f40")}
CASES = (("b-robod", "z-robod-room1", "2021-09-29T04:00:00Z", "2021-09-29T00:00:00Z", "2021-09-30T00:00:00Z"),
         ("b-solace", "z-solace-living", "2022-01-20T09:00:00Z", "2022-01-20T00:00:00Z", "2022-01-21T00:00:00Z"))
S1 = (("b-solace", "electric_power_gross"), ("b-dfab", "electric_power_total"), ("b-umar", "electric_power_total"))
CHANGES = {"generated_at", "contract_version"}        # differ between two calls or two releases, not in what is answered
failures = 0


def call(url: str, body=None, token: str | None = None, form: bool = False) -> tuple[int, object]:
    data = None if body is None else (urllib.parse.urlencode(body) if form else json.dumps(body)).encode()
    headers = {"Content-Type": "application/x-www-form-urlencoded" if form else "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=150) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        raw = e.read()
        return e.code, json.loads(raw) if raw[:1] == b"{" else {}
    except urllib.error.URLError as e:
        sys.exit(f"no answer from {url.split('?')[0]}: {e.reason}")


def user_token() -> str:
    status, body = call(KC, {"grant_type": "password", "client_id": "buildingmind-dev-cli", "username": "viewer", "password": ENV["BM_DEV_USER_PASSWORD"]}, form=True)
    if status != 200:
        sys.exit(f"no token for the user viewer: HTTP {status}")
    return body["access_token"]


def service_token(client: str, secret: str, scope: str) -> str:
    status, body = call(KC, {"grant_type": "client_credentials", "client_id": client, "client_secret": ENV[secret], "scope": scope}, form=True)
    if status != 200:
        sys.exit(f"no token for {client}: HTTP {status}")
    return body["access_token"]


def inside(service: str, code: str, given: object = None) -> object:
    """Runs Python in a service's container; `given` arrives on stdin, the answer is JSON on stdout."""
    r = subprocess.run(["docker", "compose", "exec", "-T", service, "python", "-c", code], input=json.dumps(given), capture_output=True, text=True, cwd=ROOT)
    if r.returncode:
        sys.exit(f"{service}: {r.stderr.strip().splitlines()[-1]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


DIRECT = """import json, sys, urllib.error, urllib.request
q = json.load(sys.stdin)
r = urllib.request.Request(q["url"], None if q["body"] is None else json.dumps(q["body"]).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + q["token"]})
try:
    a = urllib.request.urlopen(r, timeout=150); print(json.dumps([a.status, json.load(a)]))
except urllib.error.HTTPError as e:
    print(json.dumps([e.code, json.load(e)]))
"""
# S3 through its own handlers: no client may read anomalies yet, and nothing is written
S3 = """import json
from anomaly import SERVICE
from anomaly.main import list_anomalies, list_models
m = list_models(None, None)["models"]
print(json.dumps({"models": len(m), "active": sorted(x["model_id"] for x in m if x["status"] == "ACTIVE"),
                  "events": {b: list_anomalies(b, None, None, None, 100) for b in ("b-solace", "b-dfab", "b-umar")}}, default=str))
"""


def plain(x):
    """An answer without what differs between two calls."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k not in CHANGES}
    return [plain(v) for v in x] if isinstance(x, list) else x


def report(name: str, ok: bool, why: str = "") -> None:
    global failures
    failures += not ok
    print("  ok   " if ok else "  FAIL ", name, "" if ok else why)


def others() -> dict:
    """What S1 and S3 answer: forecasts through the backend, expected consumption with S3's own token, S3 itself."""
    user, s3 = user_token(), service_token("bm-anomaly-detection", "BM_ANOMALY_CLIENT_SECRET", "forecast:read")
    out = {}
    for b, target in S1:
        out[f"S1 forecast {b}"] = call(f"{API}/forecasts", {"building_id": b, "target": target, "issue_time": "2022-01-20T09:00:00Z", "horizons_min": [15, 30, 60, 1440]}, user)
        out[f"S1 expected consumption for S3, {b}"] = inside("anomaly-detection", DIRECT, {"url": "http://forecasting:8101/v1/expected-consumption", "token": s3, "body": {
            "building_id": b, "target": target, "window": {"start": "2022-01-20T06:00:00Z", "end": "2022-01-20T12:00:00Z"}}})
    out["S3 models and events"] = inside("anomaly-detection", S3)
    return plain(json.loads(json.dumps(out)))


def check_s2() -> None:
    user, service = user_token(), service_token("bm-agentic-ai", "BM_AGENTIC_CLIENT_SECRET", "occupancy:read comfort:evaluate")
    for b, zone, issue, start, end in CASES:
        request = {"building_id": b, "zone_ids": [zone], "issue_time": issue, "horizons_min": [15, 30, 60, 1440]}
        window = urllib.parse.urlencode({"start": start, "end": end})
        for name, path, body in (("occupancy", "/occupancy/predict", request), ("comfort forecast", "/comfort/forecast", request),
                                 ("comfort score", f"/comfort/zones/{zone}/score?{window}", None)):
            status, answer = call(API + path, body, user)
            direct = inside("occupancy-comfort", DIRECT, {"url": "http://localhost:8102/v1" + path, "body": body, "token": service})
            report(f"{zone}: {name} through the backend", status == 200, f"HTTP {status} {answer}")
            report(f"{zone}: {name} is what S2 says directly", direct[0] == 200 and plain(answer) == plain(direct[1]), "the answers differ")
            if name == "occupancy" and status == 200:
                report(f"{zone}: from the chosen occupancy model", answer["provenance"].get("model_id") == CHOSEN[b][0], str(answer["provenance"]))
                p = answer["predictions"][0]
                print(f"          now {p['current']}, in 60 min presence_prob {p['forecast'][2]['presence_prob']}, count {p['forecast'][2]['count']}")
            if name == "comfort forecast" and status == 200:
                used = answer["occupancy_provenance"].get("model_id"), answer["comfort_provenance"].get("model_id")
                report(f"{zone}: from both chosen models", used == CHOSEN[b] and answer["forecasts"][0]["forecast"][0]["forecast_method"] == "MODEL", str(used))
                p = answer["forecasts"][0]["forecast"][2]
                print(f"          in 60 min {p['air_temperature_degc']} degC, PMV {p['pmv']}")
    status, _ = call(f"{API}/occupancy/predict", request)
    report("without a login: 401", status == 401, f"HTTP {status}")
    status, answer = call(f"{API}/occupancy/predict", {**request, "zone_ids": ["z-nowhere"]}, user)
    report("an unknown zone: S2's 404", status == 404 and answer.get("code") == "NOT_FOUND" and "z-nowhere" in answer.get("detail", ""), f"HTTP {status} {answer}")


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("snapshot", "check", "others"):
        sys.exit(__doc__)
    what, file = sys.argv[1], pathlib.Path(sys.argv[2])
    if what == "snapshot":
        now = others()
        for name, answer in now.items():
            report(name, not isinstance(answer, list) or answer[0] == 200, f"HTTP {answer[0]}" if isinstance(answer, list) else "")
        file.write_text(json.dumps(now, indent=1))
    else:                                        # "others" leaves S2 out, for the way back
        if what == "check":
            check_s2()
        before, now = json.loads(file.read_text()), others()
        for name in before:
            report(f"{name}: as before", now[name] == before[name], "the answer changed")
    print(f"{failures} failures")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Registers datasets with the backend, stores their mappings and queues ingestion jobs,
exactly as a researcher would through the API (real Keycloak login, roles, audit log).

    ml-services/.venv/bin/python infrastructure/scripts/load_datasets.py            # all mappings
    ml-services/.venv/bin/python infrastructure/scripts/load_datasets.py robod      # only these ids/files

Then run the ingestion worker to process the queue:

    ./infrastructure/scripts/run-ingestion-worker.sh --drain

Data files are referenced by the mappings (data/raw, data/external); nothing is uploaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[2]
API = "http://localhost:8080/api/v1"
TOKEN_URL = "http://localhost:8081/realms/buildingmind/protocol/openid-connect/token"
# Buildings first, so that weather datasets attach to existing buildings.
ORDER = ["nest-dfab", "nest-solace", "nest-umar", "openmeteo-dfab", "openmeteo-solace", "openmeteo-umar",
         "robod", "ashrae-db2", "lbnl-fdd-fcu"]


def env() -> dict[str, str]:
    out = {}
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def main(selected: list[str]) -> int:
    e = env()
    token = httpx.post(TOKEN_URL, data={"grant_type": "password", "client_id": "buildingmind-dev-cli",
                                        "username": "researcher", "password": e["BM_DEV_USER_PASSWORD"]}).json()["access_token"]
    http = httpx.Client(base_url=API, headers={"Authorization": f"Bearer {token}"}, timeout=60)
    files = sorted((ROOT / "contracts" / "dataset-mappings").glob("*.yaml"),
                   key=lambda p: ORDER.index(p.stem) if p.stem in ORDER else 99)
    failures = 0
    for f in files:
        mapping = yaml.safe_load(f.read_text())
        ds = mapping["dataset"]
        if selected and f.stem not in selected and ds["id"] not in selected:
            continue
        meta = {"id": ds["id"], "name": ds["name"], "source_uri": ds.get("source"), "licence": ds.get("licence"),
                "version": ds.get("version")}
        r = http.post("/datasets", files={"metadata": (None, json.dumps(meta), "application/json")})
        registered = {201: "registered", 409: "already registered"}.get(r.status_code, f"FAILED {r.status_code}")
        r = http.put(f"/datasets/{ds['id']}/mapping", content=json.dumps(mapping),
                     headers={"Content-Type": "application/json"})
        mapped = "mapping stored" if r.status_code == 200 else f"mapping FAILED {r.status_code} {r.text[:300]}"
        r = http.post(f"/datasets/{ds['id']}/ingest")
        queued = f"job {r.json()['job_id']}" if r.status_code == 202 else f"ingest {r.status_code} {r.json().get('detail', '')}"
        ok = "FAILED" not in registered + mapped and r.status_code in (202, 409)
        failures += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'} {ds['id']:22s} {registered}; {mapped}; {queued}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

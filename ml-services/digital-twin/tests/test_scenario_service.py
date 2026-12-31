"""What-if scenarios over HTTP: the real engine and database on the synthetic building, with a stand-in for the
comfort service that answers in its contract's shape. Its rule here is simply 'comfortable between LOW and HIGH degC'."""

from __future__ import annotations

import json
import uuid

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bm_common import jobs
from tests.test_digital_twin import _schema
from tests.test_pairing import scored  # noqa: F401  (fixture)
from tests.test_scenario_engine import START, _off, active, allow_setpoints  # noqa: F401  (fixture)
from twin import comfort, scenario_service, worker

LOW, HIGH = 19.0, 23.0


class ComfortStub:
    def __init__(self):
        self.asked: list[dict] = []
        self.status = 200
        self.change = lambda answer: answer
        self.low = LOW

    def __call__(self, url, json, timeout, headers):          # noqa: A002 - httpx.post's own argument name
        assert url == "http://s2/v1/comfort/evaluate"
        self.asked.append(json)
        out = []
        for i in json["items"]:
            t, n = i["air_temperature_degc"], i["occupancy_count"]
            basis = "UNKNOWN_ASSUMED_OCCUPIED" if n is None else "OCCUPIED" if n > 0 else "UNOCCUPIED"
            within = self.low <= t <= HIGH
            out.append({"ref": i["ref"], "pmv": (t - 21) / 3, "within_limits": within, "occupancy_basis": basis,
                        "occupied_violation": not within and basis != "UNOCCUPIED",
                        "assumptions": [{"field": "met", "value": 1.2, "unit": "met", "reason": "seated"}]})
        return httpx.Response(self.status, json=self.change({"results": out}))


@pytest.fixture()
def s2(monkeypatch):
    stub = ComfortStub()
    monkeypatch.setenv("BM_OCCUPANCY_URL", "http://s2/")
    monkeypatch.setattr(comfort, "service_token", lambda scope: "tok" if scope == "comfort:evaluate" else pytest.fail(scope))
    monkeypatch.setattr(comfort.httpx, "post", stub)
    return stub


@pytest.fixture()
def client(active, s2):  # noqa: F811
    from twin.main import app
    yield TestClient(app)
    for table in ("scenario_result", "scenario_action"):
        active["admin"].execute(f"DELETE FROM twin.{table}")
    active["admin"].execute("DELETE FROM twin.scenario")


def _body(actions=(), **over):
    return {"building_id": "b-twin", "start": START, "horizon_min": 240, "actions": list(actions), **over}


def _batch(candidates, **over):
    body = _body(**over)
    del body["actions"]
    return {**body, "candidates": [{"candidate_id": k, "actions": a} for k, a in candidates.items()]}


def _valid(schema, value):
    errors = list(_schema(schema, "digital-twin.v1.yaml").iter_errors(value))
    assert not errors, errors
    return value


def _count(active, table="scenario"):  # noqa: F811
    return active["admin"].execute(f"SELECT count(*) FROM twin.{table}").fetchone()[0]


# ---------------------------------------------------------------- one scenario

def test_a_scenario_answers_energy_and_comfort_and_is_stored(client, active, s2):  # noqa: F811
    r = client.post("/v1/twin/scenarios", json=_body([_off()]))
    assert r.status_code == 200, r.text
    out = _valid("ScenarioResult", r.json())
    assert out["result"]["energy_kwh"] < out["baseline"]["energy_kwh"] and out["result"]["energy_basis"] == "HVAC_THERMAL"
    assert out["delta"]["energy_kwh"] == pytest.approx(out["result"]["energy_kwh"] - out["baseline"]["energy_kwh"], abs=2e-4)
    assert out["delta"]["energy_pct"] == pytest.approx(100 * out["delta"]["energy_kwh"] / out["baseline"]["energy_kwh"], abs=0.02)
    assert out["comfort"]["occupancy_known"] is False and any(a["field"] == "occupancy" for a in out["assumptions"])
    assert client.get(f"/v1/twin/scenarios/{out['scenario_id']}").json() == out
    row = active["admin"].execute("SELECT horizon_min, engine_version, length(inputs_sha256), pairing_id::text FROM twin.scenario").fetchall()
    assert row == [(240, "m3-3", 64, active["pairing_id"])]
    assert active["admin"].execute("SELECT zone_id, action_type, start_offset_min, duration_min FROM twin.scenario_action").fetchall() == [
        ("z-1r", "HVAC_OFF", 60, 120)]
    assert all(i["occupancy_count"] is None for i in s2.asked[0]["items"])


def test_the_answer_equals_the_engines(client, active):  # noqa: F811
    from twin import scenario_engine as se
    direct = se.run_scenario(_body([_off()]), active["pairing_id"])
    out = client.post("/v1/twin/scenarios", json=_body([_off()])).json()
    assert out["result"]["energy_kwh"] == round(direct.result.energy_kwh, 4)
    assert {z["zone_id"]: z["min_temp_degc"] for z in out["zones"]} == {z.zone_id: round(z.min_temp_degc, 4) for z in direct.zones}


def test_trajectories_are_kept_as_files_and_read_back(client, active):  # noqa: F811
    out = _valid("ScenarioResult", client.post("/v1/twin/scenarios", json=_body([_off()], include_trajectories=True)).json())
    t = out["zones"][0]["trajectory"]
    assert t["timestamps"][0] == "2022-02-14T06:15:00Z" and all(len(v) == 16 for v in t.values())
    assert t["result_valve_position"][4:12] == [0.0] * 8
    assert max(t["result_temperature_degc"]) == out["zones"][0]["max_temp_degc"]
    assert client.get(f"/v1/twin/scenarios/{out['scenario_id']}").json() == out
    path = scenario_service._folder(out["scenario_id"])
    for f in path.iterdir():
        f.unlink()
    gone = client.get(f"/v1/twin/scenarios/{out['scenario_id']}").json()
    assert "trajectory" not in gone["zones"][0] and gone["delta"] == out["delta"]


def test_equal_requests_have_equal_input_hashes(client, active):  # noqa: F811
    for actions in ([_off()], [_off()], [_off(duration=60)]):
        assert client.post("/v1/twin/scenarios", json=_body(actions)).status_code == 200
    n = [r[0] for r in active["admin"].execute("SELECT count(*) FROM twin.scenario GROUP BY inputs_sha256 ORDER BY 1").fetchall()]
    assert n == [1, 2]


# ---------------------------------------------------------------- comfort

def _run_with(client, s2, low):
    s2.low = low
    return client.post("/v1/twin/scenarios", json=_body([_off(duration=180)])).json()


def test_comfort_verdicts(client, s2):
    z = _run_with(client, s2, 0.0)["zones"][0]
    coldest, base = z["min_temp_degc"], z["baseline_min_temp_degc"]
    assert coldest < base                                                 # heating off in winter
    fine = _run_with(client, s2, 0.0)
    assert fine["comfort"] == {"assessment": "ACCEPTABLE", "added_violation_zone_h": 0.0, "occupancy_known": False}
    worse = _run_with(client, s2, (coldest + base) / 2)
    assert worse["comfort"]["assessment"] == "WORSE" and worse["comfort"]["added_violation_zone_h"] > 0
    assert worse["result"]["comfort_violation_zone_h"] == pytest.approx(
        sum(x["comfort_violation_h"] for x in worse["zones"]))
    same = _run_with(client, s2, 50.0)                                    # uncomfortable all along, before and after
    assert same["comfort"]["assessment"] == "NOT_WORSE"
    assert same["baseline"]["comfort_violation_zone_h"] == same["result"]["comfort_violation_zone_h"] == 8.0      # 2 zones x 4 h


def test_only_measured_occupancy_is_used(client, active, s2):  # noqa: F811
    admin, points = active["admin"], []
    times = pd.date_range(START, periods=16, freq="15min")
    for ptype, value, quality in (("occupancy_presence", 0.0, 0), ("occupancy_synthetic", 4.0, 2)):
        for zone in ("z-1r", "z-2r"):
            pid = admin.execute("""INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                                   VALUES ('b-twin', %s, 'twinsyn', %s, 'x', 'sensor', %s) RETURNING id""",
                                (zone, ptype, f"occ-{zone}-{ptype}")).fetchone()[0]
            points.append(pid)
            for t in times:
                admin.execute("INSERT INTO ts.observation (point_id, ts, value, quality) VALUES (%s, %s, %s, %s)", (pid, t.to_pydatetime(), value, quality))
    try:
        out = _run_with(client, s2, 50.0)
        assert {i["occupancy_count"] for i in s2.asked[-1]["items"]} == {0.0}
        assert out["comfort"] == {"assessment": "ACCEPTABLE", "added_violation_zone_h": 0.0, "occupancy_known": True}
        assert out["zones"][0]["max_abs_pmv"] is None and not any(a["field"] == "occupancy" for a in out["assumptions"])
        admin.execute("UPDATE ts.observation SET quality = 1 WHERE point_id = ANY(%s)", (points[:2],))       # gap-filled: a guess
        assert _run_with(client, s2, 50.0)["comfort"]["occupancy_known"] is False
    finally:
        admin.execute("DELETE FROM ts.observation WHERE point_id = ANY(%s)", (points,))
        admin.execute("DELETE FROM core.point WHERE id = ANY(%s)", (points,))


@pytest.mark.parametrize("break_it", [
    lambda s, m: setattr(s, "status", 500), lambda s, m: setattr(s, "status", 403),
    lambda s, m: setattr(s, "change", lambda a: {"results": a["results"][:-1]}),
    lambda s, m: setattr(s, "change", lambda a: {"nothing": 1}),
    lambda s, m: m.delenv("BM_OCCUPANCY_URL"),
    lambda s, m: m.setattr(comfort.httpx, "post", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("no"))),
], ids=["fails", "refuses", "an answer short", "senseless", "not configured", "down"])
def test_without_comfort_there_is_no_answer_and_nothing_is_stored(client, active, s2, monkeypatch, break_it):  # noqa: F811
    break_it(s2, monkeypatch)
    r = client.post("/v1/twin/scenarios", json=_body([_off()], include_trajectories=True))
    assert r.status_code == 503 and r.json()["code"] == "DEPENDENCY_UNAVAILABLE" and _count(active) == 0


# ---------------------------------------------------------------- training range

def _envelope(active, change):  # noqa: F811
    admin = active["admin"]
    env = admin.execute("SELECT scenario_envelope FROM twin.model_pairing WHERE id = %s", (active["pairing_id"],)).fetchone()[0]
    change(env["zones"]["z-1r"])
    admin.execute("UPDATE twin.model_pairing SET scenario_envelope = %s WHERE id = %s", (json.dumps(env), active["pairing_id"]))


@pytest.mark.parametrize("change, actions, words", [
    (lambda z: z["heating"].update(air_temperature_degc=[30.0, 31.0, 9]), [_off()], "start temperature"),
    (lambda z: z["heating"].update(outdoor_temperature_degc=[30.0, 31.0, 9]), [_off()], "mean outdoor temperature"),
    (lambda z: z.update(valve_closed_longest_h=1.0), [_off(duration=120)], "never off this long"),
    (lambda z: z.pop("heating"), [_off()], "no training range"),
    (lambda z: None, [{"zone_id": "z-1r", "action_type": "SET_SETPOINT", "value": 29.0, "duration_min": 60}], "setpoint 29.0"),
])
def test_outside_the_training_range_is_flagged_or_refused(client, active, change, actions, words):  # noqa: F811
    allow_setpoints(active)
    _envelope(active, change)
    out = client.post("/v1/twin/scenarios", json=_body(actions)).json()
    assert out["in_distribution"] is False and any(words in n for n in out["validity_notes"]), out
    before = _count(active)
    r = client.post("/v1/twin/scenarios", json=_body(actions, reject_out_of_distribution=True))
    assert r.status_code == 422 and r.json()["code"] == "OUT_OF_DISTRIBUTION" and _count(active) == before


# ---------------------------------------------------------------- batches

def test_a_batch_equals_its_scenarios_and_shares_the_baseline(client, active):  # noqa: F811
    cands = {"off": [_off()], "other": [_off("z-2r")], "none": []}
    r = client.post("/v1/twin/scenarios:batch", json=_batch(cands))
    assert r.status_code == 200, r.text
    out = _valid("ScenarioBatchResult", r.json())
    assert [x["candidate_id"] for x in out["results"]] == list(cands) and _count(active) == 3
    assert all(x["baseline"] == out["baseline"] for x in out["results"])
    assert out["results"][2]["delta"] == {"energy_kwh": 0.0, "energy_pct": 0.0, "peak_kw": 0.0}
    alone = client.post("/v1/twin/scenarios", json=_body([_off()])).json()
    assert alone["result"]["energy_kwh"] == out["results"][0]["result"]["energy_kwh"]


def test_a_batch_can_ask_not_to_be_stored(client, env):
    count = "SELECT count(*) FROM twin.scenario"
    stored = client.post("/v1/twin/scenarios:batch", json=_batch({"off": [_off()], "none": []})).json()["results"]
    before = env.execute(count).fetchone()[0]
    r = client.post("/v1/twin/scenarios:batch", json=_batch({"off": [_off()], "none": []}, store=False))
    assert r.status_code == 200, r.text
    assert env.execute(count).fetchone()[0] == before
    for a, b in zip(r.json()["results"], stored):
        assert a["scenario_id"] is None and b["scenario_id"]
        assert (a["result"], a["zones"], a["comfort"]) == (b["result"], b["zones"], b["comfort"])
    assert client.post("/v1/twin/scenarios:batch", json=_batch({"none": []}, store="no")).status_code == 400
    assert client.post("/v1/twin/scenarios:batch", json=_batch({"none": []}, store=False, include_trajectories=True)).status_code == 400


@pytest.mark.parametrize("change, field", [
    (lambda b: b.update(candidates=[]), "candidates"), (lambda b: b.update(candidates="x"), "candidates"),
    (lambda b: b.update(extra=1), "extra"), (lambda b: b["candidates"].append(b["candidates"][0]), "candidates[1].candidate_id"),
    (lambda b: b["candidates"].append({"candidate_id": "b"}), "candidates[1]"),
    (lambda b: b["candidates"].append({"candidate_id": "b", "actions": [{"zone_id": "z-1r"}]}), "candidates[1]"),
    (lambda b: b.update(horizon_min=7), "horizon_min"), (lambda b: b.pop("start"), "start"),
    (lambda b: b.update(include_trajectories=True, candidates=[{"candidate_id": str(i), "actions": []} for i in range(21)]), "include_trajectories"),
    (lambda b: b.update(candidates=[{"candidate_id": str(i), "actions": []} for i in range(2001)]), "candidates"),
])
def test_a_bad_batch_is_refused_whole_naming_the_place(client, active, change, field):  # noqa: F811
    body = _batch({"a": [_off()]})
    change(body)
    r = client.post("/v1/twin/scenarios:batch", json=body)
    assert r.status_code == 400 and any(e["field"].startswith(field) for e in r.json()["errors"]), r.text
    assert _count(active) == 0


def test_a_large_batch_is_a_job(client, active, monkeypatch):  # noqa: F811
    monkeypatch.setattr(scenario_service, "MAX_SYNC_CANDIDATES", 1)
    r = client.post("/v1/twin/scenarios:batch", json=_batch({"off": [_off()], "none": []}))
    assert r.status_code == 202 and r.headers["Location"] == f"/v1/jobs/{r.json()['job_id']}" and _count(active) == 0
    assert jobs.run_worker(worker.HANDLERS, once=True) == 1
    job = client.get(r.headers["Location"]).json()
    assert job["status"] == "SUCCEEDED" and len(_valid("ScenarioBatchResult", job["result"])["results"]) == 2
    assert client.post("/v1/twin/scenarios:batch", json=_batch({"a": [], "b": []}, building_id="b-short")).status_code == 409


def test_a_job_that_cannot_succeed_is_not_repeated_but_an_outage_is(client, active, s2, monkeypatch):  # noqa: F811
    monkeypatch.setattr(scenario_service, "MAX_SYNC_CANDIDATES", 0)
    def finish(body):
        at = client.post("/v1/twin/scenarios:batch", json=body).headers["Location"]
        jobs.run_worker(worker.HANDLERS, once=True)
        return client.get(at).json()
    bad = finish(_batch({"a": [_off()]}, start="2022-03-30T00:00:00Z"))              # the locked test split
    assert bad["status"] == "FAILED" and bad["error"]["code"] == "VALIDATION_FAILED"
    s2.status = 500
    assert finish(_batch({"a": [_off()]}))["status"] == "QUEUED"
    active["admin"].execute("DELETE FROM ops.job WHERE job_type = 'twin.scenario_batch'")


# ---------------------------------------------------------------- refusals

@pytest.mark.parametrize("over, status, code", [
    ({"building_id": "b-none"}, 404, "NOT_FOUND"), ({"building_id": "b-short"}, 409, "MODEL_NOT_READY"),
    ({"start": "2022-03-05T00:00:00Z"}, 400, "VALIDATION_FAILED"), ({"start": "2022-03-30T00:00:00Z"}, 400, "VALIDATION_FAILED"),
    ({"actions": [_off("z-nov")]}, 422, "CAPABILITY_MISSING"), ({"horizon_min": 5}, 400, "VALIDATION_FAILED"),
])
def test_refusals_store_nothing(client, active, over, status, code):  # noqa: F811
    r = client.post("/v1/twin/scenarios", json=_body(**over))
    assert (r.status_code, r.json()["code"]) == (status, code), r.text
    assert _count(active) == 0


def test_an_unknown_scenario_is_404(client):
    for sid in (str(uuid.uuid4()), "nonsense"):
        assert client.get(f"/v1/twin/scenarios/{sid}").status_code == 404


def test_equal_items_are_asked_once(s2):
    a, b = (21.0, 5.0, None), (25.0, 5.0, 1.0)
    out = comfort.evaluate([a, b, a], "twinsyn")
    assert len(s2.asked[0]["items"]) == 2 and out[0] == out[2] != out[1]


def test_comfort_requests_follow_s2s_contract(client, s2):
    import yaml
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012
    from tests.test_digital_twin import CONTRACTS
    client.post("/v1/twin/scenarios", json=_body([_off()]))
    docs = {f: yaml.safe_load((CONTRACTS / f).read_text()) for f in ("common.v1.yaml", "occupancy-comfort.v1.yaml")}
    registry = Registry().with_resources([(f, Resource.from_contents(d, default_specification=DRAFT202012)) for f, d in docs.items()])
    v = Draft202012Validator({"$ref": "occupancy-comfort.v1.yaml#/components/schemas/ComfortEvaluateRequest"}, registry=registry)
    assert s2.asked and not list(v.iter_errors(s2.asked[0]))
    assert np.isfinite([i["air_temperature_degc"] for i in s2.asked[0]["items"]]).all()

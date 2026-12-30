"""S3 anomaly detection against a real PostgreSQL: rules, detectors, events, leakage, training,
API contracts, storage, jobs, the labelled LBNL benchmark and security regressions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from anomaly import DETECTORS, benchmark, detect, detectors, events, rules, training, worker
from anomaly.data import Scope
from anomaly.features import FeatureBuilder
from bm_common import jobs
from bm_common.problems import ApiError
from tests.conftest import EMPTY_LIGHTS, HEAT_COOL, REPO, STEP_SPIKE

OPENAPI = REPO / "contracts" / "openapi"
ENVELOPE = json.loads((REPO / "contracts" / "events" / "cloudevent.schema.json").read_text())
EVENT_SCHEMA = json.loads((REPO / "contracts" / "events" / "anomaly.detected.v1.schema.json").read_text())
FAST = {"autoencoder": {"epochs": 3}, "lstm_autoencoder": {"epochs": 2, "max_train_rows": 3000},
        "isolation_forest": {"n_estimators": 50}, "one_class_svm": {"max_train_rows": 2000}, "threshold": {}}


def assert_contract(body, ref: str):
    docs = {p.resolve().as_uri(): yaml.safe_load(p.read_text()) for p in OPENAPI.glob("*.v1.yaml")}
    reg = Registry().with_resources([(u, Resource.from_contents(d, default_specification=DRAFT202012)) for u, d in docs.items()])
    file, _, frag = ref.partition("#")
    errors = list(Draft202012Validator({"$ref": f"{(OPENAPI / file).resolve().as_uri()}#{frag}"}, registry=reg).iter_errors(body))
    assert not errors, [e.message for e in errors[:5]]


def window(span, hours_before=6, hours_after=6):
    return {"start": (span[0] - pd.Timedelta(hours=hours_before)).isoformat().replace("+00:00", "Z"),
            "end": (span[1] + pd.Timedelta(hours=hours_after)).isoformat().replace("+00:00", "Z")}


# ---------------------------------------------------------------- pure units
def _frame(n=200, **cols) -> pd.DataFrame:
    idx = pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC")
    f = pd.DataFrame({"load": np.full(n, 1.0)}, index=idx)
    for k, v in cols.items():
        f[k] = v
    return f


def test_runs_bridge_one_gap_and_respect_min_steps():
    m = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1], bool)
    assert events.runs(m) == [(0, 3), (6, 6), (10, 12)]
    assert events.runs(m, min_steps=3) == [(0, 3), (10, 12)]
    assert events.runs(np.zeros(5, bool)) == []


def test_severity_rules():
    assert events.severity("SENSOR_FAULT", None, None, 30, 10) == "HIGH"
    assert events.severity("SENSOR_FAULT", None, None, 1, 10) == "MEDIUM"
    assert events.severity("UNEXPECTED_CONSUMPTION", 150, 1, 5, 100) == "CRITICAL"
    assert events.severity("UNEXPECTED_CONSUMPTION", 10, 60, 1, 100) == "CRITICAL"
    assert events.severity("UNEXPECTED_CONSUMPTION", 60, 1, 1, 100) == "HIGH"
    assert events.severity("UNEXPECTED_CONSUMPTION", 30, 1, 0.5, 100) == "MEDIUM"
    assert events.severity("EMPTY_ROOM_LOAD", 33, 0.02, 0.25, 6) == "LOW"     # one 15-min blip
    assert events.severity("OTHER", 5, None, 0.5, 100) == "LOW"


def test_rules_fire_only_on_signals_the_scope_has():
    n = 200
    heat, cool = np.full(n, 1.0), np.zeros(n)
    cool[50:60] = 1.0
    f = _frame(n, heating_power=heat, cooling_power=cool, outdoor_temperature=np.full(n, 25.0))
    f.loc[f.index[100], "load"] = -1.0
    m = rules.masks(f, ["load", "heating_power", "cooling_power"], {"target_std": {"load": 1.0}}, "electric_power_gross")
    assert m["simultaneous_heat_cool"][50:60].all() and m["simultaneous_heat_cool"].sum() == 10
    assert m["season_mismatch"].all()                       # heating at 25 degC outdoor
    assert m["negative_or_implausible"][100] and m["negative_or_implausible"].sum() == 1
    assert m["flatline"][:90].all()                         # load frozen at 1.0 kW
    assert "empty_load" not in m and "setpoint_unmet" not in m   # no occupancy, no zone states


def test_empty_load_needs_measured_occupancy_and_training_stats():
    n = 300
    occupied = np.r_[np.zeros(150), np.ones(150)]
    f = _frame(n, occupied=occupied)
    f["load"] = np.r_[np.full(140, 0.2), np.full(10, 2.0), np.full(150, 2.0)]
    stats = rules.training_stats(f, ["load"], np.r_[np.ones(140, bool), np.zeros(160, bool)])
    assert stats["empty_p95_kw"] == pytest.approx(0.2)
    m = rules.masks(f, ["load"], stats, "zone_load")
    assert m["empty_load"][140:150].all() and m["empty_load"].sum() == 10
    schedule_only = _frame(n, occupancy_schedule=np.zeros(n))
    assert "empty_load" not in rules.masks(schedule_only, ["load"], stats, "zone_load")


def test_signed_net_and_idle_meters_are_not_sensor_faults():
    """NEST: electric_power_total is net of PV, DFAB hvac_power is signed; idle meters read 0.001 kW."""
    n = 200
    net = np.where(np.arange(n) % 96 < 40, -2.0, 1.5) + np.random.default_rng(4).normal(0, 0.05, n)
    f = _frame(n, hvac_power=-np.abs(np.sin(np.arange(n) / 9)), cooling_power=np.full(n, 0.001))
    f["load"] = net
    m = rules.masks(f, ["load", "hvac_power", "cooling_power"], {"target_std": {"load": 1, "cooling_power": 1}},
                    "electric_power_total")
    assert not m["negative_or_implausible"].any() and not m["flatline"].any()
    gross = rules.masks(f, ["load"], {"target_std": {"load": 1}}, "electric_power_gross")
    assert gross["negative_or_implausible"].sum() == (net < 0).sum()
    assert events._hvac_state(f.drop(columns="cooling_power")) == "ON"   # signed: cooling reads negative


@pytest.mark.parametrize("name", DETECTORS)
def test_detectors_score_outliers_higher(name):
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (3000, 5)).astype(np.float32)
    det = detectors.make(name, [0, 1], FAST[name])
    det.fit(X, np.ones(len(X), bool)) if name == "lstm_autoencoder" else det.fit(X)
    Y = X[:400].copy()
    Y[200:220, :2] = 12.0
    s = det.score(Y, np.ones(len(Y), bool)) if name == "lstm_autoencoder" else det.score(Y)
    assert s.shape == (400,)
    assert np.nanmean(s[200:220]) > np.nanpercentile(s[:200], 99)
    c = det.contributions(Y[200:220])
    assert c.shape == (20, 5)


def test_lstm_needs_complete_sequences_and_never_scores_gaps():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (2000, 3)).astype(np.float32)
    det = detectors.make("lstm_autoencoder", [], {"epochs": 1, "sequence_length": 8})
    det.fit(X, np.ones(len(X), bool))
    ok = np.ones(100, bool)
    ok[40] = False
    with __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("error")   # no "mean of empty slice" warnings
        s = det.score(X[:100], ok)
    assert np.isnan(s[:7]).all() and np.isnan(s[40:48]).all() and np.isfinite(s[48:]).all()
    with pytest.raises(ValueError, match="too few"):
        detectors.make("lstm_autoencoder", [], {}).fit(X[:50], np.ones(50, bool))


def test_feature_builder_never_sees_non_training_rows():
    rng = np.random.default_rng(2)
    n = 2000
    f = _frame(n, outdoor_temperature=rng.normal(10, 3, n), heating_power=rng.normal(2, 0.5, n))
    f["load"] = 2 + 0.1 * f["outdoor_temperature"] + rng.normal(0, 0.1, n)
    train = np.r_[np.ones(1200, bool), np.zeros(800, bool)]
    a = FeatureBuilder(["load", "heating_power"], True, "UTC").fit(f, train)
    g = f.copy()
    g.iloc[1200:, :] = g.iloc[1200:, :] * 50 + 1000
    b = FeatureBuilder(["load", "heating_power"], True, "UTC").fit(g, train)
    np.testing.assert_allclose(a.median, b.median)
    np.testing.assert_allclose(a.scale, b.scale)
    assert a.residual_scale == b.residual_scale
    np.testing.assert_allclose(a.expected(f.iloc[:1200]).to_numpy(), b.expected(f.iloc[:1200]).to_numpy())


def test_context_baseline_ignores_hvac_state():
    from anomaly import features
    f = _frame(300, outdoor_temperature=np.linspace(0, 10, 300), valve_mean=np.linspace(0, 1, 300),
               zone_temperature=np.full(300, 21.0))
    b = FeatureBuilder(["load"], True, "UTC").fit(f, np.ones(300, bool))
    assert not set(b.baseline_inputs) & set(features.HVAC_STATE)
    assert "valve_mean" in b.columns                       # but it is a detector input
    e = FeatureBuilder(["load"], False, "UTC").fit(f, np.ones(300, bool))
    assert e.columns == ["load", "load_diff", "load_mean_1h", "load_std_1h"]


def test_more_people_never_lower_the_expected_load():
    rng = np.random.default_rng(5)
    n = 1500
    people = rng.integers(0, 12, n).astype(float)
    load = 20 - people + rng.normal(0, 0.5, n)          # few days can show the wrong direction, as ROBOD room 5
    f = _frame(n, occupancy_count=people, occupied=(people > 0).astype(float)).assign(
        load=load, cooling_power=load, heating_power=load)
    b = FeatureBuilder(["load", "cooling_power", "heating_power"], True, "UTC").fit(f, np.ones(n, bool))
    by_people = pd.concat([b.expected(f.assign(occupancy_count=float(k), occupied=float(k > 0))).mean()
                           for k in range(12)], axis=1).T
    assert (by_people[["load", "cooling_power"]].diff().dropna() >= -1e-9).all().all()
    assert by_people["heating_power"].iloc[-1] < by_people["heating_power"].iloc[0] - 5   # people can lower heating
    # a synthetic schedule is not people: it is not constrained
    s = _frame(n, occupancy_schedule=people).assign(load=load)
    free = FeatureBuilder(["load"], True, "UTC").fit(s, np.ones(n, bool))
    assert free.expected(s.assign(occupancy_schedule=11.0))["load"].mean() < free.expected(
        s.assign(occupancy_schedule=0.0))["load"].mean() - 5


def test_sparse_signals_do_not_saturate_the_scaling():
    rng = np.random.default_rng(3)
    n = 3000
    load = np.where(rng.random(n) < 0.15, rng.uniform(1, 5, n), 0.0)
    b = FeatureBuilder(["load"], False, "UTC").fit(_frame(n).assign(load=load), np.ones(n, bool))
    X = b.transform(_frame(n).assign(load=load)).X
    assert (np.abs(X) >= 50).mean() < 0.01


# ---------------------------------------------------------------- training
@pytest.fixture(scope="session")
def trained(session_env):
    out = {}
    for algorithm in DETECTORS:
        out[(algorithm, True)] = training.train({"building_id": "b-unit", "algorithm": algorithm,
                                                 "config": {"context_aware": True, **FAST[algorithm]}})
    out[("isolation_forest", False)] = training.train({"building_id": "b-unit", "algorithm": "isolation_forest",
                                                       "config": {"context_aware": False, "n_estimators": 50}})
    out[("rooms", True)] = training.train({"building_id": "b-rooms", "algorithm": "threshold", "config": {}})
    return out


def test_training_registers_models_with_unlabelled_metrics(trained, env):
    for (algorithm, ctx), m in trained.items():
        assert_contract(m, "common.v1.yaml#/components/schemas/ModelSummary")
        assert m["module"] == "anomaly-detection" and m["status"] == "READY"
        assert m["feature_set"] == ("CONTEXT" if ctx else "ENERGY_ONLY")
        assert m["metrics"]["val_alarm_rate"] == pytest.approx(0.01, abs=0.006), (algorithm, m["metrics"]["val_alarm_rate"])
        assert not any(k.startswith(("test_", "precision", "recall")) or "_f1" in k for k in m["metrics"])
    assert trained[("isolation_forest", True)]["metrics"]["building_baseline_val_mae_kw"] > 0
    rooms = trained[("rooms", True)]["metrics"]
    assert rooms["scopes"] == 2 and "r1_threshold" in rooms and "building_threshold" not in rooms
    for m in trained.values():   # rule events are broken down by rule
        per_rule = sum(v for k, v in m["metrics"].items() if k.startswith("val_rule_events_"))
        assert per_rule == m["metrics"]["val_rule_events"]
    assert env.execute("SELECT count(*) FROM ml.training_run t JOIN ml.model m ON m.id = t.model_id "
                       "WHERE m.module = 'anomaly-detection' AND t.split = 'validation'").fetchone()[0] >= 7


def test_synthetic_schedule_is_context_only(env):
    from anomaly.data import building_info, load_scopes
    with __import__("bm_common").db.connect() as conn:
        info = building_info(conn, "b-unit")
        (scope,) = load_scopes(conn, info, pd.Timestamp("2022-01-05T00:00Z"), pd.Timestamp("2022-01-06T00:00Z"))
    assert scope.occupancy_source == "SYNTHETIC_SCHEDULE"
    assert "occupancy_schedule" in scope.frame and "occupied" not in scope.frame and "occupancy_count" not in scope.frame
    assert scope.targets == ["load", "heating_power", "cooling_power"] and scope.primary == "electric_power_total"


def test_training_request_validation(env):
    for bad in ({"building_id": "b-unit", "algorithm": "nope"}, {"building_id": "", "algorithm": "threshold"},
                {"building_id": "b-unit", "algorithm": "threshold", "config": {"alarm_rate": 0.5}},
                {"building_id": "b-unit", "algorithm": "threshold", "config": {"context_aware": "yes"}},
                {"building_id": "b-unit", "algorithm": "isolation_forest", "config": {"nu": 0.1}},
                {"building_id": "b-unit", "algorithm": "autoencoder", "config": {"epochs": 0}}, [1]):
        with pytest.raises(ApiError) as e:
            training.spec(bad)
        assert e.value.code == "VALIDATION_FAILED"
    with pytest.raises(ApiError) as e:
        training.train({"building_id": "b-nometer", "algorithm": "threshold"})
    assert e.value.code == "CAPABILITY_MISSING"
    with pytest.raises(ApiError) as e:
        training.train({"building_id": "b-nowhere", "algorithm": "threshold"})
    assert e.value.code == "NOT_FOUND"


def test_model_bundle_needs_only_the_service_image_libraries(trained, env):
    import io
    import pickle

    from bm_common import registry
    for key in (("lstm_autoencoder", True), ("one_class_svm", True)):
        row = env.execute("SELECT artefact_uri, artefact_sha256 FROM ml.model WHERE id = %s",
                          (trained[key]["model_id"],)).fetchone()
        bundle = registry.load({"artefact_uri": row[0], "artefact_sha256": row[1]})
        modules = set()

        class Spy(pickle.Unpickler):
            def find_class(self, module, name):
                modules.add(module.split(".")[0])
                return super().find_class(module, name)

        Spy(io.BytesIO(pickle.dumps(bundle))).load()
        assert modules <= {"builtins", "numpy", "scipy", "sklearn", "anomaly", "_codecs", "copyreg"}, modules


# ---------------------------------------------------------------- API
@pytest.fixture()
def client(env):
    from anomaly.main import app
    return TestClient(app)


@pytest.fixture()
def active(client, trained, env):
    env.execute("UPDATE ml.model SET status = 'READY' WHERE status = 'ACTIVE' AND module = 'anomaly-detection'")
    for key in (("threshold", True), ("rooms", True)):
        assert client.post(f"/v1/models/{trained[key]['model_id']}/activate").json()["status"] == "ACTIVE"
    return trained


def test_detect_needs_an_active_model(client, trained, env):
    env.execute("UPDATE ml.model SET status = 'READY' WHERE status = 'ACTIVE' AND building_id = 'b-unit'")
    r = client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": window(STEP_SPIKE)})
    assert r.status_code == 409 and r.json()["code"] == "MODEL_NOT_READY"


def test_detect_finds_injected_night_load_and_explains_it(client, active, env):
    before = env.execute("SELECT count(*) FROM ops.outbox WHERE event_type = %s", (detect.EVENT_TYPE,)).fetchone()[0]
    r = client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": window(STEP_SPIKE)},
                    headers={"traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert_contract(body, "anomaly-detection.v1.yaml#/components/schemas/AnomalyList")
    hits = [e for e in body["events"] if e["anomaly_type"] == "UNEXPECTED_CONSUMPTION"
            and pd.Timestamp(e["started_at"]) < STEP_SPIKE[1] and pd.Timestamp(e["ended_at"]) > STEP_SPIKE[0]]
    assert hits, body["events"]
    e = hits[0]
    assert e["observed_kw"] > e["expected_kw"] + 3 and e["deviation_pct"] > 50 and e["wasted_kwh"] > 5
    assert e["severity"] in ("HIGH", "CRITICAL") and e["status"] == "OPEN" and e["zone_id"] is None
    # the schedule is shown only labelled as such (night: 0 scheduled people), never as measured occupancy
    assert e["context"]["occupancy_source"] == "SYNTHETIC_SCHEDULE" and e["context"]["occupancy_count"] == 0
    assert e["explanation"]["expected_from"]["module"] == "anomaly-detection"
    factors = [x["factor"] for x in e["explanation"]["evidence"]]
    assert factors[0] == "anomaly_score" and "observed_load" in factors and "expected_load" in factors
    assert "higher than expected" in e["explanation"]["summary"]
    assert "source" not in e and "rules" not in e
    assert e["provenance"]["model_id"] == active[("threshold", True)]["model_id"]
    out = env.execute("SELECT payload, traceparent, subject, source FROM ops.outbox WHERE event_type = %s ORDER BY id",
                      (detect.EVENT_TYPE,)).fetchall()
    assert len(out) - before == len(body["events"])
    for payload, trace, subject, source in out[before:]:
        Draft202012Validator(EVENT_SCHEMA).validate(payload)
        assert trace.startswith("00-0af7") and subject == "b-unit" and source in ENVELOPE["properties"]["source"]["enum"]
    # the same window again: stored events are returned, nothing is duplicated or re-announced
    again = client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": window(STEP_SPIKE)}).json()
    assert [x["id"] for x in again["events"]] == [x["id"] for x in body["events"]]
    assert env.execute("SELECT count(*) FROM ops.outbox WHERE event_type = %s", (detect.EVENT_TYPE,)).fetchone()[0] == len(out)


def test_detect_reports_simultaneous_heating_and_cooling(client, active):
    body = client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": window(HEAT_COOL)}).json()
    hvac = [e for e in body["events"] if e["anomaly_type"] == "HVAC_INEFFICIENCY"]
    assert hvac, body["events"]
    assert any("heating and cooling at the same time" in x["effect"] for e in hvac for x in e["explanation"]["evidence"])
    assert all(e["context"]["hvac_state"] in ("HEATING", "COOLING", "ON") for e in hvac)


def test_detect_reports_empty_room_load_with_measured_occupancy(client, active):
    body = client.post("/v1/anomalies/detect", json={"building_id": "b-rooms", "window": window(EMPTY_LIGHTS)}).json()
    assert_contract(body, "anomaly-detection.v1.yaml#/components/schemas/AnomalyList")
    hits = [e for e in body["events"] if e["anomaly_type"] == "EMPTY_ROOM_LOAD" and e["zone_id"] == "r1"
            and pd.Timestamp(e["started_at"]) <= EMPTY_LIGHTS[0] and pd.Timestamp(e["ended_at"]) >= EMPTY_LIGHTS[1]]
    assert len(hits) == 1, body["events"]
    e = hits[0]
    assert e["severity"] in ("HIGH", "CRITICAL")
    others = [x for x in body["events"] if x is not e]
    assert all(x["severity"] == "LOW" for x in others), others    # elsewhere only short 1 %-rate blips
    assert e["context"]["occupancy_source"] == "MEASURED_COUNT" and e["context"]["occupancy_count"] == 0
    assert e["wasted_kwh"] > 1 and "measured occupancy was zero" in e["explanation"]["summary"]


def test_events_start_inside_the_window(client, active, env):
    w = {"start": "2022-03-21T03:00:00Z", "end": "2022-03-21T12:00:00Z"}
    # new events only (a stored incident overlapping the window is returned as it is)
    assert env.execute("SELECT count(*) FROM anom.event WHERE building_id = 'b-unit' AND ended_at > %s "
                       "AND started_at < %s", (w["start"], w["end"])).fetchone()[0] == 0
    for e in client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": w}).json()["events"]:
        assert pd.Timestamp(e["started_at"]) >= pd.Timestamp(w["start"])


def test_named_detector_and_context_setting_choose_the_model(client, active):
    body = client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": window(STEP_SPIKE),
                                                     "detector": "isolation_forest", "context_aware": False}).json()
    assert {e["provenance"]["model_id"] for e in body["events"]} <= {active[("isolation_forest", False)]["model_id"]}
    r = client.post("/v1/anomalies/detect", json={"building_id": "b-rooms", "window": window(EMPTY_LIGHTS),
                                                  "detector": "autoencoder"})
    assert r.status_code == 409 and r.json()["code"] == "MODEL_NOT_READY"


@pytest.mark.parametrize("body,status,code", [
    ({"building_id": "b-nowhere", "window": window(STEP_SPIKE)}, 404, "NOT_FOUND"),
    ({"building_id": "b-nometer", "window": window(STEP_SPIKE)}, 422, "CAPABILITY_MISSING"),
    ({"building_id": "b-unit", "window": {"start": "2022-03-20T00:00:00", "end": "2022-03-21T00:00:00Z"}}, 400, "VALIDATION_FAILED"),
    ({"building_id": "b-unit", "window": {"start": "2022-03-21T00:00:00Z", "end": "2022-03-20T00:00:00Z"}}, 400, "VALIDATION_FAILED"),
    ({"building_id": "b-unit", "window": {"start": "2020-01-01T00:00:00Z", "end": "2022-03-20T00:00:00Z"}}, 400, "VALIDATION_FAILED"),
    ({"building_id": "b-unit", "window": window(STEP_SPIKE), "detector": "kmeans"}, 400, "VALIDATION_FAILED"),
    ({"building_id": "b-unit", "window": window(STEP_SPIKE), "context_aware": "no"}, 400, "VALIDATION_FAILED"),
    ({"building_id": "b-unit"}, 400, "VALIDATION_FAILED"),
    ([1], 400, "VALIDATION_FAILED"),
])
def test_detect_errors(client, active, body, status, code):
    r = client.post("/v1/anomalies/detect", json=body)
    assert r.status_code == status and r.json()["code"] == code, r.text


def test_list_get_and_status_workflow(client, active):
    client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": window(STEP_SPIKE)})
    listed = client.get("/v1/anomalies", params={"building_id": "b-unit"}).json()
    assert_contract(listed, "anomaly-detection.v1.yaml#/components/schemas/AnomalyList")
    starts = [e["started_at"] for e in listed["events"]]
    assert starts == sorted(starts, reverse=True) and starts
    one = listed["events"][0]
    got = client.get(f"/v1/anomalies/{one['id']}").json()
    assert_contract(got, "anomaly-detection.v1.yaml#/components/schemas/AnomalyEvent")
    assert got["id"] == one["id"]
    r = client.patch(f"/v1/anomalies/{one['id']}", json={"status": "ACKNOWLEDGED", "note": "checked on site"})
    assert r.status_code == 200 and r.json()["status"] == "ACKNOWLEDGED"
    assert client.patch(f"/v1/anomalies/{one['id']}", json={"status": "FALSE_POSITIVE"}).json()["status"] == "FALSE_POSITIVE"
    r = client.patch(f"/v1/anomalies/{one['id']}", json={"status": "ACKNOWLEDGED"})
    assert r.status_code == 409 and r.json()["code"] == "CONFLICT"
    fp = client.get("/v1/anomalies", params={"building_id": "b-unit", "status": "FALSE_POSITIVE"}).json()["events"]
    assert [e["id"] for e in fp] == [one["id"]]
    assert client.get("/v1/anomalies", params={"building_id": "b-unit", "limit": 1}).json()["events"].__len__() == 1
    rooms = client.get("/v1/anomalies", params={"building_id": "b-rooms", "zone_id": "r2"}).json()["events"]
    assert all(e["zone_id"] == "r2" for e in rooms)
    for path, code in (("/v1/anomalies/not-a-uuid", 404), ("/v1/anomalies/00000000-0000-0000-0000-000000000000", 404)):
        assert client.get(path).status_code == code
    for bad in ({"status": "OPEN"}, {"status": "RESOLVED", "note": "x" * 2001}, {"note": "x"}):
        assert client.patch(f"/v1/anomalies/{one['id']}", json=bad).status_code == 400
    for params in ({"building_id": "b-unit", "status": "NEW"}, {"building_id": "b-unit", "since": "yesterday"},
                   {"building_id": "b-unit", "limit": 501}, {}):
        assert client.get("/v1/anomalies", params=params).status_code in (400, 422)
    assert client.get("/v1/anomalies", params={"building_id": "b-nowhere"}).status_code == 404


def test_s1_expected_consumption_used_when_available_else_stated(client, active, monkeypatch):
    monkeypatch.setenv("BM_FORECASTING_URL", "http://127.0.0.1:9")   # nothing listens
    body = client.post("/v1/anomalies/detect", json={"building_id": "b-unit",
                                                     "window": window(STEP_SPIKE, 30, -2)}).json()
    for e in body["events"]:
        if e["zone_id"] is None and pd.Timestamp(e["started_at"]) >= STEP_SPIKE[0] - pd.Timedelta(hours=30):
            assert e["explanation"]["expected_from"]["module"] in ("anomaly-detection", "forecasting")

    calls = []

    class Ok:
        status_code = 200

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    def fake_post(url, headers, timeout, json):
        calls.append((url, headers, json))
        idx = pd.date_range(json["window"]["start"], json["window"]["end"], freq="15min", inclusive="left")
        return Ok({"expected": {"timestamps": [t.isoformat() for t in idx], "values": [2.0] * len(idx)},
                   "provenance": {"model_version": "xgboost-test"}})

    scopes_asked = []
    monkeypatch.setattr(detect, "service_token", lambda *scopes: scopes_asked.append(scopes) or "t0ken")
    monkeypatch.setattr(detect.httpx, "post", fake_post)
    w = {"start": "2022-03-26T00:00:00Z", "end": "2022-03-26T08:00:00Z"}
    s1, frm, note = detect._s1_expected("b-unit", "electric_power_total", pd.Timestamp(w["start"]), pd.Timestamp(w["end"]),
                                        pd.date_range("2022-03-25T00:00Z", "2022-03-26T08:00Z", freq="15min", inclusive="left"))
    assert note is None and frm == {"module": "forecasting", "model_version": "xgboost-test"}
    assert s1.loc["2022-03-26T01:00Z"] == 2.0 and np.isnan(s1.loc["2022-03-25T01:00Z"])
    assert calls[0][0].endswith("/v1/expected-consumption") and calls[0][1]["Authorization"] == "Bearer t0ken"
    assert scopes_asked == [("forecast:read",)]
    monkeypatch.setattr(detect.httpx, "post", lambda *a, **k: (_ for _ in ()).throw(detect.httpx.ConnectError("x")))
    s1, frm, note = detect._s1_expected("b-unit", "electric_power_total", pd.Timestamp(w["start"]), pd.Timestamp(w["end"]),
                                        pd.date_range(w["start"], w["end"], freq="15min", inclusive="left"))
    assert s1 is None and frm is None and "own context baseline used" in note

    # Keycloak refuses the token: S1 is not called, the fallback is stated.
    def no_token(*scopes):
        raise detect.TokenError("token endpoint answered HTTP 401 (unauthorized_client)")

    calls.clear()
    monkeypatch.setattr(detect, "service_token", no_token)
    monkeypatch.setattr(detect.httpx, "post", fake_post)
    s1, frm, note = detect._s1_expected("b-unit", "electric_power_total", pd.Timestamp(w["start"]), pd.Timestamp(w["end"]),
                                        pd.date_range(w["start"], w["end"], freq="15min", inclusive="left"))
    assert s1 is None and frm is None and calls == []
    assert "no service token" in note and "own context baseline used" in note


def test_long_window_runs_as_a_job(client, active, env):
    r = client.post("/v1/anomalies/detect", json={"building_id": "b-unit",
                                                  "window": {"start": "2022-03-15T00:00:00Z", "end": "2022-03-29T00:00:00Z"}})
    assert r.status_code == 202 and r.headers["Location"].startswith("/v1/jobs/")
    assert jobs.run_worker(worker.HANDLERS, once=True) == 1
    job = client.get(r.headers["Location"]).json()
    assert job["status"] == "SUCCEEDED", job
    assert job["result"]["events"] >= 2 and "UNEXPECTED_CONSUMPTION" in job["result"]["by_type"]
    r = client.post("/v1/anomalies/detect", json={"building_id": "b-nometer",
                                                  "window": {"start": "2022-03-01T00:00:00Z", "end": "2022-03-29T00:00:00Z"}})
    assert r.status_code == 422


def test_train_and_evaluate_jobs_run_through_the_worker(client, env):
    r = client.post("/v1/models/train", json={"dataset_id": "nestsyn", "building_id": "b-unit", "algorithm": "threshold",
                                              "config": {"context_aware": False, "alarm_rate": 0.02}})
    assert r.status_code == 202
    assert jobs.run_worker(worker.HANDLERS, once=True) == 1
    job = client.get(r.headers["Location"]).json()
    assert job["status"] == "SUCCEEDED", job
    model_id = job["result"]["model_id"]
    assert client.post("/v1/evaluate", json={"model_ids": [model_id], "split": "test"}).status_code == 202
    assert jobs.run_worker(worker.HANDLERS, once=True) == 1
    metrics = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (model_id,)).fetchone()[0]
    assert 0 <= metrics["test_alarm_rate"] <= 1 and metrics["test_events"] >= 1 and "val_alarm_rate" in metrics
    assert client.post("/v1/models/train", json={"dataset_id": "nestsyn", "building_id": "b-unit",
                                                 "algorithm": "nope"}).status_code == 400
    assert client.post("/v1/models/train", json={"building_id": "b-unit", "algorithm": "threshold"}).status_code == 400
    for bad in ({"model_ids": [model_id], "split": "train"}, {"model_ids": "x"}, {"model_ids": []}):
        assert client.post("/v1/evaluate", json=bad).status_code == 400


# ---------------------------------------------------------------- labelled benchmark
def test_lbnl_folds_are_disjoint_and_purged(env):
    idx = pd.date_range("2018-01-01T00:00Z", periods=96 * 70, freq="15min")
    f = benchmark.folds(idx)
    assert not (f["train"] & f["validation"]).any() and not (f["train"] & f["test"]).any()
    assert not (f["validation"] & f["test"]).any()
    week = idx.isocalendar().week.to_numpy() % 5
    for name, rows in f.items():
        assert set(week[rows]) <= set(benchmark.FOLDS[name])
    boundary = np.flatnonzero(np.r_[False, week[1:] != week[:-1]])[0]
    assert not any(m[boundary - 16:boundary + 16].any() for m in f.values())


def test_lbnl_frame_thermal_power_and_severity_order(env):
    f = benchmark.frame("lbnl-fdd-fcu/runs/fcu_fault_free.parquet")
    assert (f["load"] >= 0).all() and f["load"].max() > 1 and (f["load"] == f["heating_power"] + f["cooling_power"]).all()
    assert benchmark.severity_order("vlvleak_cooling", "80") == 80
    assert benchmark.severity_order("fouling_cooling_airside", "Severe") == 3
    assert benchmark.severity_order("vlvstuck_cooling", "0") is None
    assert benchmark.severity_order("sensor_bias_rmtemp", "minus4c") == 4


def test_lbnl_benchmark_trains_on_fault_free_and_reports_labelled_metrics(client, env):
    saved = benchmark.train_all(["threshold", "isolation_forest"], ("CONTEXT",))
    assert len(saved) == 2 and all(m["building_id"] is None and m["dataset_id"] == "lbnl-fdd-fcu" for m in saved)
    for m in saved:
        assert m["metrics"]["val_fault_runs"] == 2 and 0 <= m["metrics"]["val_mean_run_auc"] <= 1
        assert not any(k.startswith("test_") for k in m["metrics"])
    tested = benchmark.test([m["model_id"] for m in saved])
    iso = next(t for t in tested if t["algorithm"] == "isolation_forest")["metrics"]
    runs = iso["test_per_run"]
    assert set(runs) == {"fcu_vlvleak_cooling_20", "fcu_vlvleak_cooling_80"}
    assert runs["fcu_vlvleak_cooling_80"]["auc"] > 0.6
    assert runs["fcu_vlvleak_cooling_80"]["row_recall"] >= runs["fcu_vlvleak_cooling_20"]["row_recall"]
    # two severities only: no rank correlation is reported (it needs three or more)
    assert iso["test_false_alarm_rate"] < 0.1 and iso["test_severity_families"] == 0
    stored = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (saved[1]["model_id"],)).fetchone()[0]
    assert stored["kind"] == "lbnl_benchmark" and stored["labelled"] is True and "test_mean_run_auc" in stored
    assert stored["inputs"] == "CONTEXT" and stored["ablation"] is False
    # per-rule false alarms (fault-free run) and recall (fault runs) are reported next to the combined rates
    assert {"test_rule_false_alarm_rate_setpoint_unmet", "test_rule_row_recall_setpoint_unmet"} <= set(iso)
    r = client.post(f"/v1/models/{saved[0]['model_id']}/activate")
    assert r.status_code == 409 and r.json()["code"] == "CONFLICT"
    with pytest.raises(ApiError):
        training.evaluate([saved[0]["model_id"]], "test")


# ---------------------------------------------------------------- security and packaging
def test_tampered_artefact_is_refused(client, active, env):
    from bm_common import registry
    from bm_common.settings import get_settings
    model_id = active[("threshold", True)]["model_id"]
    path = Path(get_settings().artefact_root) / env.execute("SELECT artefact_uri FROM ml.model WHERE id = %s",
                                                            (model_id,)).fetchone()[0]
    original = path.read_bytes()
    registry.clear_cache()
    try:
        path.write_bytes(original + b"x")
        r = client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": window(STEP_SPIKE)})
        assert r.status_code == 409 and "checksum" in r.json()["detail"]
    finally:
        path.write_bytes(original)
        registry.clear_cache()


def test_auth_enforced(env, monkeypatch):
    monkeypatch.setenv("BM_AUTH_ENABLED", "true")
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    from anomaly.main import app
    c = TestClient(app)
    for method, path in (("post", "/v1/anomalies/detect"), ("get", "/v1/anomalies?building_id=b-unit"),
                         ("patch", "/v1/anomalies/x"), ("post", "/v1/models/train")):
        r = getattr(c, method)(path, json={}) if method != "get" else c.get(path)
        assert r.status_code == 401 and r.json()["code"] == "UNAUTHORIZED"


def test_info_lists_capabilities(client):
    info = client.get("/v1/info").json()
    assert info["service"] == "anomaly-detection" and "electric_power_total" in info["required_capabilities"]


def test_service_starts_in_a_fresh_process():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-c", "import anomaly.main, anomaly.worker, anomaly.experiments, anomaly.benchmark"],
                       capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "BM_AUTH_ENABLED": "false"})
    assert r.returncode == 0, r.stderr[-500:]


# ---------------------------------------------------------------- review regressions
def test_scoring_uses_the_models_meters_never_substitutes_another(env):
    from anomaly.data import building_info, load_scopes
    s, e = pd.Timestamp("2022-03-20T00:00Z"), pd.Timestamp("2022-03-21T00:00Z")
    with __import__("bm_common").db.connect() as conn:
        info = building_info(conn, "b-unit")
        fixed = {"building": {"primary": "electric_power_total", "targets": ["load", "hvac_power", "cooling_power"]}}
        (scope,) = load_scopes(conn, info, s, e, fixed=fixed)
        assert scope.targets == ["load", "hvac_power", "cooling_power"] and scope.frame["hvac_power"].isna().all()
        assert scope.frame["load"].notna().all()
        with pytest.raises(ApiError) as err:   # the model's primary has no data: refuse, do not use another meter
            load_scopes(conn, info, s, e, fixed={"building": {"primary": "electric_power_gross", "targets": ["load"]}})
        assert err.value.code == "CAPABILITY_MISSING"
        rooms = building_info(conn, "b-rooms")
        with pytest.raises(ApiError):   # a part of the room load is missing: no load, not a smaller load
            load_scopes(conn, rooms, s, e, fixed={"r1": {"primary": "zone_load",
                                                         "targets": ["load", "lighting_power", "fan_power"]}})
        (r1,) = load_scopes(conn, rooms, s, e, fixed={"r1": {"primary": "zone_load", "targets": ["load", "lighting_power"]}})
        assert r1.scope_id == "r1" and r1.targets == ["load", "lighting_power"]


def test_sparse_secondary_meter_is_left_out_and_fit_errors_are_400(env):
    n = 3000
    idx = pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC")
    f = pd.DataFrame({"load": np.random.default_rng(5).normal(2, 0.3, n), "cooling_power": np.nan,
                      "outdoor_temperature": 10.0}, index=idx)
    f.iloc[-50:, 1] = 1.0                                       # meter appears only at the end
    scope = Scope("building", None, "electric_power_total", ["load", "cooling_power"], None, f)
    train, val = np.r_[np.ones(2000, bool), np.zeros(1000, bool)], np.r_[np.zeros(2000, bool), np.ones(1000, bool)]
    part, _ = training.fit_scope(scope, "threshold", True, 0.01, {}, "UTC", train, val)
    assert part["targets"] == ["load"]
    with pytest.raises(ApiError) as err:
        training.fit_scope(scope, "lstm_autoencoder", True, 0.01, {"sequence_length": 96}, "UTC",
                           np.r_[np.zeros(2900, bool), np.ones(100, bool)] | train & (np.arange(n) % 90 == 0), val)
    assert err.value.code == "VALIDATION_FAILED"


def test_omitted_context_setting_follows_the_contract_default_true(client, active, env):
    """anomaly-detection.v1.yaml: context_aware defaults to true; an active energy-only model is used only on request."""
    energy = active[("isolation_forest", False)]["model_id"]
    assert client.post(f"/v1/models/{energy}/activate").json()["status"] == "ACTIVE"
    try:
        body = client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": window(STEP_SPIKE)}).json()
        (used,) = {e["provenance"]["model_id"] for e in body["events"]}
        assert env.execute("SELECT algorithm, feature_set FROM ml.model WHERE id = %s", (used,)).fetchone() == (
            "isolation_forest", "CONTEXT")
        body = client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": window(STEP_SPIKE),
                                                         "context_aware": False}).json()
        assert body["events"] and {e["provenance"]["model_id"] for e in body["events"]} == {energy}
    finally:
        client.post(f"/v1/models/{active[('threshold', True)]['model_id']}/activate")


def test_overlapping_windows_report_an_incident_once(client, active, env):
    first = client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": window(STEP_SPIKE)}).json()
    spike = [e for e in first["events"] if e["anomaly_type"] == "UNEXPECTED_CONSUMPTION"
             and pd.Timestamp(e["started_at"]) < STEP_SPIKE[1] and pd.Timestamp(e["ended_at"]) > STEP_SPIKE[0]]
    n_out = env.execute("SELECT count(*) FROM ops.outbox").fetchone()[0]
    later = {"start": "2022-03-20T02:00:00Z", "end": "2022-03-20T10:00:00Z"}   # starts inside the spike
    again = client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": later}).json()
    inside = [e for e in again["events"] if e["anomaly_type"] == "UNEXPECTED_CONSUMPTION"
              and pd.Timestamp(e["started_at"]) < STEP_SPIKE[1]]
    assert inside and {e["id"] for e in inside} <= {e["id"] for e in spike}
    assert env.execute("SELECT count(*) FROM ops.outbox").fetchone()[0] == n_out


def test_no_percentage_against_near_zero_or_negative_net_load():
    """DFAB load is net of PV: a % against -0.38 kW expected is meaningless; state kW instead."""
    n = 8
    idx = pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC")
    f = pd.DataFrame({"load": np.full(n, 1.66)}, index=idx)
    exp = pd.DataFrame({"load": np.full(n, -0.38)}, index=idx)
    scope = Scope("building", None, "electric_power_total", ["load"], None, f)
    stats = {"daily_kwh": 24.0, "load_scale": 1.0, "target_std": {"load": 1.0}}
    (ev,) = events.build(scope=scope, frame=f, expected=exp, rule_masks={}, stats=stats, flags=np.ones(n, bool),
                         scores=np.full(n, 5.0), threshold=1.0, contributions=None, scaled=None, columns=["load"], raw=None,
                         detector="threshold", expected_from={"module": "anomaly-detection"}, window_start=idx[0])
    assert ev["anomaly_type"] == "UNEXPECTED_CONSUMPTION" and ev["deviation_pct"] is None
    assert "2.04 kW higher than expected" in ev["explanation"]["summary"] and "%" not in ev["explanation"]["summary"]
    assert ev["wasted_kwh"] == pytest.approx(2.04 * 2)


# ---------------------------------------------------------------- review of PR #3
def _part(start, hours, kind="UNEXPECTED_CONSUMPTION", obs=5.0, exp=1.0, waste=None, sev="LOW"):
    s = pd.Timestamp(start)
    return {"anomaly_type": kind, "severity": sev, "started_at": s, "ended_at": s + pd.Timedelta(hours=hours),
            "observed_kw": obs, "expected_kw": exp, "wasted_kwh": (obs - exp) * hours if waste is None else waste,
            "context": {}, "zone_id": None, "source": "detector",
            "explanation": {"summary": "x", "expected_from": {"module": "anomaly-detection"},
                            "evidence": [{"factor": "anomaly_score", "value": 9.0, "unit": None, "effect": "e"},
                                         {"factor": "observed_load", "value": obs, "unit": "kW", "effect": "e"}]},
            "rating": {"daily_kwh": 240.0, "dev_floor": 0.05}}


def test_merge_combines_waste_span_and_severity_of_the_parts():
    first = _part("2022-03-20T00:00Z", 3)                      # 12 kWh, LOW on its own
    m = events.merge([first], _part("2022-03-20T03:00Z", 3))   # touching continuation
    assert m["wasted_kwh"] == pytest.approx(24.0) and m["ended_at"] == pd.Timestamp("2022-03-20T06:00Z")
    assert m["observed_kw"] == pytest.approx(5.0) and m["deviation_pct"] == pytest.approx(400.0)
    assert m["severity"] == "CRITICAL" and "6 h" in m["explanation"]["summary"]
    assert m["explanation"]["evidence"][1]["effect"] == "mean load over 6 h"
    # an overlapping re-detection adds only the hours outside the stored span; never lowers severity
    m = events.merge([_part("2022-03-20T00:00Z", 4, sev="HIGH")], _part("2022-03-20T02:00Z", 4, obs=3.0, exp=1.0))
    assert m["wasted_kwh"] == pytest.approx(16.0 + 4.0) and m["severity"] in ("HIGH", "CRITICAL")
    assert m["observed_kw"] == pytest.approx((5.0 * 4 + 3.0 * 2) / 6, abs=1e-3)
    # the higher-priority type wins; a sensor fault carries no waste
    m = events.merge([_part("2022-03-20T00:00Z", 2, kind="OTHER", obs=1.0, exp=1.0)],
                     _part("2022-03-20T02:00Z", 2, kind="HVAC_INEFFICIENCY"))
    assert m["anomaly_type"] == "HVAC_INEFFICIENCY"
    assert events.merge([_part("2022-03-20T00:00Z", 2)], _part("2022-03-20T02:00Z", 2, kind="SENSOR_FAULT"))[
        "wasted_kwh"] is None


def _spike_events(env):
    return env.execute("""SELECT id::text, anomaly_type, status, started_at, ended_at, wasted_kwh, severity, note
                            FROM anom.event WHERE building_id = 'b-unit' AND started_at < %s AND ended_at > %s
                           ORDER BY started_at""", (STEP_SPIKE[1].to_pydatetime(), STEP_SPIKE[0].to_pydatetime())).fetchall()


def _detect(client, start, end):
    r = client.post("/v1/anomalies/detect", json={"building_id": "b-unit", "window": {"start": start, "end": end}})
    assert r.status_code == 200, r.text
    return r.json()["events"]


def test_chunked_windows_store_one_incident_with_its_full_waste(client, active, env):
    env.execute("DELETE FROM anom.event WHERE building_id = 'b-unit'")
    n_out = env.execute("SELECT count(*) FROM ops.outbox").fetchone()[0]
    _detect(client, "2022-03-19T20:00:00Z", "2022-03-20T03:00:00Z")
    (part,) = [r for r in _spike_events(env) if r[1] == "UNEXPECTED_CONSUMPTION"]
    _detect(client, "2022-03-20T03:00:00Z", "2022-03-20T10:00:00Z")
    rows = [r for r in _spike_events(env) if r[1] == "UNEXPECTED_CONSUMPTION"]
    assert len(rows) == 1 and rows[0][0] == part[0]
    _, _, status, start, end, waste, sev, _ = rows[0]
    assert status == "OPEN" and start <= STEP_SPIKE[0] + pd.Timedelta(minutes=15) and end >= STEP_SPIKE[1]
    assert waste > part[5] * 1.6 and waste > 25          # both halves of the 6 kW x 6 h spike
    assert sev in ("HIGH", "CRITICAL")
    announced = env.execute("SELECT count(*) FROM ops.outbox WHERE payload ->> 'anomaly_id' = %s", (part[0],)).fetchone()[0]
    assert announced == 1 and env.execute("SELECT count(*) FROM ops.outbox").fetchone()[0] - n_out >= 1


def test_a_continuation_of_another_detector_type_is_the_same_incident(client, active, env):
    env.execute("DELETE FROM anom.event WHERE building_id = 'b-unit'")
    _detect(client, "2022-03-19T20:00:00Z", "2022-03-20T03:00:00Z")
    (part,) = [r for r in _spike_events(env) if r[1] == "UNEXPECTED_CONSUMPTION"]
    env.execute("UPDATE anom.event SET anomaly_type = 'OTHER' WHERE id = %s", (part[0],))   # typed differently before
    _detect(client, "2022-03-20T03:00:00Z", "2022-03-20T10:00:00Z")
    rows = _spike_events(env)
    assert [r[0] for r in rows if r[2] == "OPEN"] == [part[0]] and rows[0][1] == "UNEXPECTED_CONSUMPTION"


def test_closed_events_are_never_extended(client, active, env):
    env.execute("DELETE FROM anom.event WHERE building_id = 'b-unit'")
    _detect(client, "2022-03-19T20:00:00Z", "2022-03-20T03:00:00Z")
    (part,) = [r for r in _spike_events(env) if r[1] == "UNEXPECTED_CONSUMPTION"]
    assert client.patch(f"/v1/anomalies/{part[0]}", json={"status": "RESOLVED"}).status_code == 200
    after = _detect(client, "2022-03-20T03:00:00Z", "2022-03-20T10:00:00Z")
    rows = {r[0]: r for r in _spike_events(env)}
    assert rows[part[0]][2] == "RESOLVED" and rows[part[0]][4] == part[4]   # unchanged
    new = [e for e in after if e["anomaly_type"] == "UNEXPECTED_CONSUMPTION" and e["id"] != part[0]]
    assert new and new[0]["status"] == "OPEN" and pd.Timestamp(new[0]["started_at"]) == pd.Timestamp("2022-03-20T03:00Z")


def test_a_detection_bridging_two_events_merges_them(client, active, env):
    env.execute("DELETE FROM anom.event WHERE building_id = 'b-unit'")
    _detect(client, "2022-03-19T20:00:00Z", "2022-03-20T01:30:00Z")
    _detect(client, "2022-03-20T04:00:00Z", "2022-03-20T10:00:00Z")
    a, b = [r for r in _spike_events(env) if r[1] == "UNEXPECTED_CONSUMPTION"]
    out = _detect(client, "2022-03-20T01:30:00Z", "2022-03-20T04:00:00Z")
    rows = {r[0]: r for r in _spike_events(env)}
    assert rows[a[0]][2] == "OPEN" and rows[a[0]][4] >= STEP_SPIKE[1]
    assert rows[b[0]][2] == "RESOLVED" and a[0] in rows[b[0]][7]
    assert rows[a[0]][5] > a[5] + b[5]                       # a's, the bridge's and b's waste
    assert b[0] not in {e["id"] for e in out}
    open_ = [r for r in rows.values() if r[2] == "OPEN" and r[1] == "UNEXPECTED_CONSUMPTION"]
    assert [r[0] for r in open_] == [a[0]]


def test_status_change_refuses_a_concurrent_change(client, active, env, monkeypatch):
    env.execute("DELETE FROM anom.event WHERE building_id = 'b-unit'")
    (e, *_) = _detect(client, "2022-03-19T20:00:00Z", "2022-03-20T03:00:00Z")
    stale = detect._get
    def read_then_someone_else_writes(conn, anomaly_id):
        row = stale(conn, anomaly_id)
        env.execute("UPDATE anom.event SET status = 'RESOLVED' WHERE id = %s", (anomaly_id,))
        return row
    monkeypatch.setattr(detect, "_get", read_then_someone_else_writes)
    r = client.patch(f"/v1/anomalies/{e['id']}", json={"status": "FALSE_POSITIVE"})
    assert r.status_code == 409 and r.json()["code"] == "CONFLICT"
    assert env.execute("SELECT status FROM anom.event WHERE id = %s", (e["id"],)).fetchone()[0] == "RESOLVED"


def test_heating_valves_reach_the_rules_and_shared_valves_are_not_heating():
    from anomaly.data import WEATHER_TYPES, _zone_summary
    from anomaly.features import WEATHER
    assert set(WEATHER) <= set(WEATHER_TYPES)          # every weather input the features use is loaded
    idx = pd.date_range("2022-01-01", periods=8, freq="15min", tz="UTC")
    both = pd.DataFrame({"heating_valve_position": 0.6, "cooling_valve_position": 0.7}, index=idx)
    out = _zone_summary({"z": both}, idx)
    assert {"heating_valve", "cooling_valve"} <= set(out.columns)
    f = _frame(8).join(out)
    assert rules.masks(f, ["load"], {"target_std": {}}, "electric_power_total")["simultaneous_heat_cool"].all()
    shared = _zone_summary({"z": pd.DataFrame({"valve_position": 0.9}, index=idx)}, idx)
    assert "heating_valve" not in shared and "valve_mean" in shared


def test_benchmark_refuses_runs_with_other_timestamps():
    idx = pd.date_range("2018-01-01", periods=10, freq="15min", tz="UTC")
    frames = {"clean": pd.DataFrame({"load": 1.0}, index=idx), "fault": pd.DataFrame({"load": 1.0}, index=idx[:-1])}
    with pytest.raises(ApiError) as exc:
        benchmark._aligned(frames, "clean")
    assert exc.value.code == "VALIDATION_FAILED"
    assert benchmark._aligned({"clean": frames["clean"], "same": frames["clean"].copy()}, "clean").equals(idx)


# ---------------------------------------------------------------- final review of PR #3 (majors)
def test_ablation_input_sets_separate_context_from_hvac_channels():
    from anomaly.features import INPUT_SETS
    idx = pd.date_range("2022-01-01", periods=600, freq="15min", tz="UTC")
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"load": rng.normal(2, 0.3, 600), "outdoor_temperature": rng.normal(10, 3, 600),
                      "occupied": (rng.random(600) > 0.5).astype(float), "valve_mean": rng.random(600),
                      "zone_temperature": rng.normal(21, 1, 600)}, index=idx)
    train = np.arange(600) < 400
    cols = {k: FeatureBuilder(["load"], k != "ENERGY_ONLY", "UTC", k).fit(f, train).columns for k in INPUT_SETS}
    hvac, ctx = {"valve_mean", "zone_temperature"}, {"outdoor_temperature", "occupied", "hour_sin", "load_resid"}
    assert hvac | ctx <= set(cols["CONTEXT"]) and not (hvac | ctx) & set(cols["ENERGY_ONLY"])
    assert ctx <= set(cols["CONTEXT_NO_HVAC"]) and not hvac & set(cols["CONTEXT_NO_HVAC"])
    assert hvac <= set(cols["HVAC_NO_CONTEXT"]) and not ctx & set(cols["HVAC_NO_CONTEXT"])
    # the served sets are unchanged by the ablation code: context = energy + residual + context + HVAC + calendar
    assert cols["CONTEXT"][:4] == ["load", "load_diff", "load_mean_1h", "load_std_1h"] and cols["CONTEXT"][4] == "load_resid"
    assert FeatureBuilder(["load"], True, "UTC").inputs == "CONTEXT"
    with pytest.raises(ValueError):
        FeatureBuilder(["load"], True, "UTC", "WEATHER_ONLY")


def test_setpoint_unmet_ignores_recovery_after_a_setback():
    from anomaly.data import _zone_summary
    idx = pd.date_range("2022-01-01", periods=48, freq="15min", tz="UTC")
    setpoint = pd.Series(np.r_[np.full(8, 17.0), np.full(40, 21.0)], index=idx)          # setback ends at step 8
    recovering = pd.Series(np.r_[np.full(8, 17.0), np.linspace(17.0, 21.0, 8), np.full(32, 21.0)], index=idx)  # 2 h
    stuck = pd.Series(np.r_[np.full(8, 17.0), np.full(40, 18.5)], index=idx)                # stays 2.5 K short
    valve = pd.Series(1.0, index=idx)
    def unmet(temp):
        z = pd.DataFrame({"zone_air_temperature": temp, "zone_setpoint": setpoint, "valve_position": valve})
        return _zone_summary({"z": z}, idx)["setpoint_unmet_zones"]
    # nothing in the 2 h after the setpoint change; afterwards only the zone still off setpoint
    assert unmet(recovering).sum() == 0
    flagged = unmet(stuck)
    assert flagged.iloc[:16].sum() == 0 and flagged.iloc[16:].eq(1).all()


# ---------------------------------------------------------------- scientific validation of the DFAB scoring run
def _rule_case(n=96, flagged=(40, 41), rule_steps=slice(0, 96), resid=None):
    idx = pd.date_range("2022-08-01", periods=n, freq="15min", tz="UTC")
    exp = pd.DataFrame({"load": np.full(n, -4.0)}, index=idx)
    f = pd.DataFrame({"load": exp["load"] + (0.1 if resid is None else resid)}, index=idx)
    scope = Scope("building", None, "electric_power_total", ["load"], None, f)
    stats = {"daily_kwh": 24.0, "load_scale": 1.0, "target_std": {"load": 1.0}, "negative_share": 0.3}
    rule = np.zeros(n, bool)
    rule[rule_steps] = True
    flags = np.zeros(n, bool)
    flags[list(flagged)] = True
    cols = ["hvac_power_diff", "hvac_power_std_1h", "load_resid"]
    contrib = np.tile([0.5, 0.3, 0.2], (n, 1))
    raw = pd.DataFrame(0.0, index=idx, columns=cols)
    return events.build(scope=scope, frame=f, expected=exp, rule_masks={"setpoint_unmet": rule}, stats=stats,
                        flags=flags, scores=np.where(flags, 3.0, 0.1), threshold=1.0, contributions=contrib,
                        scaled=np.zeros((n, 3)), columns=cols, raw=raw, detector="autoencoder",
                        expected_from={"module": "anomaly-detection"}, window_start=idx[0])


def test_a_short_alarm_never_hides_a_multi_day_rule_incident():
    """DFAB 2022-08-03: a 30-min detector alarm inside a 108-h setpoint_unmet run used to drop the run."""
    (ev,) = _rule_case()
    assert ev["source"] == "rule:setpoint_unmet" and ev["anomaly_type"] == "HVAC_INEFFICIENCY"
    assert (ev["ended_at"] - ev["started_at"]) == pd.Timedelta(hours=24) and ev["severity"] == "HIGH"
    factors = [x["factor"] for x in ev["explanation"]["evidence"]]
    assert "anomaly_score" in factors and "main_driver" in factors   # the alarm is evidence of the incident
    # a detector event that spans the whole rule run reports it alone, with the rule as evidence
    (ev,) = _rule_case(flagged=range(30, 50), rule_steps=slice(32, 44))
    assert ev["source"] == "detector" and ev["rules"] == ["setpoint_unmet"]


def test_summary_names_the_main_driver_and_net_meter_waste():
    """The 12:00 DFAB alarm was the cooling stopping, not net load; waste on a net-of-PV meter is ambiguous."""
    (ev,) = _rule_case(rule_steps=slice(0, 0))
    s = ev["explanation"]["summary"]
    assert "reacted mainly to HVAC power (80% of the anomaly score: step change, 1-h variability)" in s
    assert "net export 3.90 kW observed vs 4.00 kW expected" in s
    assert "more net import than the reference" in s and "cannot tell them apart" in s
    assert ev["explanation"]["evidence"][1]["factor"] == "main_driver"


def test_waste_is_net_over_the_event_so_noise_does_not_accumulate():
    """Summing only positive residuals made a zero-mean residual look like waste growing with duration."""
    noise = np.tile([0.5, -0.5], 48)
    (ev,) = _rule_case(flagged=(), resid=noise)
    assert ev["wasted_kwh"] in (None, 0.0) and ev["severity"] == "HIGH"   # HIGH from the 24-h HVAC rule alone

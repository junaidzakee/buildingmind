"""S4 milestone 1: per-zone RC thermal models, baselines, protocol and service envelope."""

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

from tests.conftest import BAD_SP, BAD_T, QUALITY4_T, REPO, SPLIT, TRUE_1R, TRUE_2R

CONTRACTS = REPO / "contracts" / "openapi"


def _schema(name: str, file: str = "common.v1.yaml"):
    docs = {f: yaml.safe_load((CONTRACTS / f).read_text()) for f in ("common.v1.yaml", "digital-twin.v1.yaml")}
    registry = Registry().with_resources([(f, Resource.from_contents(d, default_specification=DRAFT202012))
                                          for f, d in docs.items()])
    return Draft202012Validator({"$ref": f"{file}#/components/schemas/{name}"}, registry=registry)


def _row(admin, model_id):
    return admin.execute("SELECT metrics, status, artefact_uri FROM ml.model WHERE id = %s", (model_id,)).fetchone()


# ---------------------------------------------------------------- model fitting (unit level)

def _frame(n=96 * 30, kind="mixed", p=None, seed=1):
    from twin import rc
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC")
    day = np.arange(n) / 96
    to = 15 + 10 * np.sin(2 * np.pi * day / 20) + rng.normal(0, 0.3, n)
    i = np.clip(700 * np.sin(np.pi * ((np.arange(n) % 96) / 4 - 6) / 12), 0, None)
    trm = pd.Series(to).rolling(96, min_periods=1).mean().to_numpy()
    u = rng.uniform(0, 1, n)
    p = p or TRUE_1R
    T = np.empty(n)
    t = 20.0
    for k in range(n):
        T[k] = t
        q = u[k] * (p["c"] + p.get("d", 0) * trm[k])
        t = t + p["a"] * (to[k] - t) + p["b"] * i[k] / 1000 + q + p["e"]
    weather = pd.DataFrame({"To": to, "I": i, "Trm": trm}, index=idx)
    zone = pd.DataFrame({"T": T + rng.normal(0, 0.02, n), "u": u, "sp": 21.0}, index=idx)
    return rc.zone_frame(weather, zone)


def test_rc_fit_recovers_known_1r1c_parameters():
    from twin import rc
    f = _frame()
    rows = np.ones(len(f), dtype=bool)
    seg = rc.segments(f, rows, rc.FIT_H, rc.FIT_STRIDE, "mixed")
    fitted = rc.fit("1r1c", "mixed", seg)["params"]
    for k in ("a", "c", "d"):
        assert fitted[k] == pytest.approx(TRUE_1R[k], rel=0.15), k
    assert rc.plausibility("1r1c", "mixed", fitted, [])["plausible"]


def test_runs_never_take_targets_outside_their_split():
    from twin import rc
    f = _frame(n=96 * 10)
    rows = np.zeros(len(f), dtype=bool)
    rows[96:96 * 5] = True                                          # a 4-day "split"
    for H in rc.HORIZONS.values():
        seg = rc.segments(f, rows, H, 1, "mixed")
        assert len(seg) > 0
        assert seg.starts.min() >= 96 and (seg.starts + H).max() <= 96 * 5 - 1
        # targets equal the measured temperatures after the start, step by step
        k = seg.starts[0]
        np.testing.assert_allclose(seg.Y[0], f["T"].to_numpy()[k + 1:k + 1 + H])


def test_runs_with_missing_inputs_are_left_out_not_filled():
    from twin import rc
    f = _frame(n=96 * 6)
    f.iloc[200, f.columns.get_loc("u")] = np.nan
    seg = rc.segments(f, np.ones(len(f), dtype=bool), 24, 1, "mixed")
    assert not np.isnan(seg.u).any()
    assert not ((seg.starts <= 200) & (seg.starts + 24 > 200)).any()


def test_cooling_only_valve_can_only_cool():
    from twin import rc
    p = {"a": 0.02, "b": 0.4, "c": -0.1, "d": 0.0, "e": 0.02}
    f = _frame(p=p)
    seg = rc.segments(f, np.ones(len(f), dtype=bool), rc.FIT_H, rc.FIT_STRIDE, "cooling")
    fitted = rc.fit("1r1c", "cooling", seg)["params"]
    assert fitted["c"] <= 0 and fitted["d"] == 0.0
    assert fitted["c"] == pytest.approx(-0.1, rel=0.2)


def test_selection_prefers_plausible_then_simple():
    from twin.training import select
    assert select({"1r1c": 0.100, "2r2c": 0.099}, {"1r1c": True, "2r2c": True}) == "1r1c"     # < 2 % better
    assert select({"1r1c": 0.100, "2r2c": 0.090}, {"1r1c": True, "2r2c": True}) == "2r2c"
    assert select({"1r1c": 0.100, "2r2c": 0.050}, {"1r1c": True, "2r2c": False}) == "1r1c"    # implausible loses
    assert select({"1r1c": 0.100, "2r2c": 0.090}, {"1r1c": False, "2r2c": False}) == "2r2c"   # none plausible


def test_plausibility_flags_unphysical_models():
    from twin import rc
    good = {"a": 0.02, "b": 0.4, "c": 0.15, "d": -0.01, "e": 0.0}
    assert rc.plausibility("1r1c", "mixed", good, [])["plausible"]
    wrong_valve = {**good, "c": -0.15, "d": 0.0}                   # cools in cold weather
    assert not rc.plausibility("1r1c", "mixed", wrong_valve, [])["plausible"]
    too_fast = {**good, "a": 0.5}                                   # 0.5 h time constant
    assert not rc.plausibility("1r1c", "mixed", too_fast, [])["plausible"]
    no_sun = {**good, "b": 0.0}
    assert not rc.plausibility("1r1c", "mixed", no_sun, [])["plausible"]
    assert not rc.plausibility("1r1c", "mixed", good, ["a"])["plausible"]


# ---------------------------------------------------------------- training and evaluation (real PostgreSQL)

def test_training_fits_every_zone_and_selects_the_generating_structure(env, trained):
    from twin import rc
    r = env.execute("SELECT artefact_uri, artefact_sha256, metrics FROM ml.model WHERE id = %s", (trained["model_id"],)).fetchone()
    from bm_common.settings import get_settings
    import joblib
    bundle = joblib.load(get_settings().artefact_root / r[0])
    assert set(bundle["zones"]) == {"z-1r", "z-2r", "z-nov"}
    assert bundle["zones"]["z-2r"]["structure"] == "2r2c"
    assert bundle["zones"]["z-1r"]["kind"] == "mixed" and bundle["zones"]["z-nov"]["kind"] is None
    for z, p in bundle["zones"].items():
        assert p["plausibility"]["plausible"], (z, p["plausibility"], p["params"])
        assert p["selection"]["criterion"] == "mean validation RMSE of 1h, 6h and 24h simulations"
    # 1R1C zone: parameters close to the generating ones (closed-loop data)
    p1 = bundle["zones"]["z-1r"]["fits"]["1r1c"]["params"]
    assert p1["a"] == pytest.approx(TRUE_1R["a"], rel=0.25)
    assert -p1["c"] / p1["d"] == pytest.approx(15.0, abs=2.0)          # switch-over temperature
    p2 = bundle["zones"]["z-2r"]["params"]                               # 2R2C zone, mass state from the warm-up
    for k in ("a", "f", "g", "c"):
        assert p2[k] == pytest.approx(TRUE_2R[k], rel=0.25), k
    m = r[2]
    for h in rc.HORIZONS:
        assert m[f"val_selected_rmse_{h}"] < m[f"val_persistence_rmse_{h}"], h
    assert m["val_selected_rmse_24h"] < 0.5
    assert m["zones_plausible"] == 3.0
    assert m["val_hvac_sign_agreement"] > 0.9
    assert not any(k.startswith("test_") for k in m)                     # test untouched by training
    # the gap-filled day (5 K off) is reported and never scored as a target
    assert m["z-2r_val_gap_filled_share"] == pytest.approx(96 / (21 * 96), rel=0.05)
    assert m["z-2r_val_selected_rmse_24h"] < 0.3
    # per-zone validation metrics carry MAE and run counts, as test metrics do
    for h in rc.HORIZONS:
        assert m[f"z-2r_val_selected_mae_{h}"] <= m[f"z-2r_val_selected_rmse_{h}"]
        assert m[f"z-2r_val_runs_{h}"] > 0


def test_training_reads_nothing_after_validation(env, monkeypatch):
    from twin import data, training
    seen = []
    real = data.load

    def spy(conn, info, start, end):
        seen.append(end)
        return real(conn, info, start, end)
    monkeypatch.setattr(training, "load", spy)
    with pytest.raises(Exception):
        training.train({"building_id": "b-short", "algorithm": "rc"})   # fails later; the window is what matters
    assert seen and all(e <= pd.Timestamp(SPLIT["validation"]["end"]) for e in seen)


def test_implausible_and_bad_quality_readings_are_dropped_and_counted(env):
    from bm_common import db
    from twin.data import building_info, filter_report, load
    with db.connect() as conn:
        info = building_info(conn, "b-twin")
        loaded = load(conn, info, pd.Timestamp("2022-01-19T00:00:00Z"), pd.Timestamp("2022-01-24T00:00:00Z"))
        report = filter_report(conn, info)
    z = loaded.zones["z-1r"]
    assert np.isnan(z.loc[BAD_T, "T"]) and np.isnan(z.loc[QUALITY4_T, "T"]) and np.isnan(z.loc[BAD_SP, "sp"])
    assert np.isfinite(z.loc[BAD_T + pd.Timedelta("15min"), "T"])
    dropped = {(r["point_type"], r["status"]): r["rows"] for r in report if r["split"] == "train"}
    assert dropped[("zone_air_temperature", "implausible")] == 1
    assert dropped[("zone_air_temperature", "quality")] == 1
    assert dropped[("zone_setpoint", "implausible")] == 1


def test_zone_with_too_little_data_is_skipped_with_a_reason(env):
    from bm_common.problems import ApiError
    from twin import training
    with pytest.raises(ApiError) as exc:
        training.train({"building_id": "b-short", "algorithm": "rc"})
    assert exc.value.code == "VALIDATION_FAILED" and "training runs" in exc.value.detail


def test_missing_outdoor_temperature_is_a_capability_error(env):
    from bm_common.problems import ApiError
    from twin import training
    with pytest.raises(ApiError) as exc:
        training.train({"building_id": "b-novalue", "algorithm": "rc"})
    assert exc.value.code == "CAPABILITY_MISSING"


def test_twin_model_row_holds_envelope_and_validation(env, trained):
    r = env.execute("SELECT backend, version, validation_metrics, training_envelope FROM twin.twin_model WHERE id = %s",
                    (trained["model_id"],)).fetchone()
    assert r[0] == "DATA_DRIVEN" and r[1] == trained["version"]
    assert r[3]["z-1r"]["air_temperature_degc"][1] < 40          # the 48 degC fault is not in the envelope
    assert r[2]["structures"]["z-2r"] == "2r2c" and "test" not in r[2]


def test_test_split_is_scored_once(env, trained):
    from bm_common.problems import ApiError
    from twin import training
    out = training.evaluate([trained["model_id"]], "test")["results"][0]["metrics"]
    assert out["test_selected_rmse_24h"] < out["test_persistence_rmse_24h"]
    assert out["test_runs_24h"] > 0
    with pytest.raises(ApiError) as exc:
        training.evaluate([trained["model_id"]], "test")
    assert exc.value.code == "CONFLICT"
    m = _row(env, trained["model_id"])[0]
    assert m["test_scored_at"]
    vm = env.execute("SELECT validation_metrics FROM twin.twin_model WHERE id = %s", (trained["model_id"],)).fetchone()[0]
    assert "test" in vm
    # validation may be re-scored; it never stamps test
    training.evaluate([trained["model_id"]], "validation")


def test_concurrent_test_scoring_rereads_the_row_after_locking(env, pg, trained):
    """A test evaluation waiting on the row lock sees the stamp the first one wrote and is refused."""
    import threading
    import time
    import psycopg
    from psycopg.types.json import Jsonb
    from bm_common.problems import ApiError
    from twin import training
    model_id = trained["model_id"]
    env.execute("UPDATE ml.model SET metrics = metrics - 'test_scored_at' WHERE id = %s", (model_id,))  # as if unscored
    holder = psycopg.connect(host=pg["host"], port=pg["port"], user="postgres", password="postgres",
                             dbname="buildingmind")
    holder.execute("SELECT 1 FROM ml.model WHERE id = %s FOR UPDATE", (model_id,))
    outcome: dict = {}

    def run():
        try:
            training.evaluate([model_id], "test")
            outcome["result"] = "scored"
        except ApiError as e:
            outcome["result"] = e.code
    t = threading.Thread(target=run)
    t.start()
    for _ in range(100):                       # wait until the evaluation blocks on the row lock
        waiting = env.execute("""SELECT count(*) FROM pg_stat_activity WHERE usename = 'bm_twin'
                                 AND wait_event_type = 'Lock'""").fetchone()[0]
        if waiting:
            break
        time.sleep(0.05)
    assert waiting, "evaluation never waited on the lock"
    holder.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s",
                   (Jsonb({"test_scored_at": "2026-01-01T00:00:00+00:00"}), model_id))
    holder.commit()
    holder.close()
    t.join(timeout=60)
    assert outcome["result"] == "CONFLICT"
    assert _row(env, model_id)[0]["test_scored_at"] == "2026-01-01T00:00:00+00:00"   # not overwritten


def test_tampered_artefact_is_refused(env, trained):
    from bm_common import registry
    from bm_common.problems import ApiError
    from bm_common.settings import get_settings
    from twin import training
    uri = _row(env, trained["model_id"])[2]
    path = Path(get_settings().artefact_root) / uri
    original = path.read_bytes()
    try:
        path.write_bytes(original + b"x")
        registry.clear_cache()
        with pytest.raises(ApiError) as exc:
            training.evaluate([trained["model_id"]], "validation")
        assert exc.value.code == "MODEL_NOT_READY"
    finally:
        path.write_bytes(original)
        registry.clear_cache()


# ---------------------------------------------------------------- service envelope and lifecycle API

@pytest.fixture()
def client(env):
    from twin.main import app
    return TestClient(app)


def test_trainings_in_the_same_second_get_distinct_versions(client, env, monkeypatch):
    """Two concurrent trainings of one building, with the clock frozen to one second, both register."""
    import threading
    from datetime import datetime, timezone
    from twin import training

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(training, "datetime", Frozen)
    results, errors = [], []

    def run():
        try:
            results.append(training.train({"building_id": "b-twin", "algorithm": "rc"}))
        except Exception as e:  # noqa: BLE001 - reported below
            errors.append(repr(e))
    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert not errors, errors
    ids = [r["model_id"] for r in results]
    versions = [r["version"] for r in results]
    assert len(set(versions)) == 2 and all(v.startswith("rc-20260101120000-") for v in versions)
    # registration: model, training run and twin row each exist once per model, artefacts apart
    for model_id, version in zip(ids, versions):
        m = env.execute("SELECT status, version, artefact_uri FROM ml.model WHERE id = %s", (model_id,)).fetchone()
        assert m[0] == "READY" and m[1] == version and model_id in m[2]
        assert env.execute("SELECT count(*) FROM ml.training_run WHERE model_id = %s", (model_id,)).fetchone()[0] == 1
        assert env.execute("SELECT version FROM twin.twin_model WHERE id = %s", (model_id,)).fetchone()[0] == version
    # activation: one ACTIVE model per building; activating the other demotes the first
    assert client.post(f"/v1/models/{ids[0]}/activate").json()["status"] == "ACTIVE"
    assert client.post(f"/v1/models/{ids[1]}/activate").json()["status"] == "ACTIVE"
    st = dict(env.execute("SELECT id::text, status FROM ml.model WHERE id = ANY(%s::uuid[])", (ids,)).fetchall())
    assert st == {ids[0]: "READY", ids[1]: "ACTIVE"}
    assert env.execute("""SELECT count(*) FROM ml.model WHERE module = 'digital-twin' AND building_id = 'b-twin'
                          AND status = 'ACTIVE'""").fetchone()[0] == 1
    # audit: neither was test-scored by training
    assert all(not _row(env, i)[0].get("test_scored_at") for i in ids)
    env.execute("UPDATE ml.model SET status = 'RETIRED' WHERE id = ANY(%s::uuid[])", (ids,))


def test_service_envelope(client):
    assert client.get("/health").json() == {"status": "UP"}
    assert client.get("/ready").json()["checks"]["database"] == "UP"
    info = client.get("/v1/info").json()
    assert info["service"] == "digital-twin" and info["contract_version"] == "1.1.0"
    assert "zone_air_temperature" in info["required_capabilities"]
    assert client.get("/metrics").status_code == 200


@pytest.mark.parametrize("body,field", [
    ({"building_id": "b-twin", "algorithm": "rc"}, "dataset_id"),
    ({"dataset_id": "twinsyn", "building_id": "b-twin", "algorithm": "xgboost"}, "algorithm"),
    ({"dataset_id": "twinsyn", "building_id": "b-twin", "algorithm": "rc", "config": {"lr": 1}}, "config.lr"),
    ({"dataset_id": "twinsyn", "building_id": "b-twin", "algorithm": "rc", "config": {"structures": ["3r3c"]}},
     "config.structures"),
    ({"dataset_id": "twinsyn", "building_id": "b-twin", "algorithm": "rc", "split": "test"}, "split"),
])
def test_train_request_validation(client, body, field):
    r = client.post("/v1/models/train", json=body)
    assert r.status_code == 400 and r.headers["content-type"].startswith("application/problem+json")
    problem = r.json()
    assert problem["code"] == "VALIDATION_FAILED"
    assert field in json.dumps(problem)


def test_train_unknown_building_is_404(client):
    r = client.post("/v1/models/train", json={"dataset_id": "twinsyn", "building_id": "b-none", "algorithm": "rc"})
    assert r.status_code == 404


def test_train_job_runs_through_the_worker_and_models_list(client, env):
    from twin import worker
    r = client.post("/v1/models/train", json={"dataset_id": "twinsyn", "building_id": "b-twin", "algorithm": "rc",
                                              "config": {"structures": ["1r1c"]}})
    assert r.status_code == 202 and r.headers["Location"].startswith("/v1/jobs/")
    job_id = r.json()["job_id"]
    from bm_common import jobs
    assert jobs.run_worker(worker.HANDLERS, once=True)
    job = client.get(f"/v1/jobs/{job_id}").json()
    assert job["status"] == "SUCCEEDED", job
    model_id = job["result"]["model_id"]
    models = client.get("/v1/models", params={"building_id": "b-twin"}).json()["models"]
    summary = next(m for m in models if m["model_id"] == model_id)
    errors = list(_schema("ModelSummary").iter_errors(summary))
    assert not errors, errors
    assert summary["feature_set"] == "OUTDOOR_SOLAR_VALVE"
    act = client.post(f"/v1/models/{model_id}/activate")
    assert act.status_code == 200 and act.json()["status"] == "ACTIVE"


def test_evaluate_api_refuses_a_second_test_scoring(client, trained, env):
    from twin import training
    m = _row(env, trained["model_id"])[0]
    if not m.get("test_scored_at"):
        training.evaluate([trained["model_id"]], "test")
    r = client.post("/v1/evaluate", json={"model_ids": [trained["model_id"]], "split": "test"})
    assert r.status_code == 409 and r.json()["code"] == "CONFLICT"
    bad = client.post("/v1/evaluate", json={"model_ids": [trained["model_id"]], "split": "train"})
    assert bad.status_code == 400


def test_contract_examples_cover_unavailable_energy():
    """Contract 1.1.0: a building without an HVAC meter reports null energy with basis UNAVAILABLE."""
    doc = yaml.safe_load((CONTRACTS / "digital-twin.v1.yaml").read_text())
    example = doc["paths"]["/v1/twin/scenarios"]["post"]["responses"]["200"]["content"]["application/json"]["examples"][
        "no_energy_meter"]["value"]
    v = _schema("ScenarioResult", "digital-twin.v1.yaml")
    assert not list(v.iter_errors(example))
    assert example["result"]["energy_basis"] == "UNAVAILABLE" and example["result"]["energy_kwh"] is None
    bad = {**example, "result": {**example["result"], "energy_basis": "GUESSED"}}
    assert list(v.iter_errors(bad))

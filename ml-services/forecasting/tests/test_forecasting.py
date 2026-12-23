"""S1 forecasting against a real PostgreSQL: features, training, registry, API, jobs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from bm_common import jobs
from bm_common.metrics import mape, mase, regression_report, smape
from bm_common.problems import ApiError
from forecasting import algorithms, features, intervals, training, worker
from tests.conftest import REPO

OPENAPI = REPO / "contracts" / "openapi"


def assert_contract(body, ref: str):
    docs = {p.resolve().as_uri(): yaml.safe_load(p.read_text()) for p in OPENAPI.glob("*.v1.yaml")}
    reg = Registry().with_resources([(u, Resource.from_contents(d, default_specification=DRAFT202012)) for u, d in docs.items()])
    file, _, frag = ref.partition("#")
    errors = list(Draft202012Validator({"$ref": f"{(OPENAPI / file).resolve().as_uri()}#{frag}"}, registry=reg).iter_errors(body))
    assert not errors, [e.message for e in errors[:5]]


# ---------------------------------------------------------------- pure functions
def test_metrics_handle_zero_and_naive():
    y, p = np.array([0.0, 2.0, 4.0]), np.array([0.5, 2.0, 5.0])
    assert mape(y, p) == pytest.approx(12.5)          # the zero is excluded
    assert np.isnan(smape([0, 0], [0, 0]))             # all-zero pairs are skipped, no division by zero
    assert smape([1.0, 0.0], [1.0, 0.0]) == 0.0 and smape([2.0], [0.0]) == pytest.approx(200.0)
    assert mase(y, p, [0, 0, 0]) == pytest.approx(0.5 / 2.0)
    assert regression_report(y, p)["n"] == 3


def test_features_align_target_and_lags():
    idx = pd.date_range("2022-01-03T00:00Z", periods=800, freq="15min")
    frame = pd.DataFrame({"electric_power_total": np.arange(800, dtype=float)}, index=idx)
    fs = features.build(frame, "electric_power_total", 60, "ENERGY_ONLY", "UTC", set())
    t = idx[700]
    assert fs.y[t] == 704 and fs.X.at[t, "lag_0"] == 700 and fs.X.at[t, "lag_3"] == 697
    assert fs.X.at[t, "same_time_yesterday"] == 704 - 96 and fs.naive[t] == 704 - 96
    assert fs.X.at[t, "same_time_last_week"] == 704 - 672


def test_features_report_missing_capabilities():
    idx = pd.date_range("2022-01-03T00:00Z", periods=10, freq="15min")
    frame = pd.DataFrame({"electric_power_total": 1.0}, index=idx)
    with pytest.raises(ApiError) as e:
        features.build(frame, "electric_power_total", 15, "ENERGY_WEATHER", "UTC", set())
    assert e.value.code == "CAPABILITY_MISSING"
    frame["outdoor_temperature"] = 5.0
    with pytest.raises(ApiError) as e:
        features.build(frame, "electric_power_total", 15, "ENERGY_WEATHER_OCCUPANCY", "UTC", set())
    assert e.value.code == "CAPABILITY_MISSING"


# ---------------------------------------------------------------- training and registry
@pytest.fixture(scope="module")
def trained(pg, tmp_path_factory):
    """Trains the ablation pair once: energy-only vs full context, XGBoost, all horizons."""
    import os
    os.environ.update({"BM_DB_HOST": pg["host"], "BM_DB_PORT": str(pg["port"]), "BM_DB_USER": "bm_forecasting",
                       "BM_DB_PASSWORD": "forecasting-test", "BM_AUTH_ENABLED": "false",
                       "BM_ARTEFACT_ROOT": str(tmp_path_factory.getbasetemp() / "artefacts")})
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    out = {}
    for ctx in ("ENERGY_ONLY", "ENERGY_WEATHER_OCCUPANCY"):
        out[ctx] = training.train({"building_id": "b-syn", "algorithm": "xgboost",
                                   "config": {"target": "electric_power_total", "context_set": ctx}})
    return out


def test_training_registers_models_with_metrics(trained, env):
    full = trained["ENERGY_WEATHER_OCCUPANCY"]
    assert full["status"] == "READY" and full["module"] == "forecasting" and full["feature_set"] == "ENERGY_WEATHER_OCCUPANCY"
    for h in (15, 30, 60, 1440):
        for k in ("mae", "rmse", "mape", "r2", "smape", "mase", "cv_rmse"):
            assert f"val_h{h}_{k}" in full["metrics"]
    assert_contract(full, "common.v1.yaml#/components/schemas/ModelSummary")
    row = env.execute("SELECT artefact_uri, length(artefact_sha256), metrics->>'occupancy_source' FROM ml.model WHERE id = %s",
                      (full["model_id"],)).fetchone()
    assert row[1] == 64 and row[2] == "MEASURED_PRESENCE"
    assert env.execute("SELECT count(*) FROM ml.training_run WHERE model_id = %s", (full["model_id"],)).fetchone()[0] == 1


def test_occupancy_context_improves_short_horizons_on_presence_driven_load(trained):
    """Load here follows presence, and presence persists through a working day, so knowing who
    is in now must help the next hour (load lags already reveal much of it, so the gain is modest); day-ahead, presence tomorrow is unknown, so only no harm."""
    only = trained["ENERGY_ONLY"]["metrics"]
    full = trained["ENERGY_WEATHER_OCCUPANCY"]["metrics"]
    assert full["val_h60_mae"] < only["val_h60_mae"]
    assert full["val_h1440_mae"] <= only["val_h1440_mae"] * 1.05
    assert full["val_h15_mase"] < 1.0  # beats the seasonal-naive baseline


def test_validation_errors_are_clear(env):
    with pytest.raises(ApiError) as e:
        training.train({"building_id": "b-syn", "algorithm": "magic", "config": {"horizons": [7]}})
    assert e.value.code == "VALIDATION_FAILED" and {x["field"] for x in e.value.errors} == {"algorithm", "config.horizons"}
    with pytest.raises(ApiError) as e:
        training.train({"building_id": "b-syn", "algorithm": "linear", "config": {"target": "heating_power"}})
    assert e.value.code == "CAPABILITY_MISSING"


# ---------------------------------------------------------------- API
@pytest.fixture()
def client(env):
    from forecasting.main import app
    return TestClient(app)


def test_forecast_needs_active_model_then_serves_contract(client, trained, env):
    req = {"building_id": "b-syn", "target": "electric_power_total", "issue_time": "2022-02-15T08:00:00Z",
           "horizons_min": [15, 1440], "context_set": None, "include_intervals": True, "model_id": None}
    env.execute("UPDATE ml.model SET status = 'READY' WHERE status = 'ACTIVE'")
    r = client.post("/v1/forecasts", json=req)
    assert r.status_code == 409 and r.json()["code"] == "MODEL_NOT_READY"

    activated = client.post(f"/v1/models/{trained['ENERGY_WEATHER_OCCUPANCY']['model_id']}/activate")
    assert activated.status_code == 200 and activated.json()["status"] == "ACTIVE"
    body = client.post("/v1/forecasts", json=req).json()
    assert_contract(body, "forecasting.v1.yaml#/components/schemas/ForecastResponse")
    f15 = body["forecasts"][0]
    assert f15["target_time"] == "2022-02-15T08:15:00Z" and f15["lower"] < f15["value"] < f15["upper"]
    assert body["occupancy_source"] == "MEASURED_PRESENCE" and body["assumptions"]

    by_context = client.post("/v1/forecasts", json=dict(req, context_set="ENERGY_ONLY")).json()
    assert by_context["context_set"] == "ENERGY_ONLY"
    bad = client.post("/v1/forecasts", json=dict(req, horizons_min=[45], target="nope"))
    assert bad.status_code == 400 and {e["field"] for e in bad.json()["errors"]} == {"horizons_min", "target"}
    future = client.post("/v1/forecasts", json=dict(req, issue_time="2030-01-01T00:00:00Z"))
    assert future.status_code == 400


def test_expected_consumption_matches_contract(client, trained):
    client.post(f"/v1/models/{trained['ENERGY_WEATHER_OCCUPANCY']['model_id']}/activate")
    body = client.post("/v1/expected-consumption", json={
        "building_id": "b-syn", "target": "electric_power_total",
        "window": {"start": "2022-02-21T00:00:00Z", "end": "2022-02-21T12:00:00Z"}}).json()
    assert_contract(body, "forecasting.v1.yaml#/components/schemas/ExpectedConsumptionResponse")
    assert len(body["expected"]["values"]) == 48 and body["expected"]["timestamps"][0] == "2022-02-21T00:00:00Z"


def test_tampered_artefact_is_refused(client, trained, env):
    from bm_common.settings import get_settings
    from forecasting import registry
    row = env.execute("SELECT artefact_uri FROM ml.model WHERE id = %s", (trained["ENERGY_ONLY"]["model_id"],)).fetchone()
    path = Path(get_settings().artefact_root) / row[0]
    original = path.read_bytes()
    registry._load.cache_clear()
    try:
        path.write_bytes(original + b"x")
        r = client.post("/v1/forecasts", json={"building_id": "b-syn", "target": "electric_power_total",
                                               "issue_time": "2022-02-15T08:00:00Z", "horizons_min": [15],
                                               "model_id": trained["ENERGY_ONLY"]["model_id"]})
        assert r.status_code == 409 and "checksum" in r.json()["detail"]
    finally:
        path.write_bytes(original)
        registry._load.cache_clear()


def test_train_and_evaluate_jobs_run_through_the_worker(client, env):
    r = client.post("/v1/models/train", json={"dataset_id": "syn", "building_id": "b-syn", "algorithm": "linear",
                                              "config": {"target": "electric_power_total", "context_set": "ENERGY_WEATHER",
                                                         "horizons": [15]}})
    assert r.status_code == 202
    assert jobs.run_worker(worker.HANDLERS, once=True) == 1
    job = client.get(r.headers["Location"]).json()
    assert job["status"] == "SUCCEEDED", job
    model_id = job["result"]["model_id"]
    e = client.post("/v1/evaluate", json={"model_ids": [model_id], "split": "test"})
    assert e.status_code == 202 and jobs.run_worker(worker.HANDLERS, once=True) == 1
    metrics = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (model_id,)).fetchone()[0]
    assert "test_h15_mae" in metrics and "val_h15_mae" in metrics
    # interval coverage is reported on test only, served (rolling or static fallback) and static,
    # on all rows and on measured targets only
    for k in ("coverage", "coverage_measured", "coverage_static", "coverage_static_measured", "interval_width",
              "rolling_share", "gap_filled_share"):
        assert 0 <= metrics[f"test_h15_{k}"] <= (1 if "width" not in k else 10), k
    assert "val_h15_coverage" not in metrics
    models = client.get("/v1/models", params={"building_id": "b-syn"}).json()["models"]
    assert any(m["model_id"] == model_id for m in models)

    bad = client.post("/v1/models/train", json={"dataset_id": "syn", "building_id": "b-syn", "algorithm": "nope"})
    assert bad.status_code == 400


def test_auth_enforced(env, monkeypatch):
    monkeypatch.setenv("BM_AUTH_ENABLED", "true")
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    from forecasting.main import app
    r = TestClient(app).post("/v1/forecasts", json={})
    assert r.status_code == 401 and r.json()["code"] == "UNAUTHORIZED"


def test_service_starts_in_a_fresh_process():
    """Regression: logging setup crashed at import outside pytest (no handlers configured)."""
    import subprocess
    import sys
    # ingestion.main has the same check in data-ingestion's tests (each service is tested alone in CI).
    r = subprocess.run([sys.executable, "-c", "import forecasting.main"], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "BM_AUTH_ENABLED": "false"})
    assert r.returncode == 0, r.stderr[-500:]


# ---------------------------------------------------------------- review fixes (H1, H2, H3)
GOOD = {"building_id": "b-syn", "target": "electric_power_total", "issue_time": "2022-02-15T08:00:00Z",
        "horizons_min": [15]}
BAD_FORECASTS = [
    ({**GOOD, "issue_time": "2022-02-15T08:00:00"}, "issue_time"),          # no offset
    ({**GOOD, "issue_time": "yesterday"}, "issue_time"),
    ({**GOOD, "issue_time": 1644912000}, "issue_time"),
    ({**GOOD, "issue_time": None}, "issue_time"),
    ({**GOOD, "horizons_min": ["abc"]}, "horizons_min"),
    ({**GOOD, "horizons_min": [15.0]}, "horizons_min"),
    ({**GOOD, "horizons_min": [True]}, "horizons_min"),
    ({**GOOD, "horizons_min": [15, 15]}, "horizons_min"),
    ({**GOOD, "horizons_min": 15}, "horizons_min"),
    ({**GOOD, "building_id": 7}, "building_id"),
    ({**GOOD, "target": ["electric_power_total"]}, "target"),
    ({**GOOD, "context_set": {"x": 1}}, "context_set"),
    ({**GOOD, "include_intervals": "yes"}, "include_intervals"),
    ({**GOOD, "model_id": 5}, "model_id"),
    ({**GOOD, "zone_id": 3}, "zone_id"),
]
WINDOW = {"building_id": "b-syn", "target": "electric_power_total"}
BAD_WINDOWS = [
    ({**WINDOW, "window": {"start": "2022-02-21T00:00:00", "end": "2022-02-21T12:00:00Z"}}, "window.start"),
    ({**WINDOW, "window": {"start": "2022-02-21T00:00:00Z", "end": "noon"}}, "window.end"),
    ({**WINDOW, "window": "2022-02-21"}, "window"),
    ({**WINDOW, "window": {"start": "2022-02-21T12:00:00Z", "end": "2022-02-21T00:00:00Z"}}, "window"),
    ({**WINDOW, "window": {"start": "2022-01-01T00:00:00Z", "end": "2022-03-01T00:00:00Z"}}, "window"),
]


@pytest.mark.parametrize("body,field", BAD_FORECASTS)
def test_malformed_forecast_requests_are_400_not_500(client, body, field):
    r = client.post("/v1/forecasts", json=body)
    assert r.status_code == 400 and r.json()["code"] == "VALIDATION_FAILED", r.text
    assert field in {e["field"] for e in r.json()["errors"]}


@pytest.mark.parametrize("body,field", BAD_WINDOWS)
def test_malformed_expected_consumption_requests_are_400(client, trained, body, field):
    client.post(f"/v1/models/{trained['ENERGY_WEATHER_OCCUPANCY']['model_id']}/activate")
    r = client.post("/v1/expected-consumption", json=body)
    assert r.status_code == 400 and r.json()["code"] == "VALIDATION_FAILED", r.text
    assert field in {e["field"] for e in r.json().get("errors", [])}


@pytest.mark.parametrize("body", [[1, 2], "text", 42, None])
def test_non_object_bodies_are_400(client, body):
    for path in ("/v1/forecasts", "/v1/expected-consumption", "/v1/models/train", "/v1/evaluate"):
        r = client.post(path, json=body)
        assert r.status_code == 400 and r.json()["code"] == "VALIDATION_FAILED", (path, r.text)


def test_offset_times_are_converted_to_utc(client, trained):
    client.post(f"/v1/models/{trained['ENERGY_WEATHER_OCCUPANCY']['model_id']}/activate")
    body = client.post("/v1/forecasts", json={**GOOD, "issue_time": "2022-02-15T09:00:00+01:00"}).json()
    assert body["issue_time"] == "2022-02-15T08:00:00Z"


def test_unknown_building_is_404_before_model_lookup(client):
    r = client.post("/v1/forecasts", json={**GOOD, "building_id": "b-nowhere"})
    assert r.status_code == 404 and r.json()["code"] == "NOT_FOUND"


@pytest.mark.parametrize("config,field", [
    ({"horizons": ["abc"]}, "config.horizons"), ({"horizons": 15}, "config.horizons"), ({"horizons": []}, "config.horizons"),
    ({"target": ["x"]}, "config.target"), ({"context_set": 3}, "config.context_set"),
    ({"n_estimators": "many"}, "config.n_estimators"), ({"n_estimators": -5}, "config.n_estimators"),
    ({"n_estimators": 10.5}, "config.n_estimators"), ({"learning_rate": True}, "config.learning_rate"),
    ({"bogus": 1}, "config.bogus"),
])
def test_malformed_training_requests_are_400(client, config, field):
    r = client.post("/v1/models/train", json={"dataset_id": "syn", "building_id": "b-syn", "algorithm": "xgboost",
                                              "config": config})
    assert r.status_code == 400 and field in {e["field"] for e in r.json()["errors"]}, r.text
    r = client.post("/v1/models/train", json={"dataset_id": "syn", "building_id": "b-syn", "algorithm": "linear",
                                              "config": "not-an-object"})
    assert r.status_code == 400 and "config" in {e["field"] for e in r.json()["errors"]}


@pytest.mark.parametrize("body,field", [({"model_ids": "abc"}, "model_ids"), ({"model_ids": [1]}, "model_ids"),
                                        ({"model_ids": []}, "model_ids"),
                                        ({"model_ids": ["00000000-0000-0000-0000-000000000000"], "split": "train"}, "split"),
                                        ({"model_ids": ["00000000-0000-0000-0000-000000000000"], "split": 3}, "split")])
def test_malformed_evaluate_requests_are_400(client, body, field):
    r = client.post("/v1/evaluate", json=body)
    assert r.status_code == 400 and field in {e["field"] for e in r.json()["errors"]}, r.text


def test_evaluate_rejects_unknown_split_directly():
    with pytest.raises(ApiError) as e:
        training.evaluate(["00000000-0000-0000-0000-000000000000"], "train")
    assert e.value.code == "VALIDATION_FAILED"


def test_inner_split_purges_labels_before_early_stopping_rows():
    idx = pd.date_range("2022-01-01T00:00Z", periods=4000, freq="15min")
    X = pd.DataFrame({"a": np.arange(4000.0)}, index=idx)
    for h in (15, 1440):
        fit_rows, stop_rows = algorithms.inner_split(X, h, 0.15)
        cut = idx[stop_rows][0]
        assert not (fit_rows & stop_rows).any() and stop_rows.sum() == 600
        assert (idx[fit_rows] + pd.Timedelta(minutes=h)).max() < cut - algorithms.EMBARGO


def test_rows_purge_labels_that_cross_the_split_end():
    idx = pd.date_range("2022-01-03T00:00Z", periods=800, freq="15min")
    frame = pd.DataFrame({"electric_power_total": np.arange(800, dtype=float)}, index=idx)
    fs = features.build(frame, "electric_power_total", 60, "ENERGY_ONLY", "UTC", set())
    end = idx[700]
    X, y, _ = training._rows(fs, idx[0], end, 60)
    assert X.index.max() == end - pd.Timedelta(minutes=75)  # label at end - 15 min is the last inside


def test_xgboost_training_never_touches_validation_or_test_rows(env, monkeypatch):
    """H2 regression: every row XGBoost fits or early-stops on, labels included, ends before the
    training split ends (2022-02-10 in the synthetic split)."""
    from xgboost import XGBRegressor
    seen = []
    real_fit = XGBRegressor.fit

    def spy(self, X, y, *args, eval_set=None, **kwargs):
        seen.append(X.index)
        for Xe, _ in eval_set or []:
            seen.append(Xe.index)
        return real_fit(self, X, y, *args, eval_set=eval_set, **kwargs)

    monkeypatch.setattr(XGBRegressor, "fit", spy)
    result = training.train({"building_id": "b-syn", "algorithm": "xgboost",
                             "config": {"target": "electric_power_total", "context_set": "ENERGY_ONLY", "horizons": [15, 1440]}})
    train_end = pd.Timestamp("2022-02-10T00:00Z")
    assert len(seen) == 6  # per horizon: probe fit, its early-stopping set, refit
    for i, index in enumerate(seen):
        h = 15 if i < 3 else 1440
        assert (index + pd.Timedelta(minutes=h)).max() < train_end  # label time inside the training split
    assert result["metrics"]["fit_h15_n_estimators"] >= 1


def test_rolling_interval_uses_only_past_residuals():
    idx = pd.date_range("2022-01-01T00:00Z", periods=96 * 120, freq="15min")
    rng = np.random.default_rng(0)
    resid = pd.Series(rng.normal(0, 1, len(idx)), index=idx)
    fit_end = idx[96 * 10]
    h = 1440
    lo, hi = intervals.rolling(resid, h, fit_end)
    t = idx[96 * 80]
    changed = resid.copy()
    changed[changed.index > t - pd.Timedelta(minutes=h)] = 100.0   # residuals not yet known at t
    lo2, hi2 = intervals.rolling(changed, h, fit_end)
    assert lo[t] == lo2[t] and hi[t] == hi2[t]
    poisoned = resid.copy()
    poisoned[poisoned.index < fit_end] = 100.0                      # in-sample residuals are ignored
    assert intervals.rolling(poisoned, h, fit_end)[1][t] == hi[t]
    assert lo[: idx[96 * 10 + 96 + 96 * 28 - 2]].isna().all()       # under half a window: no rolling interval
    assert -2.0 < lo[t] < -1.3 and 1.3 < hi[t] < 2.0                 # about the 5% / 95% normal quantiles
    l3, h3, is_rolling = intervals.with_fallback(lo, hi, (-9.0, 9.0))
    assert l3[idx[0]] == -9.0 and not is_rolling[idx[0]] and is_rolling[t]


# ---------------------------------------------------------------- deep models (LSTM, GRU, CNN-LSTM, Transformer)
from forecasting import deep  # noqa: E402

FAST = {"max_epochs": 3, "patience": 2, "sequence_steps": 8, "hidden": 8}


def _toy(n: int = 3000):
    idx = pd.date_range("2022-01-01T00:00Z", periods=n, freq="15min")
    rng = np.random.default_rng(0)
    load = pd.Series(1 + np.sin(np.arange(n) * 2 * np.pi / 96) + 0.05 * rng.normal(size=n), index=idx)
    frame = pd.DataFrame({"electric_power_total": load})
    fs = features.build(frame, "electric_power_total", 60, "ENERGY_ONLY", "UTC", set(), sequence_steps=8)
    have = fs.y.notna() & fs.X["seq_lag_007"].notna()
    return fs.X[have], fs.y[have]


def test_sequence_features_are_past_load_only():
    idx = pd.date_range("2022-01-03T00:00Z", periods=800, freq="15min")
    frame = pd.DataFrame({"electric_power_total": np.arange(800, dtype=float)}, index=idx)
    plain = features.build(frame, "electric_power_total", 60, "ENERGY_ONLY", "UTC", set())
    fs = features.build(frame, "electric_power_total", 60, "ENERGY_ONLY", "UTC", set(), sequence_steps=16)
    assert not any(c.startswith(deep.SEQ_PREFIX) for c in plain.X.columns)
    t = idx[500]
    for k in range(16):
        assert fs.X.at[t, f"seq_lag_{k:03d}"] == 500 - k        # load k steps before the issue time
    assert fs.y[t] == 504                                        # label: issue + 60 min
    assert list(fs.X.columns[: len(plain.X.columns)]) == list(plain.X.columns)


@pytest.mark.parametrize("kind", deep.KINDS)
def test_deep_models_learn_are_deterministic_and_survive_pickling(kind, tmp_path):
    import joblib
    X, y = _toy()
    a, info = algorithms.fit(kind, X, y, FAST, 60)
    b, _ = algorithms.fit(kind, X, y, FAST, 60)
    pa, pb = a.predict(X), b.predict(X)
    assert np.array_equal(pa, pb)                                # fixed seed: identical models
    assert 1 <= info["epochs"] <= FAST["max_epochs"] and info["parameters"] > 0
    assert np.mean(np.abs(pa - y.to_numpy())) < np.mean(np.abs(y.to_numpy() - y.mean()))  # beats the mean
    joblib.dump(a, tmp_path / "m.joblib")
    assert np.array_equal(joblib.load(tmp_path / "m.joblib").predict(X), pa)
    with pytest.raises(KeyError):                                # a missing input column is an error
        a.predict(X.drop(columns=["seq_lag_007"]))


def test_deep_early_stopping_uses_only_the_purged_inner_split(monkeypatch):
    """Every row the network fits or early-stops on comes from the rows given to fit, and the
    inner split is purged: no fitting label reaches the early-stopping block."""
    X, y = _toy()
    seen = {}
    real = deep.DeepRegressor.fit

    def spy(self, X_, y_, fit_rows, stop_rows):
        seen.update(index=X_.index, fit=X_.index[fit_rows], stop=X_.index[stop_rows])
        return real(self, X_, y_, fit_rows, stop_rows)

    monkeypatch.setattr(deep.DeepRegressor, "fit", spy)
    algorithms.fit("lstm", X, y, FAST, 60)
    assert seen["index"].equals(X.index)
    assert (seen["fit"] + pd.Timedelta(minutes=60)).max() < seen["stop"].min() - algorithms.EMBARGO
    assert len(seen["stop"]) == len(X) - int(len(X) * 0.85)


@pytest.mark.parametrize("kind", ["lstm", "transformer"])
def test_deep_training_never_touches_validation_or_test_rows(env, monkeypatch, kind):
    """H2 for the deep models: every array that reaches the network during fitting (training rows,
    early-stopping rows, scaler statistics) has issue and label times inside the training split."""
    seen, fitting = [], {"on": False}
    real_fit, real_arrays, real_scalers = deep.DeepRegressor.fit, deep.DeepRegressor._arrays, deep.DeepRegressor._scalers

    def fit(self, *a, **k):
        fitting["on"] = True
        try:
            return real_fit(self, *a, **k)
        finally:
            fitting["on"] = False

    def arrays(self, X):
        if fitting["on"]:
            seen.append(X.index)
        return real_arrays(self, X)

    def scalers(self, X, y):
        seen.append(X.index)
        return real_scalers(self, X, y)

    monkeypatch.setattr(deep.DeepRegressor, "fit", fit)
    monkeypatch.setattr(deep.DeepRegressor, "_arrays", arrays)
    monkeypatch.setattr(deep.DeepRegressor, "_scalers", scalers)
    result = training.train({"building_id": "b-syn", "algorithm": kind,
                             "config": {"target": "electric_power_total", "context_set": "ENERGY_WEATHER_OCCUPANCY",
                                        "horizons": [15, 1440], **FAST}})
    train_end = pd.Timestamp("2022-02-10T00:00Z")
    assert len(seen) == 2 * 5   # per horizon: probe scaler, probe rows, stop rows, refit scaler, refit rows
    for i, index in enumerate(seen):
        h = 15 if i < 5 else 1440
        assert (index + pd.Timedelta(minutes=h)).max() < train_end
    m = result["metrics"]
    assert m["fit_h15_epochs"] >= 1 and "val_h15_mae" in m and "val_h1440_mase" in m


def test_deep_model_serves_forecasts_intervals_and_evaluation(client, env):
    """A deep model goes through the same registry, evaluation, rolling intervals and API."""
    r = client.post("/v1/models/train", json={"dataset_id": "syn", "building_id": "b-syn", "algorithm": "gru",
                                              "config": {"target": "electric_power_total", "context_set": "ENERGY_WEATHER",
                                                         "horizons": [15, 60], **FAST}})
    assert r.status_code == 202 and jobs.run_worker(worker.HANDLERS, once=True) == 1
    job = client.get(r.headers["Location"]).json()
    assert job["status"] == "SUCCEEDED", job
    model_id = job["result"]["model_id"]
    assert_contract(job["result"], "common.v1.yaml#/components/schemas/ModelSummary")
    assert job["result"]["algorithm"] == "gru"
    training.evaluate([model_id], "test")
    metrics = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (model_id,)).fetchone()[0]
    assert metrics["test_h15_mae"] > 0 and 0 <= metrics["test_h15_coverage"] <= 1
    body = client.post("/v1/forecasts", json={"building_id": "b-syn", "target": "electric_power_total",
                                              "issue_time": "2022-02-25T08:00:00Z", "horizons_min": [15, 60],
                                              "model_id": model_id}).json()
    assert_contract(body, "forecasting.v1.yaml#/components/schemas/ForecastResponse")
    assert all(f["lower"] <= f["value"] <= f["upper"] for f in body["forecasts"])
    assert body["provenance"]["model_id"] == model_id


@pytest.mark.parametrize("config,field", [
    ({"hidden": 0}, "config.hidden"), ({"sequence_steps": 193}, "config.sequence_steps"),
    ({"batch_size": 4096}, "config.batch_size"),
    ({"dropout": 1.5}, "config.dropout"), ({"max_epochs": 2.5}, "config.max_epochs"),
    ({"n_estimators": 10}, "config.n_estimators"),
])
def test_malformed_deep_training_requests_are_400(client, config, field):
    r = client.post("/v1/models/train", json={"dataset_id": "syn", "building_id": "b-syn", "algorithm": "lstm",
                                              "config": config})
    assert r.status_code == 400 and field in {e["field"] for e in r.json()["errors"]}, r.text


def test_transformer_memory_budget_is_enforced(client):
    """batch_size x sequence_steps^2 x layers is capped for the Transformer (laptop memory)."""
    big = {"sequence_steps": 192, "batch_size": 1024}               # 37.7M > 2^24
    r = client.post("/v1/models/train", json={"dataset_id": "syn", "building_id": "b-syn",
                                              "algorithm": "transformer", "config": big})
    assert r.status_code == 400 and "config.batch_size" in {e["field"] for e in r.json()["errors"]}, r.text
    assert deep.config_errors("lstm", big) == []                    # recurrent models scale linearly
    assert deep.config_errors("transformer", {"sequence_steps": 192, "batch_size": 455}) == []


def test_deep_helper_recovers_from_a_crash_and_a_timeout(monkeypatch):
    """A dead or hung helper is killed and restarted on the next call, never left out of step."""
    X, y = _toy(1500)
    model, _ = algorithms.fit("gru", X, y, FAST, 60)
    expected = model.predict(X)
    proc = deep._HELPER._proc
    proc.kill()                                                     # helper dies between calls
    proc.wait()
    assert np.array_equal(model.predict(X), expected)              # the next call restarts it
    assert deep._HELPER._proc is not proc
    monkeypatch.setitem(deep.CALL_TIMEOUT, "predict", 0.001)
    big = pd.concat([X] * 200)                                      # far longer than 1 ms, even on a warm helper
    with pytest.raises(deep.HelperError, match="timed out"):
        model.predict(big)
    assert deep._HELPER._proc is None
    monkeypatch.setitem(deep.CALL_TIMEOUT, "predict", 600.0)
    assert np.array_equal(model.predict(X), expected)


def test_failed_deep_jobs_are_not_retried(monkeypatch):
    from bm_common.jobs import PermanentJobError
    from forecasting import worker

    def boom(*a, **k):
        raise deep.HelperError("deep-model helper process stopped (exit code -9): EOFError")
    monkeypatch.setattr(worker.training, "train", boom)
    ctx = type("Ctx", (), {"payload": {}, "job_id": "j", "progress": None})()
    with pytest.raises(PermanentJobError):
        worker.handle_train(ctx)


def test_pytorch_stays_out_of_the_service_process():
    """On macOS PyTorch 2.15 and XGBoost 3.4 crash in one process (OpenMP); the deep models run
    PyTorch in deep.py's helper process, so this process may fit XGBoost after a deep model."""
    import sys
    X, y = _toy(1500)
    deep_model, _ = algorithms.fit("gru", X, y, FAST, 60)
    xgb, _ = algorithms.fit("xgboost", X, y, {"n_estimators": 20}, 60)
    assert "torch" not in sys.modules
    assert np.isfinite(deep_model.predict(X)).all() and np.isfinite(xgb.predict(X)).all()


def test_deep_models_work_when_the_main_module_imports_xgboost():
    """Regression: a multiprocessing helper re-imported the caller's main module (for example
    forecasting.experiments, which imports XGBoost) and crashed; the helper is now a plain
    `python -m forecasting.nets` process."""
    import subprocess
    import sys
    code = ("import xgboost, numpy as np, pandas as pd\n"
            "from forecasting import algorithms\n"
            "idx = pd.date_range('2022-01-01', periods=1500, freq='15min', tz='UTC')\n"
            "rng = np.random.default_rng(0)\n"
            "X = pd.DataFrame({f'seq_lag_{k:03d}': rng.normal(size=1500) for k in range(8)}, index=idx)\n"
            "X['a'] = rng.normal(size=1500); y = pd.Series(rng.normal(size=1500), index=idx)\n"
            "cfg = {'max_epochs': 2, 'sequence_steps': 8, 'hidden': 8}\n"
            "for algo in ('xgboost', 'lstm', 'xgboost', 'transformer'):\n"
            "    m, _ = algorithms.fit(algo, X, y, cfg if algo != 'xgboost' else {'n_estimators': 10}, 15)\n"
            "    assert np.isfinite(m.predict(X)).all()\n"
            "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-800:]

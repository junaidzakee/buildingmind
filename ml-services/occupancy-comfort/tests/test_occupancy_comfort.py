"""S2 occupancy and comfort against a real PostgreSQL: comfort maths, constraints, training,
registry, API contracts, jobs, leakage and validation regressions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from pythermalcomfort.models import pmv_ppd_iso
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from bm_common import jobs
from bm_common.metrics import classification_report, roc_auc
from bm_common.problems import ApiError
from occupancy import comfort, comfort_model, constraints, features, training, worker
from tests.conftest import REPO

OPENAPI = REPO / "contracts" / "openapi"
TRAIN_END = pd.Timestamp("2022-02-01T16:00:00Z")


def assert_contract(body, ref: str):
    docs = {p.resolve().as_uri(): yaml.safe_load(p.read_text()) for p in OPENAPI.glob("*.v1.yaml")}
    reg = Registry().with_resources([(u, Resource.from_contents(d, default_specification=DRAFT202012)) for u, d in docs.items()])
    file, _, frag = ref.partition("#")
    errors = list(Draft202012Validator({"$ref": f"{(OPENAPI / file).resolve().as_uri()}#{frag}"}, registry=reg).iter_errors(body))
    assert not errors, [e.message for e in errors[:5]]


# ---------------------------------------------------------------- pure comfort maths
def test_pmv_matches_iso_7730_annex_d():
    """ISO 7730:2005 Table D.1 (relative air speed given directly)."""
    r = pmv_ppd_iso(tdb=[22, 27, 27, 19], tr=[22, 27, 27, 19], vr=[0.1, 0.1, 0.3, 0.1], rh=[60, 60, 60, 40],
                    met=[1.2, 1.2, 1.2, 1.2], clo=[0.5, 0.5, 0.5, 1.0], model=comfort.ISO_EDITION, limit_inputs=False)
    assert np.allclose(r.pmv, [-0.75, 0.77, 0.44, -0.60], atol=0.02)
    assert np.allclose(r.ppd, [17, 17, 9, 13], atol=1)


def test_classes_score_and_clothing_model():
    assert list(comfort.comfort_class([-2, -1, -0.5, 0, 0.5, 0.51, 1.5, 1.6])) == [
        "COLD", "COOL", "ACCEPTABLE", "ACCEPTABLE", "ACCEPTABLE", "WARM", "WARM", "HOT"]
    assert np.allclose(comfort.comfort_score([0, 0.42, -3, 4]), [1, 0.86, 0, 0])
    clo = comfort.clothing_from_outdoor([-10, 0, 15, 30])
    assert clo[0] == 1.0 and clo[3] == 0.46 and clo[0] >= clo[1] >= clo[2] >= clo[3]


def test_evaluate_fills_defaults_with_assumptions_and_flags_applicability():
    res = comfort.evaluate([{"ref": "a", "air_temperature_degc": 24.0, "outdoor_temperature_degc": 29.5},
                            {"ref": "b", "air_temperature_degc": 35.0, "mean_radiant_temperature_degc": 35.0,
                             "relative_humidity_pct": 50, "air_velocity_mps": 0.1, "metabolic_rate_met": 1.2,
                             "clothing_clo": 0.5}], available={"zone_air_temperature"}, dataset_id="d1")
    fields = {a["field"]: a for a in res[0]["assumptions"]}
    assert set(fields) == {"mean_radiant_temperature", "relative_humidity", "air_velocity", "metabolic_rate", "clothing"}
    assert "has no indoor_humidity" in fields["relative_humidity"]["reason"]
    assert fields["clothing"]["value"] == pytest.approx(0.46)
    assert res[1]["comfort_class"] == "HOT" and not res[1]["within_limits"]
    assert any(a["field"] == "applicability" for a in res[1]["assumptions"])
    assert [a["field"] for a in res[1]["assumptions"]] == ["applicability"]


def test_ashrae_air_speed_cools_and_adaptive_band():
    base = {"ref": "x", "air_temperature_degc": 27.0, "relative_humidity_pct": 50, "metabolic_rate_met": 1.1,
            "clothing_clo": 0.5}
    still = comfort.evaluate([{**base, "air_velocity_mps": 0.1}], "ASHRAE55_PMV")[0]["pmv"]
    breeze = comfort.evaluate([{**base, "air_velocity_mps": 0.8}], "ASHRAE55_PMV")[0]["pmv"]
    assert breeze < still
    ok = comfort.evaluate([{**base, "air_temperature_degc": 25.0, "outdoor_temperature_degc": 20.0}], "ADAPTIVE_EN16798")[0]
    hot = comfort.evaluate([{**base, "air_temperature_degc": 31.0, "outdoor_temperature_degc": 20.0}], "ADAPTIVE_EN16798")[0]
    assert ok["within_limits"] and not hot["within_limits"]


def test_survey_rows_keep_every_input():
    """Regression: renamed survey fields (radiant temperature, met, clo) were dropped and
    silently replaced by defaults."""
    df = pd.DataFrame({"air_temperature_degc": [22.3, 25.0], "radiant_temperature_degc": [22.95, np.nan],
                       "relative_humidity_pct": [61, 50], "air_velocity_mps": [0.03, 0.1], "met": [1.706, 1.1],
                       "clo": [0.95, 0.5], "outdoor_temperature_degc": [15.86, np.nan]})
    a, b = comfort_model.items_from(df)
    assert a == {"air_temperature_degc": 22.3, "mean_radiant_temperature_degc": 22.95, "relative_humidity_pct": 61,
                 "air_velocity_mps": 0.03, "metabolic_rate_met": 1.706, "clothing_clo": 0.95,
                 "outdoor_temperature_degc": 15.86, "ref": "0"}
    assert b["mean_radiant_temperature_degc"] is None and b["outdoor_temperature_degc"] is None
    X, _ = comfort_model.featurise([a])
    assert X.loc[0, "met"] == 1.706 and X.loc[0, "clo"] == 0.95 and X.loc[0, "tr"] == 22.95


def test_constraints_depend_on_occupancy():
    assert constraints.constraints("z", 35, None)["strictness"] == "OCCUPIED_HIGH"
    low = constraints.constraints("z", 3, None)
    assert low["strictness"] == "OCCUPIED_LOW" and low["pmv_max"] == 0.5
    assert constraints.constraints("z", 0, None)["strictness"] == "UNOCCUPIED"
    assert constraints.constraints("z", None, False)["strictness"] == "UNOCCUPIED"
    unknown = constraints.constraints("z", None, None)
    assert unknown["strictness"] == "OCCUPIED_HIGH" and "unknown" in unknown["basis"]
    for c in (constraints.constraints("z", n, None) for n in (0, 3, 35)):
        assert c["hard_t_min_degc"] <= c["t_min_degc"] < c["t_max_degc"] <= c["hard_t_max_degc"]
        assert_contract(c, "occupancy-comfort.v1.yaml#/components/schemas/ComfortConstraints")


def test_classification_metrics():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    r = classification_report([1, 0, 1, 0], [0.9, 0.2, 0.4, 0.6])
    assert r["accuracy"] == 0.5 and r["precision"] == 0.5 and r["recall"] == 0.5 and r["f1"] == 0.5
    assert r["brier"] == pytest.approx((0.01 + 0.04 + 0.36 + 0.36) / 4)
    assert np.isnan(roc_auc([1, 1], [0.2, 0.3]))


# ---------------------------------------------------------------- training and registry
@pytest.fixture(scope="session")
def trained(session_env):
    out = {}
    for algorithm, fset in (("linear", "CALENDAR_LAGS"), ("xgboost", "WITH_SENSORS")):
        out[(algorithm, fset)] = training.train({"building_id": "b-room", "algorithm": algorithm,
                                                 "config": {"feature_set": fset}})
    return out


def test_training_registers_models_with_baselines(trained, env):
    m = trained[("linear", "CALENDAR_LAGS")]
    assert m["status"] == "READY" and m["module"] == "occupancy-comfort" and m["feature_set"] == "CALENDAR_LAGS"
    assert_contract(m, "common.v1.yaml#/components/schemas/ModelSummary")
    for h in (15, 30, 60, 1440):
        for k in ("presence_brier", "presence_f1", "presence_auc", "persistence_presence_brier",
                  "profile_presence_brier", "count_mae", "persistence_count_mae", "profile_count_mae"):
            assert f"val_h{h}_{k}" in m["metrics"], (h, k)
    assert env.execute("SELECT count(*) FROM ml.training_run WHERE model_id = %s", (m["model_id"],)).fetchone()[0] == 1


def test_models_beat_naive_baselines_on_schedule_driven_occupancy(trained):
    """Presence: every model beats persistence an hour ahead and yesterday's value a day ahead.
    Counts: the tree model beats persistence; a linear model cannot represent the step-shaped
    daily schedule and does not (it is reported, not hidden). Day-ahead, day-to-day variation
    is unpredictable here and the training profile is the strongest baseline."""
    for key in trained:
        m = trained[key]["metrics"]
        assert m["val_h60_presence_brier"] < m["val_h60_persistence_presence_brier"], key
        assert m["val_h1440_presence_brier"] < m["val_h1440_yesterday_presence_brier"], key
    m = trained[("xgboost", "WITH_SENSORS")]["metrics"]
    assert m["val_h60_count_mae"] < m["val_h60_persistence_count_mae"]
    # day-ahead the squared-error model beats yesterday's value on RMSE (its loss), not on MAE
    assert m["val_h1440_count_rmse"] < m["val_h1440_yesterday_count_rmse"]


def test_synthetic_schedule_is_never_a_target(env):
    with pytest.raises(ApiError) as e:
        training.train({"building_id": "b-schedule", "algorithm": "linear"})
    assert e.value.code == "CAPABILITY_MISSING"
    from occupancy.data import building_info
    from bm_common import db
    with db.connect() as conn:
        info = building_info(conn, "b-room")
    assert info.zones == ["z-a", "z-b"] and info.has_count  # z-c has no occupancy, synthetic point ignored


def test_xgboost_never_sees_validation_or_test_rows(env, monkeypatch):
    from xgboost import XGBClassifier, XGBRegressor
    from occupancy import features
    seen = []
    real_build = features.build

    def build(*a, **k):
        fs = real_build(*a, **k)
        seen.append(("meta", a[2], fs.meta))
        return fs

    def spy(cls):
        real_fit = cls.fit

        def fit(self, X, y, *args, eval_set=None, **kwargs):
            seen.append(("fit", X.index))
            for Xe, _ in eval_set or []:
                seen.append(("fit", Xe.index))
            return real_fit(self, X, y, *args, eval_set=eval_set, **kwargs)
        monkeypatch.setattr(cls, "fit", fit)

    spy(XGBClassifier)
    spy(XGBRegressor)
    monkeypatch.setattr(features, "build", build)
    training.train({"building_id": "b-room", "algorithm": "xgboost", "config": {"horizons": [60]}})
    meta = next(m for kind, h, m in [s for s in seen if s[0] == "meta"])
    fits = [s[1] for s in seen if s[0] == "fit"]
    assert len(fits) == 6  # presence and count: probe, early-stopping set, refit
    for index in fits:
        assert (meta.loc[index, "target_time"] < TRAIN_END).all()


def test_training_request_validation(env):
    for payload, field in (({"building_id": "b-room", "algorithm": "magic"}, "algorithm"),
                           ({"building_id": "b-room", "algorithm": "linear", "config": {"horizons": [45]}}, "config.horizons"),
                           ({"building_id": "b-room", "algorithm": "linear", "config": {"feature_set": "X"}}, "config.feature_set"),
                           ({"building_id": "b-room", "algorithm": "xgboost", "config": {"max_depth": "deep"}}, "config.max_depth"),
                           ({"building_id": "b-room", "algorithm": "linear", "config": {"bogus": 1}}, "config.bogus"),
                           ({"building_id": 5, "algorithm": "linear"}, "building_id"),
                           ({"building_id": "b-room", "algorithm": "linear", "config": []}, "config")):
        with pytest.raises(ApiError) as e:
            training.spec(payload)
        assert e.value.code == "VALIDATION_FAILED" and field in {x["field"] for x in e.value.errors}, payload


# ---------------------------------------------------------------- API
@pytest.fixture()
def client(env):
    from occupancy.main import app
    return TestClient(app)


GOOD = {"building_id": "b-room", "zone_ids": ["z-a", "z-b"], "issue_time": "2022-02-14T01:00:00Z",
        "horizons_min": [15, 60, 1440]}


def test_occupancy_predict_needs_active_model_then_serves_contract(client, trained, env):
    env.execute("UPDATE ml.model SET status = 'READY' WHERE status = 'ACTIVE' AND building_id = 'b-room'")
    r = client.post("/v1/occupancy/predict", json=GOOD)
    assert r.status_code == 409 and r.json()["code"] == "MODEL_NOT_READY"
    model_id = trained[("xgboost", "WITH_SENSORS")]["model_id"]
    assert client.post(f"/v1/models/{model_id}/activate").json()["status"] == "ACTIVE"
    body = client.post("/v1/occupancy/predict", json=GOOD).json()
    assert_contract(body, "occupancy-comfort.v1.yaml#/components/schemas/OccupancyResponse")
    za = body["predictions"][0]
    assert za["zone_id"] == "z-a" and za["current"]["source"] == "MEASURED_COUNT"
    assert [p["horizon_min"] for p in za["forecast"]] == [15, 60, 1440]
    for p in za["forecast"]:
        assert 0 <= p["presence_prob"] <= 1 and 0 <= p["count_lower"] <= p["count"] <= p["count_upper"] + 1e-9
    assert body["provenance"]["model_id"] == model_id
    stored = env.execute("SELECT count(*), min(source) FROM occ.prediction WHERE model_id = %s", (model_id,)).fetchone()
    assert stored == (6, "PREDICTED")


@pytest.mark.parametrize("body,status,code", [
    ({**GOOD, "building_id": "b-nowhere"}, 404, "NOT_FOUND"),
    ({**GOOD, "zone_ids": ["z-a", "z-zz"]}, 404, "NOT_FOUND"),
    ({**GOOD, "zone_ids": ["z-c"]}, 422, "CAPABILITY_MISSING"),
    ({**GOOD, "issue_time": "2030-01-01T00:00:00Z"}, 400, "VALIDATION_FAILED"),
    ({**GOOD, "issue_time": "2022-02-14T01:00:00"}, 400, "VALIDATION_FAILED"),
    ({**GOOD, "issue_time": "tomorrow"}, 400, "VALIDATION_FAILED"),
    ({**GOOD, "horizons_min": [45]}, 400, "VALIDATION_FAILED"),
    ({**GOOD, "horizons_min": ["15"]}, 400, "VALIDATION_FAILED"),
    ({**GOOD, "zone_ids": []}, 400, "VALIDATION_FAILED"),
    ({**GOOD, "zone_ids": "z-a"}, 400, "VALIDATION_FAILED"),
    ([1, 2], 400, "VALIDATION_FAILED"),
])
def test_occupancy_predict_errors(client, trained, body, status, code):
    client.post(f"/v1/models/{trained[('xgboost', 'WITH_SENSORS')]['model_id']}/activate")
    r = client.post("/v1/occupancy/predict", json=body)
    assert r.status_code == status and r.json()["code"] == code, r.text


# ---------------------------------------------------------------- review regressions (PR #2)
def _frame(**cols):
    idx = pd.date_range("2022-02-14T00:00:00Z", periods=len(next(iter(cols.values()))), freq="15min")
    f = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=idx)
    for t in ("occupancy_count", "occupancy_presence"):
        f[f"{t}_measured"] = f[t].notna() if t in f else False
    return f


def test_presence_means_anyone_present_and_count_decides():
    """ROBOD resamples presence with mean and count with max: 5 of 15 minutes is present (count 1).
    A gap in the presence series is filled from the count, and vice versa."""
    f = _frame(occupancy_count=[1, 0, np.nan, 3, np.nan], occupancy_presence=[0.33, 0.0, 0.2, np.nan, np.nan])
    presence, measured = features.occupied(f)
    assert presence.tolist()[:4] == [1.0, 0.0, 1.0, 1.0] and np.isnan(presence.iloc[4])
    assert measured.tolist() == [True, True, True, True, False]
    only_count = _frame(occupancy_count=[0, 2], occupancy_presence=[np.nan, np.nan])
    assert features.occupied(only_count)[0].tolist() == [0.0, 1.0]


def test_features_use_the_models_sensor_list_as_is():
    """A zone or window without sensor data is a missing input, never a refusal or a dropped column."""
    f = _frame(occupancy_count=[0, 1] * 400, occupancy_presence=[np.nan] * 800)
    fs = features.build({"z": f}, ["z", "other"], 15, "WITH_SENSORS", "UTC", True, ["co2", "wifi_connected_devices"])
    assert {"co2_now", "co2_change_1h", "wifi_connected_devices_now"} <= set(fs.X.columns)
    assert fs.X["co2_now"].isna().all() and len(fs.X) == 800
    with pytest.raises(ApiError) as e:
        features.available_sensors({"z": f}, ["co2"], "WITH_SENSORS")
    assert e.value.code == "CAPABILITY_MISSING"


def test_predict_refuses_zones_the_model_never_saw_and_stores_issue_time(client, trained, env):
    model_id = trained[("xgboost", "WITH_SENSORS")]["model_id"]
    client.post(f"/v1/models/{model_id}/activate")
    body = {**GOOD, "issue_time": "2022-02-15T02:07:00Z", "horizons_min": [60]}
    assert client.post("/v1/occupancy/predict", json=body).status_code == 200
    issued = env.execute("SELECT DISTINCT issued_at FROM occ.prediction WHERE model_id = %s AND target_ts = %s",
                         (model_id, "2022-02-15T03:00:00Z")).fetchall()
    assert [r[0] for r in issued] == [pd.Timestamp("2022-02-15T02:00:00Z").to_pydatetime()]
    env.execute("INSERT INTO core.zone (id, building_id, code) VALUES ('z-new', 'b-room', 'new')")
    try:
        pid = env.execute("""INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                             VALUES ('b-room', 'z-new', 'roomsyn', 'occupancy_count', 'x', 'sensor', 'new') RETURNING id""").fetchone()[0]
        env.execute("INSERT INTO ts.observation (point_id, ts, value, quality) VALUES (%s, '2022-02-15T02:00:00Z', 2, 0)", (pid,))
        r = client.post("/v1/occupancy/predict", json={**body, "zone_ids": ["z-new"]})
        assert r.status_code == 409 and r.json()["code"] == "MODEL_NOT_READY" and "z-new" in r.json()["detail"], r.text
    finally:
        env.execute("DELETE FROM ts.observation WHERE point_id IN (SELECT id FROM core.point WHERE zone_id = 'z-new')")
        env.execute("DELETE FROM core.point WHERE zone_id = 'z-new'")
        env.execute("DELETE FROM core.zone WHERE id = 'z-new'")


def test_predict_accepts_count_when_presence_is_missing(client, trained, env):
    """Presence gap at the issue time, count present: the zone gets a forecast, not an empty list."""
    model_id = trained[("xgboost", "WITH_SENSORS")]["model_id"]
    client.post(f"/v1/models/{model_id}/activate")
    t = "2022-02-15T03:00:00Z"
    row = env.execute("""SELECT o.point_id, o.value, o.quality FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                         WHERE p.zone_id = 'z-a' AND p.point_type = 'occupancy_presence' AND o.ts = %s""", (t,)).fetchone()
    env.execute("DELETE FROM ts.observation WHERE point_id = %s AND ts = %s", (row[0], t))
    try:
        r = client.post("/v1/occupancy/predict", json={**GOOD, "zone_ids": ["z-a"], "issue_time": t, "horizons_min": [15]})
        za = r.json()["predictions"][0]
        assert r.status_code == 200 and len(za["forecast"]) == 1 and za["current"]["source"] == "MEASURED_COUNT", r.text
    finally:
        env.execute("INSERT INTO ts.observation (point_id, ts, value, quality) VALUES (%s, %s, %s, %s)", (row[0], t, row[1], row[2]))


def test_baselines_are_scored_on_the_models_rows(trained, env):
    """Model and persistence on all rows; a baseline with gaps is compared with the model on its own rows."""
    m = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (trained[("linear", "CALENDAR_LAGS")]["model_id"],)).fetchone()[0]
    for h in (15, 1440):
        n = m[f"val_h{h}_presence_n"]
        assert m[f"val_h{h}_persistence_presence_n"] == n
        for name in ("yesterday_presence", "profile_presence"):
            if m[f"val_h{h}_{name}_n"] < n:
                assert m[f"val_h{h}_presence_n_on_{name}_rows"] == m[f"val_h{h}_{name}_n"]
                assert f"val_h{h}_presence_brier_on_{name}_rows" in m
            else:
                assert m[f"val_h{h}_{name}_n"] == n


def test_gappy_baseline_is_compared_on_its_own_rows():
    from occupancy import algorithms
    idx = pd.date_range("2022-02-14T00:00:00Z", periods=8, freq="15min")
    y = np.array([1, 0, 1, 0, 1, 1, 0, 0], dtype=float)
    meta = pd.DataFrame({"zone": "z", "issue": idx, "target_time": idx + pd.Timedelta(minutes=15)})
    naive = pd.DataFrame({"presence_now": y, "presence_yesterday": [np.nan] * 4 + [1, 1, 0, 0],
                          "count_now": np.nan, "count_yesterday": np.nan})
    fs = features.FeatureSet(pd.DataFrame({"a": np.zeros(8)}), meta, pd.Series(y), pd.Series(np.full(8, np.nan)), naive)
    mask = np.ones(8, dtype=bool)
    bundle = {"models": {15: {"presence": algorithms.ConstantClassifier(0.5), "count": None, "columns": ["a"]}},
              "profile": {15: training.profile_table(fs, mask, "UTC")}, "timezone": "UTC"}
    out = training.scores(bundle, 15, fs, mask, "val", with_coverage=False)
    assert out["val_h15_presence_n"] == 8 and out["val_h15_persistence_presence_n"] == 8
    assert out["val_h15_yesterday_presence_n"] == 4 and out["val_h15_yesterday_presence_brier"] == 0
    assert out["val_h15_presence_n_on_yesterday_presence_rows"] == 4
    assert out["val_h15_presence_brier_on_yesterday_presence_rows"] == pytest.approx(0.25)
    assert "val_h15_presence_brier_on_persistence_presence_rows" not in out


def test_model_bundle_needs_only_the_service_image_libraries(trained, env):
    """The service image has no pyarrow: a bundle must reference only libraries it installs."""
    import io
    import pickle

    from bm_common import registry
    row = env.execute("SELECT artefact_uri, artefact_sha256 FROM ml.model WHERE id = %s",
                      (trained[("linear", "CALENDAR_LAGS")]["model_id"],)).fetchone()
    bundle = registry.load({"artefact_uri": row[0], "artefact_sha256": row[1]})
    modules = set()

    class Spy(pickle.Unpickler):
        def find_class(self, module, name):
            modules.add(module.split(".")[0])
            return super().find_class(module, name)

    Spy(io.BytesIO(pickle.dumps(bundle))).load()
    assert modules <= {"builtins", "numpy", "scipy", "sklearn", "xgboost", "occupancy"}, modules  # no pandas, no pyarrow


def test_count_model_skipped_without_enough_counts(env, monkeypatch):
    """Count sensors offline in validation: presence is still modelled, the count model is
    skipped with a recorded reason instead of the job crashing."""
    real = training.load_zones

    def no_validation_counts(*args, **kwargs):
        frames = real(*args, **kwargs)
        for f in frames.values():
            f.loc[f.index >= TRAIN_END, ["occupancy_count", "occupancy_count_measured"]] = [np.nan, False]
        return frames

    monkeypatch.setattr(training, "load_zones", no_validation_counts)
    m = training.train({"building_id": "b-room", "algorithm": "linear", "config": {"horizons": [60]}})
    assert m["metrics"]["fit_h60_count_skipped"] == 1 and "val_h60_presence_brier" in m["metrics"]
    assert "val_h60_count_mae" not in m["metrics"]
    env.execute("UPDATE ml.model SET status = 'RETIRED' WHERE id = %s", (m["model_id"],))


def test_comfort_evaluate_serves_contract(client):
    r = client.post("/v1/comfort/evaluate", json={"items": [
        {"ref": "z-a@t", "air_temperature_degc": 24.0, "mean_radiant_temperature_degc": None, "relative_humidity_pct": None,
         "air_velocity_mps": None, "metabolic_rate_met": None, "clothing_clo": None, "occupancy_count": 12,
         "outdoor_temperature_degc": 29.5}], "standard": "ISO7730_PMV", "dataset_id": "roomsyn"})
    body = r.json()
    assert r.status_code == 200, body
    assert_contract(body, "occupancy-comfort.v1.yaml#/components/schemas/ComfortEvaluateResponse")
    res = body["results"][0]
    # light clothing from the 29.5 degC outdoor temperature (0.46 clo): 24 degC feels cool
    assert res["ref"] == "z-a@t" and res["pmv"] == pytest.approx(-0.756, abs=0.01) and res["comfort_class"] == "COOL"
    assert res["within_limits"] is False and res["comfort_score"] == pytest.approx(1 - 0.756 / 3, abs=0.005)
    assert any("dataset roomsyn has indoor_humidity" in a["reason"] for a in res["assumptions"])


@pytest.mark.parametrize("body,field", [
    ({"items": []}, "items"),
    ({"items": "x"}, "items"),
    ({"items": [{"ref": "a"}]}, "items[0].air_temperature_degc"),
    ({"items": [{"ref": "a", "air_temperature_degc": "warm"}]}, "items[0].air_temperature_degc"),
    ({"items": [{"ref": "a", "air_temperature_degc": 22, "relative_humidity_pct": 140}]}, "items[0].relative_humidity_pct"),
    ({"items": [{"ref": "a", "air_temperature_degc": 22, "metabolic_rate_met": 0}]}, "items[0].metabolic_rate_met"),
    ({"items": [{"ref": "a", "air_temperature_degc": 22, "clothing_clo": True}]}, "items[0].clothing_clo"),
    ({"items": [{"ref": 1, "air_temperature_degc": 22}]}, "items[0].ref"),
    ({"items": [{"ref": "a", "air_temperature_degc": 22}], "standard": "PMV2000"}, "standard"),
    ({"items": [{"ref": "a", "air_temperature_degc": 22}], "standard": "ADAPTIVE_EN16798"}, "items[0].outdoor_temperature_degc"),
    ({"items": [{"ref": "a", "air_temperature_degc": 22}], "dataset_id": 7}, "dataset_id"),
])
def test_comfort_evaluate_rejects_bad_items(client, body, field):
    r = client.post("/v1/comfort/evaluate", json=body)
    assert r.status_code == 400 and field in {e["field"] for e in r.json()["errors"]}, r.text


def test_comfort_evaluate_unknown_dataset_is_404(client):
    r = client.post("/v1/comfort/evaluate", json={"items": [{"ref": "a", "air_temperature_degc": 22}], "dataset_id": "nope"})
    assert r.status_code == 404


def test_constraints_endpoint(client, trained):
    def get(**params):
        r = client.get("/v1/comfort/constraints", params=params)
        return r.status_code, r.json()

    status, body = get(zone_id="z-a", occupancy_count=30)
    assert status == 200 and body["strictness"] == "OCCUPIED_HIGH"
    assert_contract(body, "occupancy-comfort.v1.yaml#/components/schemas/ComfortConstraints")
    assert get(zone_id="z-a", time="2022-02-13T04:00:00Z")[1]["strictness"] == "UNOCCUPIED"  # Sunday noon local
    assert "measured" in get(zone_id="z-a", time="2022-02-13T04:00:00Z")[1]["basis"]
    assert get(zone_id="z-a")[1]["strictness"] == "OCCUPIED_HIGH"
    assert get(zone_id="z-nope")[0] == 404
    assert get(zone_id="z-a", occupancy_count=-1)[0] == 400
    assert get(zone_id="z-a", time="2022-02-13 04:00")[0] == 400


def test_zone_score(client):
    r = client.get("/v1/comfort/zones/z-a/score", params={"start": "2022-02-14T00:00:00Z", "end": "2022-02-15T00:00:00Z"})
    body = r.json()
    assert r.status_code == 200, body
    assert_contract(body, "occupancy-comfort.v1.yaml#/components/schemas/ZoneComfortScore")
    assert 0 <= body["comfort_score"] <= 1 and body["violation_zone_h"] >= 0
    assert 0 <= body["assessed_h"] < 24 and body["unknown_occupancy_h"] == 0  # unoccupied steps are not scored
    hot = client.get("/v1/comfort/zones/z-c/score", params={"start": "2022-02-14T00:00:00Z", "end": "2022-02-15T00:00:00Z"}).json()
    assert hot["violation_zone_h"] == 24.0 and hot["mean_pmv"] > 0.5  # 30 degC all day, no occupancy data
    assert hot["assessed_h"] == 24.0 and hot["unknown_occupancy_h"] == 24.0
    sunday = client.get("/v1/comfort/zones/z-a/score", params={"start": "2022-02-12T16:00:00Z", "end": "2022-02-13T16:00:00Z"}).json()
    assert sunday["assessed_h"] == 0 and sunday["mean_pmv"] is None  # nobody there: nothing assessed, said so
    assert client.get("/v1/comfort/zones/z-a/score", params={"start": "2022-02-15T00:00:00Z",
                                                             "end": "2022-02-14T00:00:00Z"}).status_code == 400
    assert client.get("/v1/comfort/zones/z-a/score", params={"start": "2022-02-14"}).status_code == 400
    assert client.get("/v1/comfort/zones/z-s/score", params={"start": "2022-02-14T00:00:00Z",
                                                             "end": "2022-02-15T00:00:00Z"}).status_code == 422


def test_train_and_evaluate_jobs_run_through_the_worker(client, env):
    r = client.post("/v1/models/train", json={"dataset_id": "roomsyn", "building_id": "b-room", "algorithm": "random_forest",
                                              "config": {"horizons": [15], "n_estimators": 20}})
    assert r.status_code == 202
    assert jobs.run_worker(worker.HANDLERS, once=True) == 1
    job = client.get(r.headers["Location"]).json()
    assert job["status"] == "SUCCEEDED", job
    model_id = job["result"]["model_id"]
    assert client.post("/v1/evaluate", json={"model_ids": [model_id], "split": "test"}).status_code == 202
    assert jobs.run_worker(worker.HANDLERS, once=True) == 1
    metrics = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (model_id,)).fetchone()[0]
    assert "test_h15_presence_brier" in metrics and 0 <= metrics["test_h15_count_coverage"] <= 1
    assert "val_h15_count_coverage" not in metrics
    for bad in ({"model_ids": [model_id], "split": "train"}, {"model_ids": "x"}, {"model_ids": []}):
        assert client.post("/v1/evaluate", json=bad).status_code == 400
    assert client.post("/v1/models/train", json={"dataset_id": "roomsyn", "building_id": "b-room",
                                                 "algorithm": "nope"}).status_code == 400


def test_comfort_model_split_by_building_and_learned_class_served(client, env):
    with __import__("bm_common").db.connect() as conn:
        df = comfort_model.load_survey(conn)
    by_building = df.groupby("source_building_id")["split"].nunique()
    assert (by_building == 1).all() and set(df["split"]) == {"train", "validation", "test"}
    summary = comfort_model.train("random_forest")
    m = summary["metrics"]
    assert summary["building_id"] is None and env.execute(
        "SELECT metrics->>'kind' FROM ml.model WHERE id = %s", (summary["model_id"],)).fetchone()[0] == "comfort_class"
    for k in ("val_model_macro_f1", "val_pmv_macro_f1", "val_model_accuracy", "val_pmv_vs_tsv_mae"):
        assert k in m
    test = comfort_model.evaluate(summary["model_id"], "test")
    assert test["test_n"] > 0 and "test_model_macro_f1" in test
    assert client.post(f"/v1/models/{summary['model_id']}/activate").json()["status"] == "ACTIVE"
    body = client.post("/v1/comfort/evaluate", json={"items": [{"ref": "a", "air_temperature_degc": 29.0}]}).json()
    assert body["provenance"]["model_id"] == summary["model_id"]
    assert body["results"][0]["comfort_class"] in comfort.CLASSES
    env.execute("UPDATE ml.model SET status = 'READY' WHERE id = %s", (summary["model_id"],))


def test_tampered_artefact_is_refused(client, trained, env):
    from bm_common import registry
    from bm_common.settings import get_settings
    model_id = trained[("xgboost", "WITH_SENSORS")]["model_id"]
    client.post(f"/v1/models/{model_id}/activate")
    path = Path(get_settings().artefact_root) / env.execute("SELECT artefact_uri FROM ml.model WHERE id = %s",
                                                            (model_id,)).fetchone()[0]
    original = path.read_bytes()
    registry.clear_cache()
    try:
        path.write_bytes(original + b"x")
        r = client.post("/v1/occupancy/predict", json=GOOD)
        assert r.status_code == 409 and "checksum" in r.json()["detail"]
    finally:
        path.write_bytes(original)
        registry.clear_cache()


def test_auth_enforced(env, monkeypatch):
    monkeypatch.setenv("BM_AUTH_ENABLED", "true")
    from bm_common.settings import get_settings
    get_settings.cache_clear()
    from occupancy.main import app
    for path in ("/v1/occupancy/predict", "/v1/comfort/evaluate"):
        r = TestClient(app).post(path, json={})
        assert r.status_code == 401 and r.json()["code"] == "UNAUTHORIZED"


def test_service_starts_in_a_fresh_process():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-c", "import occupancy.main, occupancy.worker"], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "BM_AUTH_ENABLED": "false"})
    assert r.returncode == 0, r.stderr[-500:]

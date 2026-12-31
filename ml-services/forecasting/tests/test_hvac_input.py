"""ENERGY_WEATHER_KNOWN_HVAC: HVAC status up to the issue time as an input."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bm_common.problems import ApiError
from forecasting import compare, data, features, predict, registry, training

HVAC, KNOWN = "ENERGY_WEATHER_KNOWN_HVAC", "ENERGY_WEATHER_KNOWN"


def _frame(n=1500):
    idx = pd.date_range("2022-01-01T00:00Z", periods=n, freq="15min")
    rng = np.random.default_rng(1)
    return pd.DataFrame({"electric_power_total": 1 + rng.random(n), "outdoor_temperature": rng.normal(5, 3, n),
                         "heating_power": rng.random(n) * 3, "cooling_power": 0.0, "zone_valve_mean": rng.random(n),
                         "zone_valve_open_share": rng.integers(0, 2, n).astype(float)}, index=idx)


def _x(frame, h=60, target="electric_power_total", context=HVAC):
    return features.build(frame, target, h, context, "UTC", set()).X


@pytest.mark.parametrize("h", [15, 60, 1440])
def test_uses_nothing_after_the_issue_time(h):
    frame = _frame()
    t = frame.index[1000]
    future = frame.copy()
    future.loc[future.index > t, frame.columns != "electric_power_total"] += 100.0
    pd.testing.assert_series_equal(_x(frame, h).loc[t], _x(future, h).loc[t])


def test_adds_only_hvac_columns_and_leaves_the_other_sets_alone():
    frame = _frame()
    known, hvac = _x(frame, context=KNOWN), _x(frame)
    pd.testing.assert_frame_equal(hvac[known.columns], known)
    added = set(hvac.columns) - set(known.columns)
    assert added == {"hvac_running", *(f"{c}_{w}" for c in ("heating_power", "cooling_power", "zone_valve_mean",
                                                            "zone_valve_open_share") for w in ("now", "mean_1h", "mean_24h"))}


def test_running_follows_power_and_valves_and_is_unknown_without_any():
    frame = _frame(10)
    frame["heating_power"] = [0.0, 0.05, 0.2, np.nan, np.nan, 0, 0, 0, 0, 0]
    frame["cooling_power"] = [0.0, 0.0, 0.0, np.nan, np.nan, 0, 0, 0, 0, 0]
    frame["zone_valve_open_share"] = [0.0, 0.0, 0.0, 0.5, np.nan, 0, 0, 0, 0, 0]
    running = features.hvac_status(frame, "electric_power_total")["hvac_running"]
    assert running[:4].tolist() == [0.0, 0.0, 1.0, 1.0] and np.isnan(running.iloc[4])
    signed = pd.DataFrame({"hvac_power": [-2.0, 0.0]}, index=frame.index[:2])          # cooling is negative
    assert features.hvac_status(signed, "electric_power_total")["hvac_running"].tolist() == [1.0, 0.0]


def test_the_target_is_not_its_own_hvac_input_and_missing_data_is_refused():
    frame = _frame()
    assert not any(c.startswith("heating_power") for c in _x(frame, target="heating_power").columns)
    with pytest.raises(ApiError) as e:
        _x(frame[["electric_power_total", "outdoor_temperature"]])
    assert e.value.code == "CAPABILITY_MISSING"


@pytest.fixture()
def valves(env):
    """Two valves in the synthetic building, open while people are present, one of them with an outlier."""
    ids = [env.execute("""INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                          VALUES ('b-syn', 'z-syn', 'syn', 'valve_position', '1', 'sensor', %s) RETURNING id""",
                       (f"valve{i}",)).fetchone()[0] for i in (1, 2)]
    for i, factor in zip(ids, (1.0, 0.5)):
        env.execute("""INSERT INTO ts.observation (point_id, ts, value, quality)
                       SELECT %s, o.ts, o.value * %s, 0 FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                        WHERE p.building_id = 'b-syn' AND p.point_type = 'occupancy_presence'""", (i, factor))
    env.execute("UPDATE ts.observation SET value = 99, quality = 4 WHERE point_id = %s AND ts = '2022-02-01T12:00Z'", (ids[1],))
    yield env
    env.execute("DELETE FROM ts.observation WHERE point_id = ANY(%s)", (ids,))
    env.execute("DELETE FROM core.point WHERE id = ANY(%s)", (ids,))


def test_valves_are_read_only_when_asked_and_without_outliers(valves):
    from bm_common import db
    start, end = pd.Timestamp("2022-02-01T00:00Z"), pd.Timestamp("2022-02-02T00:00Z")
    with db.connect() as conn:
        plain = data.load_frame(conn, "b-syn", start.to_pydatetime(), end.to_pydatetime())
        frame = data.load_frame(conn, "b-syn", start.to_pydatetime(), end.to_pydatetime(), hvac=True)
    assert "zone_valve_mean" not in plain
    pd.testing.assert_frame_equal(frame[plain.columns], plain)
    on = plain["occupancy_presence"]
    noon = pd.Timestamp("2022-02-01T12:00Z")
    others = frame.index != noon
    np.testing.assert_allclose(frame["zone_valve_mean"][others], (0.75 * on)[others])
    np.testing.assert_allclose(frame["zone_valve_open_share"][others], (on > 0).astype(float)[others])
    assert frame.at[noon, "zone_valve_mean"] == on[noon]                                # the outlier is left out


def test_trains_serves_and_never_answers_expected_consumption_unasked(valves):
    def train(context):
        return training.train({"building_id": "b-syn", "algorithm": "xgboost",
                               "config": {"context_set": context, "horizons": [15]}})
    known, hvac = train(KNOWN), train(HVAC)
    from bm_common import db
    before = valves.execute("SELECT id FROM ml.model WHERE status = 'ACTIVE' AND module = 'forecasting'").fetchall()
    try:
        with db.connect() as conn:
            registry.activate(conn, hvac["model_id"])
        issue = pd.Timestamp("2022-02-15T10:00Z")
        out = predict.forecast({"building_id": "b-syn", "target": "electric_power_total", "issue_time": issue,
                                "horizons_min": [15]})
        assert out["context_set"] == HVAC and any(a["field"] == "hvac" for a in out["assumptions"])
        window = {"start": issue, "end": issue + pd.Timedelta(hours=2)}
        ask = {"building_id": "b-syn", "target": "electric_power_total", "window": window}
        with db.connect() as conn:
            best = registry.find(conn, "b-syn", "electric_power_total", KNOWN)
        assert best["feature_set"] == KNOWN and known["feature_set"] == KNOWN
        assert predict.expected_consumption(ask)["provenance"]["model_id"] == best["model_id"]
        assert predict.expected_consumption(ask | {"context_set": HVAC})["provenance"]["model_id"] == hvac["model_id"]
    finally:
        valves.execute("UPDATE ml.model SET status = 'READY' WHERE id = %s", (hvac["model_id"],))
        for (i,) in before:
            valves.execute("UPDATE ml.model SET status = 'ACTIVE' WHERE id = %s", (i,))


def test_comparison_uses_validation_only_and_identical_rows(valves, monkeypatch):
    from bm_common import db
    ids = {}
    for context in (KNOWN, HVAC):
        ids[context] = training.train({"building_id": "b-syn", "algorithm": "random_forest",
                                       "config": {"context_set": context, "horizons": [15], "n_estimators": 5}})["model_id"]
    ends = []
    real = compare.load_frame

    def spy(conn, building_id, start, end, **options):
        ends.append(pd.Timestamp(end))
        return real(conn, building_id, start, end, **options)
    monkeypatch.setattr(compare, "load_frame", spy)
    before = [str(i) for (i,) in valves.execute("SELECT id FROM ml.model WHERE status = 'ACTIVE' AND module = 'forecasting'").fetchall()]
    try:
        with db.connect() as conn:
            registry.activate(conn, ids[KNOWN])
        out = compare.run("b-syn", "electric_power_total", KNOWN, HVAC)
    finally:
        valves.execute("UPDATE ml.model SET status = 'READY' WHERE id = %s", (ids[KNOWN],))
        for i in before:
            valves.execute("UPDATE ml.model SET status = 'ACTIVE' WHERE id = %s", (i,))
    assert ends == [pd.Timestamp("2022-02-20T00:00Z")]                                 # the validation split's end
    with db.connect() as conn:
        stored = {k: registry.get(conn, i)["metrics"] for k, i in ids.items()}
    r = out["algorithms"]["random_forest"][15]
    assert r["mae"] <= stored[HVAC]["val_h15_mae"] + 1e-6 and out["active"] == "random_forest"   # clipping only helps
    assert stored[HVAC]["cmp_h15_mae"] == pytest.approx(r["mae"]) and not any(k.startswith("test_") for k in stored[HVAC])
    assert not any(k.startswith("cmp_") for k in stored[KNOWN])

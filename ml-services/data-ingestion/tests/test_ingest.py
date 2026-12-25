"""Ingestion against a real PostgreSQL, as the bm_ingestion login, for every adapter."""

import gzip
import zipfile

import pandas as pd
import pyarrow.parquet as pq
import pytest

from bm_common import jobs
from bm_common.jobs import PermanentJobError
from ingestion import INGESTION_JOB, mapping as mapping_mod, service, worker
from tests.conftest import register, update_mapping


def wide_mapping(**over):
    m = {"dataset": {"id": "nest-test", "name": "NEST test", "source": "x", "licence": "TO_CONFIRM",
                     "timezone": "Europe/Zurich"},
         "adapter": {"type": "wide_csv", "files": "data/nest.csv", "timestamp_column": "time",
                     "timestamp_format": "%Y-%m-%d %H:%M:%S", "ignore_columns_matching": ["^target_"]},
         "building": {"id": "b-test", "name": "Test unit", "timezone": "Europe/Zurich"},
         "zones": [{"id": "z-office", "code": "office"}],
         "points": [{"column": "power", "point_type": "electric_power_total", "unit": "W", "kind": "meter"},
                    {"column": "temp", "point_type": "zone_air_temperature", "unit": "degC", "kind": "sensor",
                     "zone": "z-office"},
                    {"column": "occ", "point_type": "occupancy_synthetic", "unit": "count", "kind": "sensor"}],
         "quality": {"rules": [{"when_column": "synthetic", "equals": 1, "apply_to": ["occ"], "quality": 2}]},
         "resample": {"step_min": 15},
         "capabilities": {"electric_power_total": "MEASURED", "occupancy_synthetic": "SYNTHETIC",
                          "indoor_humidity": "MISSING"}}
    m.update(over)
    return m


def write_nest_csv(repo, rows=8):
    times = pd.date_range("2019-07-01 00:00", periods=rows, freq="15min").strftime("%Y-%m-%d %H:%M:%S")
    pd.DataFrame({"time": times, "power": [1000.0 + i for i in range(rows)], "temp": [22.0] * rows,
                  "occ": [2] * rows, "synthetic": [1] * rows, "target_x": [0] * rows}).to_csv(repo / "data" / "nest.csv",
                                                                                              index=False)


def test_wide_csv_end_to_end(repo, admin):
    write_nest_csv(repo)
    m = wide_mapping()
    assert mapping_mod.validate(m).valid
    register(admin, m)
    result = service.ingest("nest-test")

    assert result["points"] == 3 and result["observations"] == 24
    rows = admin.execute("""SELECT p.point_type, o.ts, o.value, o.quality FROM ts.observation o
                            JOIN core.point p ON p.id = o.point_id ORDER BY p.point_type, o.ts""").fetchall()
    power = [r for r in rows if r[0] == "electric_power_total"]
    assert str(power[0][1]) == "2019-06-30 22:00:00+00:00"   # 00:00 CEST -> 22:00 UTC
    assert power[0][2] == pytest.approx(1.0)                 # W -> kW
    assert {r[3] for r in rows if r[0] == "occupancy_synthetic"} == {2}
    status, start, end = admin.execute("SELECT status, time_start, time_end FROM core.dataset").fetchone()
    assert status == "READY" and str(start) == "2019-06-30 22:00:00+00:00" and str(end) == "2019-07-01 00:00:00+00:00"
    caps = dict(admin.execute("SELECT capability, status FROM core.dataset_capability").fetchall())
    assert caps["occupancy_synthetic"] == "SYNTHETIC" and caps["indoor_humidity"] == "MISSING"
    assert caps["zone_air_temperature"] == "MEASURED"
    assert admin.execute("SELECT event_type FROM ops.outbox").fetchone()[0] == "ai.buildingmind.dataset.ingested.v1"
    assert admin.execute("SELECT count(*) FROM core.zone WHERE building_id = 'b-test'").fetchone()[0] == 1


def test_reingest_keeps_point_ids_and_removes_stale_points(repo, admin):
    write_nest_csv(repo)
    m = wide_mapping()
    register(admin, m)
    service.ingest("nest-test")
    ids = dict(admin.execute("SELECT source_column, id FROM core.point").fetchall())

    write_nest_csv(repo, rows=4)
    m2 = wide_mapping(points=wide_mapping()["points"][:2],
                      capabilities={"electric_power_total": "MEASURED"})
    update_mapping(admin, m2)
    result = service.ingest("nest-test")
    after = dict(admin.execute("SELECT source_column, id FROM core.point").fetchall())
    assert after == {"power": ids["power"], "temp": ids["temp"]}
    assert result["stale_points_removed"] == 1 and result["observations"] == 8


def test_invalid_stored_mapping_fails_permanently(repo, admin):
    m = wide_mapping()
    register(admin, m)  # files missing on disk
    with pytest.raises(PermanentJobError):
        service.ingest("nest-test")


def test_per_entity_csv_with_building_scope_and_missing_columns(repo, admin):
    (repo / "data" / "robod").mkdir()
    for room, extra in (("Room1", False), ("Room2", True)):
        df = pd.DataFrame({"timestamp": ["2021-09-07 08:00 +08:00", "2021-09-07 08:05 +08:00"],
                           "occupant_count [number]": [3, 5], "dry_bulb_temp [Celsius]": [30.0, 31.0]})
        if extra:
            df["ahu_fan_energy [kWh]"] = [0.01, 0.01]
        df.to_csv(repo / "data" / "robod" / f"combined_{room}.csv", index=False)
    m = {"dataset": {"id": "robod-test", "name": "ROBOD test", "source": "x", "licence": "x", "timezone": "Asia/Singapore"},
         "adapter": {"type": "per_entity_csv", "files": "data/robod/combined_Room*.csv",
                     "entity_from": r"combined_(Room\d)\.csv",
                     "entity_zones": {"Room1": "z-r1", "Room2": "z-r2"}, "timestamp_column": "timestamp"},
         "building": {"id": "b-robod", "name": "R", "timezone": "Asia/Singapore"},
         "zones": [{"id": "z-r1", "code": "room1"}, {"id": "z-r2", "code": "room2"}],
         "points": [{"column": "occupant_count [number]", "point_type": "occupancy_count", "unit": "number", "kind": "sensor"},
                    {"column": "ahu_fan_energy [kWh]", "point_type": "fan_power", "unit": "kWh/5min", "kind": "meter"},
                    {"column": "dry_bulb_temp [Celsius]", "point_type": "outdoor_temperature", "unit": "Celsius",
                     "kind": "sensor", "scope": "building"}],
         "resample": {"step_min": 15, "aggregation": {"default": "mean", "occupancy_count": "max"}},
         "capabilities": {"occupancy_measured": "MEASURED"}}
    assert mapping_mod.validate(m).valid
    register(admin, m)
    service.ingest("robod-test")
    pts = admin.execute("SELECT point_type, zone_id FROM core.point ORDER BY point_type, zone_id NULLS FIRST").fetchall()
    assert pts == [("fan_power", "z-r2"), ("occupancy_count", "z-r1"), ("occupancy_count", "z-r2"),
                   ("outdoor_temperature", None)]
    occ = admin.execute("""SELECT o.ts, o.value FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                           WHERE p.zone_id = 'z-r2' AND p.point_type = 'occupancy_count'""").fetchone()
    assert str(occ[0]) == "2021-09-07 00:00:00+00:00" and occ[1] == 5.0
    fan = admin.execute("""SELECT o.value FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                           WHERE p.point_type = 'fan_power'""").fetchone()[0]
    assert fan == pytest.approx(0.12)  # 0.01 kWh per 5 min = 0.12 kW


def test_survey_rows(repo, admin):
    path = repo / "data" / "survey.csv.gz"
    with gzip.open(path, "wt") as f:
        pd.DataFrame({"record_id": ["a", "b"], "ta": [22.5, None], "thermal_preference": ["cooler", "no change"],
                      "unused": [1, 2]}).to_csv(f, index=False)
    m = {"dataset": {"id": "survey-test", "name": "S", "source": "x", "licence": "CC0-1.0", "timezone": "UTC"},
         "adapter": {"type": "survey_rows", "files": "data/survey.csv.gz"},
         "points": [{"column": "record_id", "point_type": "record_id", "unit": "text", "kind": "sensor"},
                    {"column": "ta", "point_type": "air_temperature_degc", "unit": "degC", "kind": "sensor"},
                    {"column": "thermal_preference", "point_type": "thermal_preference", "unit": "text", "kind": "sensor"}],
         "resample": {"step_min": 15}, "capabilities": {"comfort_votes": "MEASURED"}}
    v = mapping_mod.validate(m)
    assert v.valid and v.unmapped_columns == ["unused"]
    register(admin, m)
    result = service.ingest("survey-test")
    assert result["survey_records"] == 2
    recs = [r[0] for r in admin.execute("SELECT record FROM occ.comfort_survey ORDER BY id").fetchall()]
    assert recs[0] == {"record_id": "a", "air_temperature_degc": 22.5, "thermal_preference": "cooler"}
    assert recs[1]["air_temperature_degc"] is None
    assert dict(admin.execute("SELECT capability, status FROM core.dataset_capability").fetchall()) == {"comfort_votes": "MEASURED"}


def test_scenario_runs_from_zip(repo, admin):
    archive = repo / "data" / "runs.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name, temp in (("FCU_FaultFree.csv", 70.0), ("FCU_SensorBias_RMTemp_+2C.csv", 73.6)):
            csv = "Datetime,RM_TEMP,FCU_DA_CFM\n" + "".join(
                f"01/01/2018 00:{m:02d},{temp},{100.0}\n" for m in range(0, 30))
            z.writestr(f"LBNL/{name}", csv)
    m = {"dataset": {"id": "lbnl-test", "name": "L", "source": "x", "licence": "CC-BY-4.0", "timezone": "UTC"},
         "adapter": {"type": "scenario_runs", "files": "data/runs.zip", "member_glob": "LBNL/*.csv",
                     "label_from": r"^FCU_(?P<label>.+?)(?:_(?P<severity>[+-]?\d+(?:C|%)?|Minor|Moderate|Severe))?\.csv$",
                     "timestamp_column": "Datetime", "timestamp_format": "%m/%d/%Y %H:%M"},
         "points": [{"column": "RM_TEMP", "point_type": "zone_air_temperature", "unit": "degF", "kind": "sensor"},
                    {"column": "FCU_DA_CFM", "point_type": "supply_air_flow", "unit": "CFM", "kind": "sensor"}],
         "resample": {"step_min": 15}, "capabilities": {"fault_labels": "MEASURED"}}
    register(admin, m)
    result = service.ingest("lbnl-test")
    assert result["runs"] == 2
    runs = admin.execute("SELECT run_id, label, severity, fault_free, rows, file_uri FROM core.dataset_run ORDER BY run_id").fetchall()
    assert [r[:5] for r in runs] == [("fcu_fault_free", "fault_free", None, True, 2),
                                     ("fcu_sensor_bias_rmtemp_plus2c", "sensor_bias_rmtemp", "+2C", False, 2)]
    table = pq.read_table(repo / "data" / "derived" / runs[1][5]).to_pandas()
    assert table["zone_air_temperature"].iloc[0] == pytest.approx(23.111, abs=1e-3)   # 73.6 degF
    assert table["supply_air_flow"].iloc[0] == pytest.approx(0.04719, abs=1e-4)       # 100 CFM in m3/s


def test_worker_runs_queued_job_and_marks_failures(repo, admin):
    write_nest_csv(repo)
    register(admin, wide_mapping())
    admin.execute("INSERT INTO ops.job (id, job_type, payload) VALUES (gen_random_uuid(), %s, '{\"dataset_id\": \"nest-test\"}')",
                  (INGESTION_JOB,))
    assert jobs.run_worker({INGESTION_JOB: worker.handle}, once=True, on_final_failure=worker.on_final_failure) == 1
    status, result = admin.execute("SELECT status, result FROM ops.job").fetchone()
    assert status == "SUCCEEDED" and result["observations"] == 24

    admin.execute("INSERT INTO core.dataset (id, name, status) VALUES ('no-mapping', 'x', 'INGESTING')")
    admin.execute("INSERT INTO ops.job (id, job_type, payload) VALUES (gen_random_uuid(), %s, '{\"dataset_id\": \"no-mapping\"}')",
                  (INGESTION_JOB,))
    jobs.run_worker({INGESTION_JOB: worker.handle}, once=True, on_final_failure=worker.on_final_failure)
    status, error = admin.execute("SELECT status, error FROM ops.job WHERE payload->>'dataset_id' = 'no-mapping'").fetchone()
    assert status == "FAILED" and error["retryable"] is False and "no valid mapping" in error["detail"]
    assert admin.execute("SELECT status FROM core.dataset WHERE id = 'no-mapping'").fetchone()[0] == "FAILED"


def test_mapping_validation_catches_file_and_registry_problems(repo, admin):
    write_nest_csv(repo)
    bad = wide_mapping(points=[{"column": "nope", "point_type": "electric_power_total", "unit": "kW", "kind": "meter"},
                               {"column": "temp", "point_type": "made_up", "unit": "degC", "kind": "sensor"},
                               {"column": "power", "point_type": "electric_power_total", "unit": "degC", "kind": "meter"}],
                       capabilities={"co2": "MEASURED"})
    v = mapping_mod.validate(bad)
    messages = " | ".join(e["message"] for e in v.errors)
    assert not v.valid
    assert "column 'nope' not found" in messages and "unknown point type 'made_up'" in messages
    assert "no mapped point provides it" in messages
    assert v.unit_problems and v.unit_problems[0]["column"] == "power"


def test_dataset_of_a_crashed_ingestion_can_be_ingested_again(repo, admin):
    """The worker died on the last attempt: job RUNNING, dataset INGESTING, and both would stay so."""
    write_nest_csv(repo)
    register(admin, wide_mapping())
    admin.execute("UPDATE core.dataset SET status = 'INGESTING' WHERE id = 'nest-test'")
    admin.execute("""INSERT INTO ops.job (id, job_type, payload, status, attempts, max_attempts, locked_by, started_at, heartbeat_at)
                     VALUES (gen_random_uuid(), %s, '{"dataset_id": "nest-test"}', 'RUNNING', 3, 3, 'dead:1',
                             now() - interval '1 hour', now() - interval '1 hour')""", (INGESTION_JOB,))
    run = lambda: jobs.run_worker({INGESTION_JOB: worker.handle}, once=True, on_final_failure=worker.on_final_failure)  # noqa: E731
    assert run() == 0
    assert admin.execute("SELECT status FROM ops.job").fetchone()[0] == "FAILED"
    assert admin.execute("SELECT status FROM core.dataset WHERE id = 'nest-test'").fetchone()[0] == "FAILED"
    admin.execute("INSERT INTO ops.job (id, job_type, payload) VALUES (gen_random_uuid(), %s, '{\"dataset_id\": \"nest-test\"}')",
                  (INGESTION_JOB,))
    assert run() == 1
    assert admin.execute("SELECT status FROM core.dataset WHERE id = 'nest-test'").fetchone()[0] == "READY"

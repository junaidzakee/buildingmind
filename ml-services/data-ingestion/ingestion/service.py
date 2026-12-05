"""Ingestion use case: dataset mapping -> adapter -> canonical pipeline -> database, in one
transaction so a failed run leaves the previous data untouched."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pandas as pd

from bm_common import db, outbox
from bm_common.jobs import PermanentJobError
from bm_common.settings import ServiceSettings, get_settings
from ingestion import SERVICE, mapping as mapping_mod
from ingestion import store
from ingestion.adapters import get_adapter
from ingestion.pipeline import canonicalise, resample
from bm_common import points

log = logging.getLogger("bm.ingestion")
Progress = Callable[[float, str], None]


def manifest(mapping: dict[str, Any], derived: dict[str, str], observed: dict[str, dict[int, int]]) -> list[dict]:
    """Merges declared and derived capabilities. Declared statuses win; derived MEASURED is
    downgraded to SYNTHETIC when every observation of that capability is quality 2."""
    out: dict[str, dict[str, Any]] = {}
    for cap, status in derived.items():
        q = observed.get(cap, {})
        if status == "MEASURED" and q and set(q) == {2}:
            status = "SYNTHETIC"
        out[cap] = {"capability": cap, "status": status, "note": "derived from mapped points"}
    for cap, status in mapping.get("capabilities", {}).items():
        note = "declared in mapping"
        if cap in out and out[cap]["status"] != status:
            note = f"declared {status}; points suggest {out[cap]['status']}"
        out[cap] = {"capability": cap, "status": status, "note": note}
    return sorted(out.values(), key=lambda c: c["capability"])


def ingest(dataset_id: str, progress: Progress | None = None, settings: ServiceSettings | None = None,
           traceparent: str | None = None) -> dict[str, Any]:
    s = settings or get_settings()
    report = progress or (lambda f, m: None)
    with db.connect(s) as conn:
        mapping = store.load_mapping(conn, dataset_id)
        if mapping is None:
            raise PermanentJobError(f"dataset '{dataset_id}' has no valid mapping")
        check = mapping_mod.validate(mapping, s, check_files=True)
        if not check.valid:
            raise PermanentJobError(f"mapping no longer valid: {check.errors or check.unit_problems}")
        adapter = get_adapter(mapping["adapter"]["type"])
        report(0.02, f"adapter {adapter.type}")

        if adapter.kind == "timeseries":
            result = _ingest_timeseries(conn, mapping, adapter, s, report)
        elif adapter.kind == "survey":
            result = _ingest_survey(conn, mapping, adapter, s)
        else:
            result = _ingest_runs(conn, mapping, adapter, s, report)

        caps = manifest(mapping, check.derived_capabilities, result.pop("_observed_quality", {}))
        store.replace_capabilities(conn, dataset_id, caps)
        tr = result["time_range"]
        store.mark_dataset(conn, dataset_id, "READY", tr and tr["start"], tr and tr["end"])
        result["manifest"] = {"dataset_id": dataset_id, "capabilities": caps}
        outbox.emit(conn, "ai.buildingmind.dataset.ingested.v1", f"/{SERVICE}", dataset_id, {
            "dataset_id": dataset_id,
            "building_ids": result["building_ids"],
            "points": result["points"],
            "observations": result["observations"],
            "time_range": tr or {"start": None, "end": None},
            "capabilities": {c["capability"]: c["status"] for c in caps},
        }, traceparent)
    report(1.0, "done")
    return result


def _ingest_timeseries(conn, mapping, adapter, s, report) -> dict[str, Any]:
    if "building" not in mapping:
        raise PermanentJobError("time-series mappings need a building")
    dataset_id = mapping["dataset"]["id"]
    building_id = store.upsert_topology(conn, mapping)
    point_ids: list[int] = []
    total, quality_counts = 0, {}
    observed: dict[str, dict[int, int]] = {}
    t_min = t_max = None
    frames = list(adapter.frames(mapping, s))
    zone_points = [p for p in mapping["points"] if p.get("scope", "zone") == "zone"]
    building_points = [p for p in mapping["points"] if p.get("scope") == "building"]
    work = [(f.df, f.zone, p) for f in frames for p in zone_points]
    if building_points:
        # Building-level columns repeated in every entity file are merged once (first file wins per timestamp).
        merged = pd.concat([f.df for f in frames])
        merged = merged[~merged.index.duplicated(keep="first")].sort_index()
        work += [(merged, None, p) for p in building_points]
    for i, (df, frame_zone, point) in enumerate(work, 1):
        if point["column"] not in df.columns:
            continue  # per-entity files may lack a column (e.g. AHU signals only in some rooms)
        zone = point.get("zone") or (frame_zone if point.get("scope", "zone") == "zone" else None)
        series = canonicalise(df, point, mapping, zone)
        pid = store.upsert_point(conn, building_id, dataset_id, series)
        point_ids.append(pid)
        n = store.replace_observations(conn, pid, series.frame)
        total += n
        if n:
            counts = series.frame["quality"].value_counts().to_dict()
            for q, c in counts.items():
                quality_counts[str(int(q))] = quality_counts.get(str(int(q)), 0) + int(c)
            cap = points.capability_of(series.point_type)
            if cap:
                bucket = observed.setdefault(cap, {})
                for q, c in counts.items():
                    bucket[int(q)] = bucket.get(int(q), 0) + int(c)
            lo, hi = series.frame.index.min(), series.frame.index.max()
            t_min = lo if t_min is None or lo < t_min else t_min
            t_max = hi if t_max is None or hi > t_max else t_max
        report(0.05 + 0.9 * i / len(work), f"{point['column']} ({zone or 'building'}): {n} rows")
    removed = store.remove_stale_points(conn, dataset_id, point_ids)
    step = pd.Timedelta(minutes=mapping["resample"]["step_min"])
    return {
        "dataset_id": dataset_id,
        "building_ids": [building_id],
        "points": len(point_ids),
        "stale_points_removed": removed,
        "observations": total,
        "time_range": None if t_min is None else {"start": t_min.isoformat(), "end": (t_max + step).isoformat()},
        "quality_counts": quality_counts,
        "_observed_quality": observed,
    }


def _ingest_survey(conn, mapping, adapter, s) -> dict[str, Any]:
    records = adapter.records(mapping, s)
    n = store.replace_survey(conn, mapping["dataset"]["id"], records)
    return {"dataset_id": mapping["dataset"]["id"], "building_ids": [], "points": 0, "observations": 0,
            "survey_records": n, "time_range": None, "quality_counts": {}}


def _ingest_runs(conn, mapping, adapter, s, report) -> dict[str, Any]:
    dataset_id = mapping["dataset"]["id"]
    out_dir = s.artefact_root / dataset_id / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    registered, total = [], 0
    names = [m for m in adapter._members(mapping, s)]
    for i, run in enumerate(adapter.runs(mapping, s), 1):
        cols = {}
        for p in mapping["points"]:
            values = pd.to_numeric(run.df[p["column"]], errors="coerce")
            values = points.convert(values, p["unit"], p["point_type"])
            frame = pd.DataFrame({"value": values.to_numpy(), "quality": 0}, index=run.df.index)
            cols[p["point_type"]] = resample(frame.dropna(subset=["value"]), mapping, p["point_type"])["value"]
        table = pd.DataFrame(cols)
        table.index.name = "ts"
        path = out_dir / f"{run.run_id}.parquet"
        table.astype("float32").to_parquet(path, compression="zstd")
        registered.append({
            "run_id": run.run_id, "label": run.label, "severity": run.severity, "fault_free": run.fault_free,
            "file_uri": str(path.relative_to(s.artefact_root)), "rows": len(table),
            "time_start": table.index.min().to_pydatetime() if len(table) else None,
            "time_end": table.index.max().to_pydatetime() if len(table) else None,
            "columns": list(table.columns),
        })
        total += len(table)
        report(0.05 + 0.9 * i / max(len(names), 1), f"run {run.run_id}: {len(table)} rows")
    store.replace_runs(conn, dataset_id, registered)
    keep = {r["run_id"] + ".parquet" for r in registered}
    stale = [p for p in out_dir.glob("*.parquet") if p.name not in keep]
    for p in stale:  # files of runs that no longer exist (e.g. renamed run ids)
        p.unlink()
    return {"dataset_id": dataset_id, "building_ids": [], "points": 0, "observations": 0, "runs": len(registered),
            "run_rows": total, "time_range": None, "quality_counts": {}}

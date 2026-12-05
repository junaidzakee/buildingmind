"""Database writes of the ingestion service (schemas ts, core topology, occ survey, runs)."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from ingestion.pipeline import CanonicalSeries

COPY_CHUNK_ROWS = 200_000


def load_mapping(conn: psycopg.Connection, dataset_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT mapping, valid FROM core.dataset_mapping WHERE dataset_id = %s",
                       (dataset_id,)).fetchone()
    if row is None or not row["valid"]:
        return None
    return row["mapping"]


def upsert_topology(conn: psycopg.Connection, mapping: dict[str, Any]) -> str:
    b = mapping["building"]
    conn.execute("""INSERT INTO core.building (id, name, timezone) VALUES (%s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, timezone = EXCLUDED.timezone""",
                 (b["id"], b["name"], b["timezone"]))
    conn.execute("""INSERT INTO core.building_dataset (building_id, dataset_id) VALUES (%s, %s)
                    ON CONFLICT DO NOTHING""", (b["id"], mapping["dataset"]["id"]))
    for z in mapping.get("zones", []):
        conn.execute("""INSERT INTO core.zone (id, building_id, code, zone_type, floor_area_m2, note)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO UPDATE SET code = EXCLUDED.code, zone_type = EXCLUDED.zone_type,
                              floor_area_m2 = EXCLUDED.floor_area_m2, note = EXCLUDED.note""",
                     (z["id"], b["id"], z["code"], z.get("zone_type"), z.get("floor_area_m2"), z.get("note")))
    return b["id"]


def upsert_point(conn: psycopg.Connection, building_id: str, dataset_id: str, s: CanonicalSeries) -> int:
    row = conn.execute("""
        INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (dataset_id, source_column, zone_id) DO UPDATE
           SET point_type = EXCLUDED.point_type, unit = EXCLUDED.unit, kind = EXCLUDED.kind,
               building_id = EXCLUDED.building_id
        RETURNING id""", (building_id, s.zone, dataset_id, s.point_type, _unit(s.point_type), s.kind,
                          s.column)).fetchone()
    return row["id"]


def _unit(point_type: str) -> str:
    from bm_common.points import canonical_unit
    return canonical_unit(point_type)


def remove_stale_points(conn: psycopg.Connection, dataset_id: str, keep_ids: list[int]) -> int:
    cur = conn.execute("DELETE FROM core.point WHERE dataset_id = %s AND NOT (id = ANY(%s))", (dataset_id, keep_ids))
    return cur.rowcount


def replace_observations(conn: psycopg.Connection, point_id: int, frame: pd.DataFrame) -> int:
    conn.execute("DELETE FROM ts.observation WHERE point_id = %s", (point_id,))
    if frame.empty:
        return 0
    out = pd.DataFrame({
        "point_id": point_id,
        "ts": frame.index.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "value": frame["value"].to_numpy(),
        "quality": frame["quality"].to_numpy(),
    })
    with conn.cursor() as cur:
        with cur.copy("COPY ts.observation (point_id, ts, value, quality) FROM STDIN WITH (FORMAT csv)") as copy:
            for start in range(0, len(out), COPY_CHUNK_ROWS):
                buf = io.StringIO()
                out.iloc[start:start + COPY_CHUNK_ROWS].to_csv(buf, header=False, index=False,
                                                               float_format="%.10g")
                copy.write(buf.getvalue())
    return len(out)


def replace_capabilities(conn: psycopg.Connection, dataset_id: str, manifest: list[dict[str, Any]]) -> None:
    conn.execute("DELETE FROM core.dataset_capability WHERE dataset_id = %s", (dataset_id,))
    for c in manifest:
        conn.execute("""INSERT INTO core.dataset_capability (dataset_id, capability, status, note)
                        VALUES (%s, %s, %s, %s)""", (dataset_id, c["capability"], c["status"], c.get("note")))


def mark_dataset(conn: psycopg.Connection, dataset_id: str, status: str,
                 time_start=None, time_end=None) -> None:
    conn.execute("""UPDATE core.dataset SET status = %s,
                           time_start = COALESCE(%s, time_start), time_end = COALESCE(%s, time_end)
                     WHERE id = %s""", (status, time_start, time_end, dataset_id))


def replace_survey(conn: psycopg.Connection, dataset_id: str, records: pd.DataFrame) -> int:
    conn.execute("DELETE FROM occ.comfort_survey WHERE dataset_id = %s", (dataset_id,))
    with conn.cursor() as cur:
        with cur.copy("COPY occ.comfort_survey (dataset_id, record) FROM STDIN") as copy:
            for rec in records.to_dict(orient="records"):
                copy.write_row((dataset_id, Jsonb(rec)))
    return len(records)


def replace_runs(conn: psycopg.Connection, dataset_id: str, runs: list[dict[str, Any]]) -> None:
    conn.execute("DELETE FROM core.dataset_run WHERE dataset_id = %s", (dataset_id,))
    for r in runs:
        conn.execute("""INSERT INTO core.dataset_run (dataset_id, run_id, label, severity, fault_free, file_uri,
                                                      rows, time_start, time_end, columns)
                        VALUES (%(dataset_id)s, %(run_id)s, %(label)s, %(severity)s, %(fault_free)s,
                                %(file_uri)s, %(rows)s, %(time_start)s, %(time_end)s, %(columns)s)""",
                     {**r, "dataset_id": dataset_id})

"""Model registry: rows in ml.model, artefacts on disk with a SHA-256 checked on load
(never unpickle an artefact that does not match its registry row, ARCHITECTURE section 10)."""

from __future__ import annotations

import hashlib
import json
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import psycopg
from psycopg.types.json import Jsonb

from bm_common.problems import ApiError
from bm_common.settings import get_settings
from forecasting import SERVICE

SUMMARY_COLUMNS = """id::text AS model_id, module, building_id, algorithm, version, status, dataset_id, feature_set,
                     metrics, trained_at"""


def artefact_dir(model_id: str) -> Path:
    return get_settings().artefact_root / "models" / SERVICE / model_id


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(conn: psycopg.Connection, bundle: dict[str, Any], *, building_id: str, dataset_id: str, algorithm: str,
         name: str, version: str, feature_set: str, metrics: dict[str, float], config: dict[str, Any],
         split: str, job_id: str | None) -> dict[str, Any]:
    model_id = str(uuid.uuid4())
    directory = artefact_dir(model_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model.joblib"
    joblib.dump(bundle, path, compress=3)
    digest = sha256(path)
    uri = str(path.relative_to(get_settings().artefact_root))
    conn.execute("""INSERT INTO ml.model (id, module, building_id, name, version, algorithm, status, dataset_id,
                                          feature_set, metrics, artefact_uri, artefact_sha256, trained_at)
                    VALUES (%s, %s, %s, %s, %s, %s, 'READY', %s, %s, %s, %s, %s, now())""",
                 (model_id, SERVICE, building_id, name, version, algorithm, dataset_id, feature_set, Jsonb(metrics),
                  uri, digest))
    conn.execute("""INSERT INTO ml.training_run (id, model_id, dataset_id, job_id, split, config, metrics)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                 (str(uuid.uuid4()), model_id, dataset_id, job_id, split, Jsonb(config), Jsonb(metrics)))
    return get(conn, model_id)


def get(conn: psycopg.Connection, model_id: str) -> dict[str, Any]:
    try:
        uuid.UUID(model_id)
    except ValueError:
        raise ApiError("NOT_FOUND", f"Model '{model_id}' not found") from None
    row = conn.execute(f"SELECT {SUMMARY_COLUMNS}, artefact_uri, artefact_sha256 FROM ml.model WHERE id = %s AND module = %s",
                       (model_id, SERVICE)).fetchone()
    if row is None:
        raise ApiError("NOT_FOUND", f"Model '{model_id}' not found")
    return row


def summary(row: dict[str, Any]) -> dict[str, Any]:
    """common.v1.yaml ModelSummary"""
    keys = ("model_id", "module", "building_id", "algorithm", "version", "status", "dataset_id", "feature_set",
            "metrics", "trained_at")
    out = {k: row[k] for k in keys}
    out["metrics"] = {k: v for k, v in (row["metrics"] or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}  # flags stay internal
    out["trained_at"] = row["trained_at"].isoformat() if row["trained_at"] else None
    return out


def list_models(conn: psycopg.Connection, building_id: str | None, status: str | None) -> list[dict[str, Any]]:
    rows = conn.execute(f"""SELECT {SUMMARY_COLUMNS} FROM ml.model
                            WHERE module = %s AND (%s::text IS NULL OR building_id = %s)
                              AND (%s::text IS NULL OR status = %s)
                            ORDER BY created_at DESC""", (SERVICE, building_id, building_id, status, status)).fetchall()
    return [summary(r) for r in rows]


def activate(conn: psycopg.Connection, model_id: str) -> dict[str, Any]:
    """Makes the model ACTIVE for its building and target, demoting the ACTIVE model for the same
    building and target only (V12: one ACTIVE forecasting model per building and target)."""
    row = get(conn, model_id)
    if row["status"] not in ("READY", "ACTIVE"):
        raise ApiError("CONFLICT", f"Model '{model_id}' is {row['status']}; only READY models can be activated")
    target = (row["metrics"] or {}).get("target")
    if target is None:
        raise ApiError("CONFLICT", f"Model '{model_id}' does not record its target and cannot be activated")
    conn.execute("""UPDATE ml.model SET status = 'READY' WHERE module = %s AND building_id = %s AND status = 'ACTIVE'
                     AND metrics ->> 'target' = %s""", (SERVICE, row["building_id"], target))
    conn.execute("UPDATE ml.model SET status = 'ACTIVE' WHERE id = %s", (model_id,))
    return summary(get(conn, model_id))


def find(conn: psycopg.Connection, building_id: str, target: str, context_set: str | None) -> dict[str, Any]:
    """The active model for the building, or with context_set given, the best READY/ACTIVE model
    for that target and context set (lowest validation MAE at 15 min). A validation-selected
    ensemble is served this way only once activated: its validation MAE is optimistic by
    construction, so it would otherwise win the lookup without having been adopted."""
    rows = conn.execute(f"""SELECT {SUMMARY_COLUMNS}, artefact_uri, artefact_sha256 FROM ml.model
                            WHERE module = %s AND building_id = %s AND status IN ('READY', 'ACTIVE')
                              AND metrics ->> 'target' = %s
                              AND (%s::text IS NULL OR feature_set = %s)
                              AND (algorithm <> 'ensemble' OR status = 'ACTIVE')
                            ORDER BY (status = 'ACTIVE') DESC, (metrics ->> 'val_h15_mae')::float NULLS LAST""",
                        (SERVICE, building_id, target, context_set, context_set)).fetchall()
    if context_set is None:
        rows = [r for r in rows if r["status"] == "ACTIVE"]
    if not rows:
        raise ApiError("MODEL_NOT_READY", f"No {'active ' if context_set is None else ''}forecasting model for "
                                          f"building '{building_id}', target '{target}'"
                                          f"{'' if context_set is None else ', context ' + context_set}")
    return rows[0]


@lru_cache(maxsize=16)
def _load(path: str, expected_sha: str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file() or sha256(p) != expected_sha:
        raise ApiError("MODEL_NOT_READY", "Model artefact missing or its checksum does not match the registry")
    return joblib.load(p)


def load(row: dict[str, Any]) -> dict[str, Any]:
    return _load(str(get_settings().artefact_root / row["artefact_uri"]), row["artefact_sha256"])


def to_json(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))

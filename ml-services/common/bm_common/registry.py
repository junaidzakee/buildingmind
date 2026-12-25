"""Model registry for ML services: rows in ml.model, artefacts on disk under
<artefact_root>/models/<module>/<model_id>/model.joblib with a SHA-256 checked before every
load (never unpickle an artefact that does not match its registry row, ARCHITECTURE section 10).

Infrastructure only: which models exist and how they are chosen stays in each module.
"""

from __future__ import annotations

import hashlib
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import psycopg
from psycopg.types.json import Jsonb

from bm_common.problems import ApiError
from bm_common.settings import get_settings

COLUMNS = """id::text AS model_id, module, building_id, name, algorithm, version, status, dataset_id, feature_set,
             metrics, trained_at, artefact_uri, artefact_sha256"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(conn: psycopg.Connection, module: str, bundle: Any, *, building_id: str | None, dataset_id: str | None,
         algorithm: str, name: str, version: str, feature_set: str | None, metrics: dict[str, Any],
         config: dict[str, Any], split: str, job_id: str | None) -> dict[str, Any]:
    model_id = str(uuid.uuid4())
    metrics = clean(metrics)
    root = get_settings().artefact_root
    directory = root / "models" / module / model_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model.joblib"
    joblib.dump(bundle, path, compress=3)
    conn.execute("""INSERT INTO ml.model (id, module, building_id, name, version, algorithm, status, dataset_id,
                                          feature_set, metrics, artefact_uri, artefact_sha256, trained_at)
                    VALUES (%s, %s, %s, %s, %s, %s, 'READY', %s, %s, %s, %s, %s, now())""",
                 (model_id, module, building_id, name, version, algorithm, dataset_id, feature_set, Jsonb(metrics),
                  str(path.relative_to(root)), sha256(path)))
    conn.execute("""INSERT INTO ml.training_run (id, model_id, dataset_id, job_id, split, config, metrics)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                 (str(uuid.uuid4()), model_id, dataset_id, job_id, split, Jsonb(config), Jsonb(metrics)))
    return get(conn, module, model_id)


def clean(values: dict[str, Any]) -> dict[str, Any]:
    """NaN and infinities become null: JSON (and jsonb) has no NaN."""
    return {k: (None if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))) else v)
            for k, v in values.items()}


def get(conn: psycopg.Connection, module: str, model_id: Any) -> dict[str, Any]:
    try:
        uuid.UUID(str(model_id))
    except ValueError:
        raise ApiError("NOT_FOUND", f"Model '{model_id}' not found") from None
    row = conn.execute(f"SELECT {COLUMNS} FROM ml.model WHERE id = %s AND module = %s", (str(model_id), module)).fetchone()
    if row is None:
        raise ApiError("NOT_FOUND", f"Model '{model_id}' not found")
    return row


def summary(row: dict[str, Any]) -> dict[str, Any]:
    """common.v1.yaml ModelSummary (numeric metrics only)."""
    out = {k: row[k] for k in ("model_id", "module", "building_id", "algorithm", "version", "status", "dataset_id",
                               "feature_set")}
    out["metrics"] = {k: v for k, v in (row["metrics"] or {}).items()
                      if isinstance(v, (int, float)) and not isinstance(v, bool)}
    out["trained_at"] = row["trained_at"].isoformat() if row["trained_at"] else None
    return out


def list_models(conn: psycopg.Connection, module: str, building_id: str | None, status: str | None) -> list[dict[str, Any]]:
    rows = conn.execute(f"""SELECT {COLUMNS} FROM ml.model
                            WHERE module = %s AND (%s::text IS NULL OR building_id = %s)
                              AND (%s::text IS NULL OR status = %s)
                            ORDER BY created_at DESC""", (module, building_id, building_id, status, status)).fetchall()
    return [summary(r) for r in rows]


def activate(conn: psycopg.Connection, module: str, model_id: Any, same_kind: str | None = None,
             per_kind: bool = False) -> dict[str, Any]:
    """Makes the model ACTIVE and demotes the module's other ACTIVE model for the same building.
    For building-less models (building_id NULL) the demotion is limited to models whose
    metrics->>'kind' equals same_kind. With per_kind that limit also holds for a building's models: only
    for a module whose database rule is one ACTIVE model per building and kind (V13)."""
    row = get(conn, module, model_id)
    if row["status"] not in ("READY", "ACTIVE"):
        raise ApiError("CONFLICT", f"Model '{model_id}' is {row['status']}; only READY models can be activated")
    if row["building_id"] is None:
        conn.execute("""UPDATE ml.model SET status = 'READY' WHERE module = %s AND building_id IS NULL
                         AND status = 'ACTIVE' AND metrics ->> 'kind' IS NOT DISTINCT FROM %s""", (module, same_kind))
    elif per_kind:
        conn.execute("""UPDATE ml.model SET status = 'READY' WHERE module = %s AND building_id = %s
                         AND status = 'ACTIVE' AND metrics ->> 'kind' IS NOT DISTINCT FROM %s""",
                     (module, row["building_id"], same_kind))
    else:
        conn.execute("UPDATE ml.model SET status = 'READY' WHERE module = %s AND building_id = %s AND status = 'ACTIVE'",
                     (module, row["building_id"]))
    conn.execute("UPDATE ml.model SET status = 'ACTIVE' WHERE id = %s", (str(model_id),))
    return summary(get(conn, module, model_id))


@lru_cache(maxsize=16)
def _load(path: str, expected_sha: str) -> Any:
    p = Path(path)
    if not p.is_file() or sha256(p) != expected_sha.strip():
        raise ApiError("MODEL_NOT_READY", "Model artefact missing or its checksum does not match the registry")
    return joblib.load(p)


def load(row: dict[str, Any]) -> Any:
    return _load(str(get_settings().artefact_root / row["artefact_uri"]), row["artefact_sha256"])


def clear_cache() -> None:
    _load.cache_clear()

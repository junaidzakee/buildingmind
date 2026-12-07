"""Detection on a window, event storage and the event API.

Model choice: `detector` null uses the building's ACTIVE anomaly model; a named detector uses the
newest READY or ACTIVE model of that detector with the requested context setting. Rows from the
two days before the window are loaded as history only; events must start inside the window.

Expected consumption: S1 `/v1/expected-consumption` when BM_FORECASTING_URL is set and S1
covers every step of the building scope's window; otherwise this module's own context baseline.
`explanation.expected_from` says which was used, and an S1 failure is stated as evidence.

Events are stored once: an event of the same building, zone, type and model that overlaps or
touches a stored one is the same incident (overlapping or chunked windows cut events at the window
start), so the stored event is returned with its status and its end extended, and nothing is
announced twice. A per-(building, model) transaction lock keeps concurrent detections apart. Each new event is announced as ai.buildingmind.anomaly.detected.v1 in the outbox.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
import pandas as pd
from psycopg.types.json import Jsonb

from anomaly import CONTRACT_VERSION, DETECTORS, SERVICE, STEP_MIN, training
from anomaly.data import LOOKBACK, building_info, layout, load_scopes
from bm_common import db, outbox, registry, validation
from bm_common.problems import ApiError

log = logging.getLogger("bm.anomaly.detect")
SYNC_DAYS, MAX_DAYS = 7, 400
S1_TARGETS = ("electric_power_total", "electric_power_gross", "hvac_power", "heating_power", "cooling_power")
EVENT_TYPE = "ai.buildingmind.anomaly.detected.v1"
TRANSITIONS = {"OPEN": {"ACKNOWLEDGED", "RESOLVED", "FALSE_POSITIVE"}, "ACKNOWLEDGED": {"RESOLVED", "FALSE_POSITIVE"},
               "RESOLVED": set(), "FALSE_POSITIVE": set()}
EVENT_COLUMNS = """e.id::text AS id, e.building_id, e.zone_id, e.model_id::text AS model_id, e.anomaly_type, e.severity,
                   e.status, e.started_at, e.ended_at, e.observed_kw, e.expected_kw, e.deviation_pct, e.wasted_kwh,
                   e.context, e.explanation, e.note, e.created_at, m.version AS model_version, m.dataset_id"""


def _iso(ts) -> str | None:
    return None if ts is None else pd.Timestamp(ts).tz_convert("UTC").isoformat().replace("+00:00", "Z")


def check_request(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ApiError("VALIDATION_FAILED", "Request body must be a JSON object")
    errors: validation.Errors = []
    if not isinstance(body.get("building_id"), str) or not body["building_id"]:
        errors.append({"field": "building_id", "message": "required string"})
    win = body.get("window")
    start = end = None
    if not isinstance(win, dict):
        errors.append({"field": "window", "message": "required object {start, end}"})
    else:
        start = validation.utc_time(win.get("start"), "window.start", errors)
        end = validation.utc_time(win.get("end"), "window.end", errors)
        if start is not None and end is not None and not (start < end and end - start <= pd.Timedelta(days=MAX_DAYS)):
            errors.append({"field": "window.end", "message": f"after start, window at most {MAX_DAYS} days"})
    detector = body.get("detector")
    if detector is not None and detector not in DETECTORS:
        errors.append({"field": "detector", "message": f"one of {list(DETECTORS)} or null"})
    context_aware = body.get("context_aware")   # omitted: the ACTIVE model as it is (named detector: true)
    if context_aware is not None and not isinstance(context_aware, bool):
        errors.append({"field": "context_aware", "message": "boolean"})
    validation.raise_if(errors)
    return {"building_id": body["building_id"], "window": {"start": start, "end": end}, "detector": detector,
            "context_aware": context_aware}


def pick_model(conn, building_id: str, detector: str | None, context_aware: bool | None) -> dict[str, Any]:
    base = f"SELECT {registry.COLUMNS} FROM ml.model WHERE module = %s AND building_id = %s AND metrics ->> 'kind' = %s"
    if detector is None:
        row = conn.execute(base + " AND status = 'ACTIVE'", (SERVICE, building_id, training.KIND)).fetchone()
        if row is None:
            raise ApiError("MODEL_NOT_READY", f"No active anomaly model for building '{building_id}'")
        if context_aware is None or (row["feature_set"] == training.feature_set(context_aware)):
            return row
        detector = row["algorithm"]
    fs = training.feature_set(True if context_aware is None else context_aware)
    row = conn.execute(base + " AND status IN ('READY', 'ACTIVE') AND algorithm = %s AND feature_set = %s "
                              "ORDER BY trained_at DESC LIMIT 1", (SERVICE, building_id, training.KIND, detector, fs)).fetchone()
    if row is None:
        raise ApiError("MODEL_NOT_READY", f"No {detector} model ({fs}) for building '{building_id}'")
    return row


def _s1_expected(building_id: str, target: str, start: pd.Timestamp, end: pd.Timestamp,
                 index: pd.DatetimeIndex) -> tuple[pd.Series | None, dict[str, Any] | None, str | None]:
    """(expected series on index, expected_from, failure note)."""
    url = os.environ.get("BM_FORECASTING_URL")
    if not url or target not in S1_TARGETS or end - start > pd.Timedelta(days=31):
        return None, None, None
    headers = {}
    if os.environ.get("BM_FORECASTING_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['BM_FORECASTING_TOKEN']}"
    try:
        r = httpx.post(f"{url.rstrip('/')}/v1/expected-consumption", headers=headers, timeout=20.0,
                       json={"building_id": building_id, "target": target, "window": {"start": _iso(start), "end": _iso(end)}})
        if r.status_code != 200:
            return None, None, f"S1 expected consumption unavailable (HTTP {r.status_code}); own context baseline used"
        body = r.json()
        series = pd.Series(body["expected"]["values"], index=pd.to_datetime(body["expected"]["timestamps"], utc=True),
                           dtype=float)
        need = index[(index >= start) & (index < end)]
        if not need.isin(series.dropna().index).all():
            return None, None, "S1 expected consumption did not cover the window; own context baseline used"
        prov = body.get("provenance") or {}
        return series.reindex(index), {"module": "forecasting", "model_version": prov.get("model_version")}, None
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        return None, None, f"S1 expected consumption unavailable ({type(exc).__name__}); own context baseline used"


def detect(req: dict[str, Any], traceparent: str | None = None) -> dict[str, Any]:
    """req is checked by main: building_id, window {start, end} as UTC Timestamps, detector, context_aware."""
    building_id, start, end = req["building_id"], req["window"]["start"], req["window"]["end"]
    start = start.ceil(f"{STEP_MIN}min")
    with db.connect() as conn:
        info = building_info(conn, building_id, need_split=False)
        row = pick_model(conn, building_id, req.get("detector"), req.get("context_aware"))
        bundle = registry.load(row)
        scopes = load_scopes(conn, info, start - LOOKBACK, end, fixed=layout(bundle))
    algorithm = bundle["spec"]["algorithm"]
    own = training.own_baseline(bundle["version"])
    found: list[dict[str, Any]] = []
    for scope in scopes:
        part = bundle["scopes"].get(scope.scope_id)
        if part is None:
            continue
        result = training.run_scope(part, scope, algorithm)
        expected, expected_from, note = None, own, None
        if scope.scope_id == "building":
            s1, s1_from, note = _s1_expected(building_id, scope.primary, start, end, scope.frame.index)
            if s1 is not None:
                expected = result["prep"].expected.copy()
                inside = (scope.frame.index >= start)
                expected.loc[inside, "load"] = s1[inside]
                expected_from = s1_from
                note = ("expected load from S1 forecasting; the anomaly flags come from this module's context "
                        "baseline and detector")
        evs = training.scope_events(part, scope, algorithm, result, start, expected_from, expected)
        for e in evs:
            if e["started_at"] >= end:
                continue
            if note:
                e["explanation"]["evidence"].append({"factor": "expected_source", "value": None, "unit": None,
                                                     "effect": note})
            found.append(e)
    return {"events": store(building_id, row, found, traceparent)}


def store(building_id: str, model: dict[str, Any], found: list[dict[str, Any]], traceparent: str | None) -> list[dict[str, Any]]:
    ids: list[str] = []
    with db.connect() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"anom:{building_id}:{model['model_id']}",))
        for e in found:
            existing = conn.execute("""SELECT id::text FROM anom.event
                                        WHERE building_id = %s AND zone_id IS NOT DISTINCT FROM %s AND anomaly_type = %s
                                          AND model_id = %s AND started_at <= %s AND COALESCE(ended_at, started_at) >= %s
                                        ORDER BY started_at LIMIT 1""",
                                    (building_id, e["zone_id"], e["anomaly_type"], model["model_id"],
                                     e["ended_at"].to_pydatetime(), e["started_at"].to_pydatetime())).fetchone()
            if existing:
                conn.execute("UPDATE anom.event SET ended_at = GREATEST(ended_at, %s) WHERE id = %s",
                             (e["ended_at"].to_pydatetime(), existing["id"]))
                if existing["id"] not in ids:
                    ids.append(existing["id"])
                continue
            event_id = str(uuid.uuid4())
            conn.execute("""INSERT INTO anom.event (id, building_id, zone_id, model_id, anomaly_type, severity, status,
                                   started_at, ended_at, observed_kw, expected_kw, deviation_pct, wasted_kwh, context, explanation)
                            VALUES (%s, %s, %s, %s, %s, %s, 'OPEN', %s, %s, %s, %s, %s, %s, %s, %s)""",
                         (event_id, building_id, e["zone_id"], model["model_id"], e["anomaly_type"], e["severity"],
                          e["started_at"].to_pydatetime(), e["ended_at"].to_pydatetime(), e["observed_kw"],
                          e["expected_kw"], e["deviation_pct"], e["wasted_kwh"], Jsonb(e["context"]),
                          Jsonb(e["explanation"])))
            outbox.emit(conn, EVENT_TYPE, SERVICE, event_id, {
                "anomaly_id": event_id, "building_id": building_id, "zone_id": e["zone_id"],
                "anomaly_type": e["anomaly_type"], "severity": e["severity"], "started_at": _iso(e["started_at"]),
                "deviation_pct": e["deviation_pct"], "wasted_kwh": e["wasted_kwh"],
                "summary": e["explanation"]["summary"]}, traceparent)
            ids.append(event_id)
        if not ids:
            return []
        rows = conn.execute(f"""SELECT {EVENT_COLUMNS} FROM anom.event e LEFT JOIN ml.model m ON m.id = e.model_id
                                WHERE e.id = ANY(%s::uuid[]) ORDER BY e.started_at, e.id""", (ids,)).fetchall()
    return [to_api(r) for r in rows]


def to_api(r: dict[str, Any]) -> dict[str, Any]:
    return {"id": r["id"], "building_id": r["building_id"], "zone_id": r["zone_id"], "anomaly_type": r["anomaly_type"],
            "severity": r["severity"], "started_at": _iso(r["started_at"]), "ended_at": _iso(r["ended_at"]),
            "observed_kw": r["observed_kw"], "expected_kw": r["expected_kw"], "deviation_pct": r["deviation_pct"],
            "wasted_kwh": r["wasted_kwh"], "context": r["context"], "explanation": r["explanation"], "status": r["status"],
            "provenance": {"module": SERVICE, "model_id": r["model_id"], "model_version": r["model_version"],
                           "dataset_id": r["dataset_id"], "generated_at": datetime.now(timezone.utc).isoformat(),
                           "contract_version": CONTRACT_VERSION}}


def list_events(building_id: str, since: pd.Timestamp | None, status: str | None, zone_id: str | None,
                limit: int) -> dict[str, Any]:
    with db.connect() as conn:
        if conn.execute("SELECT 1 FROM core.building WHERE id = %s", (building_id,)).fetchone() is None:
            raise ApiError("NOT_FOUND", f"Building '{building_id}' not found")
        rows = conn.execute(f"""SELECT {EVENT_COLUMNS} FROM anom.event e LEFT JOIN ml.model m ON m.id = e.model_id
                                WHERE e.building_id = %s AND (%s::timestamptz IS NULL OR e.started_at >= %s)
                                  AND (%s::text IS NULL OR e.status = %s) AND (%s::text IS NULL OR e.zone_id = %s)
                                ORDER BY e.started_at DESC, e.id LIMIT %s""",
                            (building_id, since, since, status, status, zone_id, zone_id, limit)).fetchall()
    return {"events": [to_api(r) for r in rows]}


def _get(conn, anomaly_id: str) -> dict[str, Any]:
    try:
        uuid.UUID(anomaly_id)
    except ValueError:
        raise ApiError("NOT_FOUND", f"Anomaly '{anomaly_id}' not found") from None
    row = conn.execute(f"""SELECT {EVENT_COLUMNS} FROM anom.event e LEFT JOIN ml.model m ON m.id = e.model_id
                           WHERE e.id = %s""", (anomaly_id,)).fetchone()
    if row is None:
        raise ApiError("NOT_FOUND", f"Anomaly '{anomaly_id}' not found")
    return row


def get_event(anomaly_id: str) -> dict[str, Any]:
    with db.connect() as conn:
        return to_api(_get(conn, anomaly_id))


def update_status(anomaly_id: str, status: str, note: str | None) -> dict[str, Any]:
    with db.connect() as conn:
        row = _get(conn, anomaly_id)
        if status not in TRANSITIONS[row["status"]]:
            raise ApiError("CONFLICT", f"Anomaly '{anomaly_id}' is {row['status']}; cannot change to {status}")
        conn.execute("UPDATE anom.event SET status = %s, note = COALESCE(%s, note) WHERE id = %s",
                     (status, note, anomaly_id))
        return to_api(_get(conn, anomaly_id))

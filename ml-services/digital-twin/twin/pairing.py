"""Thermal-controller model pairings for the scenario engine (milestone 3, stage 1).

A pairing (twin.model_pairing, migration V10) names one frozen thermal model (milestone 1) and one
controller/power model fitted against it (milestones 2 and 2.1). Scenarios name a pairing explicitly:
nothing here resolves a model from the newest row or from ml.model's ACTIVE flag, and no model row,
artefact or metric is ever changed (pairings only read ml.model and twin.twin_model).

Life cycle: create (DRAFT; ids and building checked) -> compose (scope and training-split envelope
stored; DRAFT only) -> validate (all checks, report stored) -> activate (at most one ACTIVE pairing per
building; both models test-scored) -> retire. Migration V10 backfilled a DRAFT pairing for every
existing control model; the trigger twin.check_model_pairing (V10, protocol rules added in V11) is the
database backstop for the same rules.

Scope follows the approved milestone-3 rules (research doc 9.9): supported zones are those with a
plausible thermal model and a plausible controller; HVAC_REDUCE / HVAC_OFF / NO_ACTION where supported;
SET_SETPOINT only where the building's policy allows it (DFAB: assumption-dependent; SolAce and UMAR:
unsupported); SCHEDULE_SHIFT never; energy only where the control model has an HVAC power model; ROBOD
excluded. The envelope holds 1st/99th percentiles of the twin's inputs and states per zone and mode over
the training split only (never validation or test), for the scenario engine's validity checks.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import psycopg
from psycopg.types.json import Jsonb

from bm_common import db, registry
from bm_common.problems import ApiError
from twin import SERVICE, control, rc
from twin.data import LOOKBACK, building_info, load, window

log = logging.getLogger(__name__)

STATUSES = ("DRAFT", "ACTIVE", "RETIRED")
USABLE = ("READY", "ACTIVE")
ACTIONS = ("SET_SETPOINT", "HVAC_REDUCE", "HVAC_OFF", "SCHEDULE_SHIFT", "NO_ACTION")
BASE_ACTIONS = ("NO_ACTION", "HVAC_REDUCE", "HVAC_OFF")
EXCLUDED_BUILDINGS = {"b-robod": "ROBOD is excluded from the digital twin (milestone-1 review)"}
# Building policy from the approved scenario scope (research doc 9.9). Unlisted buildings: setpoint
# scenarios unsupported, no extra caveat.
POLICY: dict[str, dict[str, Any]] = {
    "b-dfab": {"setpoint": "assumption_dependent",
               "notes": ["SET_SETPOINT results are assumption-dependent: the meaning of the DFAB setpoint is unconfirmed"]},
    "b-solace": {"setpoint": "unsupported",
                 "notes": ["SET_SETPOINT unsupported: setpoint evidence inconclusive or near-zero controller gain"]},
    "b-umar": {"setpoint": "unsupported",
               "notes": ["SET_SETPOINT unsupported: near-zero controller gains",
                         "temperature results weak: the thermal model is no better than persistence at 1 h and 24 h"]},
}
ENVELOPE_VARS = {"To": "outdoor_temperature_degc", "Trm": "outdoor_running_mean_degc", "I": "solar_kw_m2",
                 "Tmeas": "air_temperature_degc", "sp": "setpoint_degc", "u": "valve_position"}
PERCENTILES = (1.0, 99.0)
CLOSED = 1e-3               # valve at or below this is closed (as control.saturation)
# Controller protocols a pairing may use (research doc 9.9, 13.10). m2.2 (R2, not adopted) and any unknown
# protocol are refused at creation, composition and activation. Migration V11 holds the same list in
# twin.check_model_pairing and the constraint model_pairing_active_protocol_ck: change both together,
# in a new migration.
APPROVED_CONTROL_PROTOCOLS = ("m2", "m2.1")
DEFAULT_PROTOCOL = "m2"     # control models from milestone 2 carry no protocol field

COLUMNS = """id::text AS pairing_id, building_id, thermal_model_id::text, control_model_id::text, status, protocol,
             scope, scenario_envelope, checks, composed_at, activated_at, note, created_by, created_at"""


def pairing_id(thermal_model_id: str, control_model_id: str) -> str:
    """Deterministic id from the two model ids (the same rule as the V10 backfill)."""
    h = hashlib.md5(f"model_pairing:{thermal_model_id}:{control_model_id}".encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


# ---------------------------------------------------------------- reading

def get(conn: psycopg.Connection, pid: str, lock: bool = False) -> dict[str, Any]:
    row = conn.execute(f"SELECT {COLUMNS} FROM twin.model_pairing WHERE id = %s::uuid" + (" FOR UPDATE" if lock else ""),
                       (_uuid(pid, "pairing"),)).fetchone()
    if row is None:
        raise ApiError("NOT_FOUND", f"Pairing '{pid}' not found")
    return row


def list_pairings(conn: psycopg.Connection, building_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
    return conn.execute(f"""SELECT {COLUMNS} FROM twin.model_pairing
                             WHERE (%s::text IS NULL OR building_id = %s) AND (%s::text IS NULL OR status = %s)
                             ORDER BY building_id, created_at, id""", (building_id, building_id, status, status)).fetchall()


def summary(row: dict[str, Any]) -> dict[str, Any]:
    scope = row["scope"] or {}
    return {k: row[k] for k in ("pairing_id", "building_id", "status", "protocol", "thermal_model_id", "control_model_id")} | {
        "supported_zones": sorted(scope.get("zones", {})), "energy_basis": (scope.get("energy") or {}).get("basis"),
        "composed": row["composed_at"] is not None, "checks_ok": (row["checks"] or {}).get("ok"),
        "activated_at": row["activated_at"].isoformat() if row["activated_at"] else None, "note": row["note"]}


# ---------------------------------------------------------------- checks

def _uuid(value: str, label: str) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except ValueError:
        raise ApiError("VALIDATION_FAILED", f"{label} id '{value}' is not a uuid") from None


def _model(conn: psycopg.Connection, model_id: str, label: str) -> dict[str, Any]:
    return registry.get(conn, SERVICE, _uuid(model_id, f"{label} model"))


def check(conn: psycopg.Connection, building_id: str, thermal_model_id: str, control_model_id: str,
          for_activation: bool = False, row: dict[str, Any] | None = None) -> dict[str, Any]:
    """All pairing checks, each {ok, detail}; never raises for a failed check (see require)."""
    from twin import training
    out: dict[str, dict[str, Any]] = {}

    def put(name: str, ok: bool, detail: str) -> None:
        out[name] = {"ok": bool(ok), "detail": detail}

    b = conn.execute("SELECT id FROM core.building WHERE id = %s", (building_id,)).fetchone()
    put("building_known", b is not None, building_id)
    put("building_not_excluded", building_id not in EXCLUDED_BUILDINGS, EXCLUDED_BUILDINGS.get(building_id, "supported"))
    t = _model(conn, thermal_model_id, "thermal")
    c = _model(conn, control_model_id, "control")
    tw = conn.execute("SELECT building_id FROM twin.twin_model WHERE id = %s", (thermal_model_id,)).fetchone()
    tm, cm = t["metrics"] or {}, c["metrics"] or {}
    put("thermal_is_thermal_model", tm.get("kind") == training.KIND and tw is not None,
        f"kind {tm.get('kind')}, twin.twin_model row {'present' if tw else 'missing'}")
    put("control_is_control_model", cm.get("kind") == "control", f"kind {cm.get('kind')}")
    protocol = control_protocol(c)
    put("control_protocol_approved", protocol in APPROVED_CONTROL_PROTOCOLS,
        f"protocol {protocol}; approved: {', '.join(APPROVED_CONTROL_PROTOCOLS)}")
    put("thermal_same_building", t["building_id"] == building_id and (tw or {}).get("building_id") == building_id,
        f"thermal model building {t['building_id']}")
    put("control_same_building", c["building_id"] == building_id, f"control model building {c['building_id']}")
    put("control_fitted_on_thermal", cm.get("thermal_model_id") == thermal_model_id,
        f"control model was fitted against thermal model {cm.get('thermal_model_id')}")
    put("thermal_usable", t["status"] in USABLE, f"status {t['status']}")
    put("control_usable", c["status"] in USABLE, f"status {c['status']}")
    put("thermal_test_scored", bool(tm.get("test_scored_at")), str(tm.get("test_scored_at")))
    put("control_test_scored", bool(cm.get("test_scored_at")), str(cm.get("test_scored_at")))
    if out["control_fitted_on_thermal"]["ok"] and out["control_is_control_model"]["ok"]:
        try:   # verifies both artefact hashes and the bundle's own record of its thermal model
            cb = registry.load(c)
            registry.load(t)
            put("artefacts_intact", True, "artefact SHA-256 verified")
            put("bundle_fitted_on_thermal", cb.get("thermal_model_id") == thermal_model_id,
                f"bundle thermal_model_id {cb.get('thermal_model_id')}")
        except ApiError as exc:
            put("artefacts_intact", False, exc.detail)
    if row is not None:
        put("composed", row["composed_at"] is not None and bool((row["scope"] or {}).get("zones")),
            "scope and envelope composed" if row["composed_at"] else "run 'pairing-compose' first")
    needed = [k for k in out if k not in ("thermal_test_scored", "control_test_scored", "composed")]
    if for_activation:
        needed = list(out)
    return {"ok": all(out[k]["ok"] for k in needed), "for_activation": for_activation, "checks": out,
            "failed": [k for k in needed if not out[k]["ok"]], "checked_at": datetime.now(timezone.utc).isoformat()}


def control_protocol(model: dict[str, Any]) -> str:
    """The controller protocol recorded in a control model's metrics. Missing and JSON null both mean
    milestone 2, as in the database (COALESCE(metrics ->> 'protocol', 'm2'), migration V11)."""
    protocol = (model["metrics"] or {}).get("protocol")
    return DEFAULT_PROTOCOL if protocol is None else str(protocol)


def require(report: dict[str, Any]) -> None:
    if report["ok"]:
        return
    failed = report["failed"]
    detail = "; ".join(f"{k}: {report['checks'][k]['detail']}" for k in failed)
    code = "CONFLICT" if set(failed) <= {"thermal_test_scored", "control_test_scored", "composed", "thermal_usable",
                                          "control_usable"} else "VALIDATION_FAILED"
    raise ApiError(code, f"Pairing checks failed: {detail}", errors=[{"field": k, "message": report["checks"][k]["detail"]}
                                                                     for k in failed])


# ---------------------------------------------------------------- life cycle

def create(conn: psycopg.Connection, building_id: str, thermal_model_id: str, control_model_id: str,
           note: str | None = None, created_by: str | None = None) -> dict[str, Any]:
    """A DRAFT pairing of explicitly named models. Refuses mismatched models and duplicates."""
    report = check(conn, building_id, thermal_model_id, control_model_id)
    require(report)
    pid = pairing_id(thermal_model_id, control_model_id)
    if conn.execute("SELECT 1 FROM twin.model_pairing WHERE thermal_model_id = %s AND control_model_id = %s",
                    (thermal_model_id, control_model_id)).fetchone():
        raise ApiError("CONFLICT", f"These models are already paired (pairing {pid})")
    protocol = control_protocol(registry.get(conn, SERVICE, control_model_id))
    conn.execute("""INSERT INTO twin.model_pairing (id, building_id, thermal_model_id, control_model_id, status, protocol,
                                                    checks, note, created_by)
                    VALUES (%s, %s, %s, %s, 'DRAFT', %s, %s, %s, %s)""",
                 (pid, building_id, thermal_model_id, control_model_id, protocol, Jsonb(report), note, created_by))
    return get(conn, pid)


def validate(conn: psycopg.Connection, pid: str) -> dict[str, Any]:
    """Runs every check (activation included) and stores the report; never changes the status."""
    row = get(conn, pid, lock=True)
    report = check(conn, row["building_id"], row["thermal_model_id"], row["control_model_id"], for_activation=True, row=row)
    conn.execute("UPDATE twin.model_pairing SET checks = %s WHERE id = %s", (Jsonb(report), pid))
    return report


def compose(conn: psycopg.Connection, pid: str) -> dict[str, Any]:
    """Stores the scope and the training-split envelope of a DRAFT pairing (read-only on the models)."""
    row = get(conn, pid, lock=True)
    if row["status"] != "DRAFT":
        raise ApiError("CONFLICT", f"Pairing {pid} is {row['status']}; only DRAFT pairings are composed")
    require(check(conn, row["building_id"], row["thermal_model_id"], row["control_model_id"]))
    t = registry.get(conn, SERVICE, row["thermal_model_id"])
    c = registry.get(conn, SERVICE, row["control_model_id"])
    tb, cb = registry.load(t), registry.load(c)
    scope = compose_scope(row["building_id"], tb, cb, row["protocol"])
    envelope = compose_envelope(conn, row["building_id"], tb, cb, sorted(scope["zones"]))
    conn.execute("UPDATE twin.model_pairing SET scope = %s, scenario_envelope = %s, composed_at = now() WHERE id = %s",
                 (Jsonb(scope), Jsonb(envelope), pid))
    return get(conn, pid)


def activate(conn: psycopg.Connection, pid: str, replace: bool = False) -> dict[str, Any]:
    """Makes a composed, fully checked pairing the building's ACTIVE one. Another ACTIVE pairing of the
    building is a CONFLICT unless replace=True, which retires it in the same transaction."""
    with conn.transaction():
        row = get(conn, pid, lock=True)
        if row["status"] == "ACTIVE":
            return row
        report = check(conn, row["building_id"], row["thermal_model_id"], row["control_model_id"], for_activation=True, row=row)
        conn.execute("UPDATE twin.model_pairing SET checks = %s WHERE id = %s", (Jsonb(report), pid))
        require(report)
        current = conn.execute("SELECT id::text FROM twin.model_pairing WHERE building_id = %s AND status = 'ACTIVE' FOR UPDATE",
                               (row["building_id"],)).fetchone()
        if current and not replace:
            raise ApiError("CONFLICT", f"'{row['building_id']}' already has ACTIVE pairing {current['id']}; "
                                       "retire it or activate with replace")
        _switch(conn, pid, current["id"] if current else None)
    return get(conn, pid)


def _switch(conn: psycopg.Connection, pid: str, current: str | None) -> None:
    if current:
        conn.execute("UPDATE twin.model_pairing SET status = 'RETIRED' WHERE id = %s", (current,))
    conn.execute("UPDATE twin.model_pairing SET status = 'ACTIVE', activated_at = now() WHERE id = %s", (pid,))


def retire(conn: psycopg.Connection, pid: str) -> dict[str, Any]:
    row = get(conn, pid, lock=True)
    if row["status"] != "RETIRED":
        conn.execute("UPDATE twin.model_pairing SET status = 'RETIRED' WHERE id = %s", (pid,))
    return get(conn, pid)


# ---------------------------------------------------------------- composition

def compose_scope(building_id: str, tbundle: dict[str, Any], cbundle: dict[str, Any], protocol: str) -> dict[str, Any]:
    """Supported zones and actions, excluded zones with reasons, and energy availability."""
    if protocol not in APPROVED_CONTROL_PROTOCOLS:
        raise ApiError("VALIDATION_FAILED", f"Controller protocol '{protocol}' is not approved for pairings "
                                            f"(approved: {', '.join(APPROVED_CONTROL_PROTOCOLS)})")
    policy = POLICY.get(building_id, {"setpoint": "unsupported", "notes": []})
    zones: dict[str, Any] = {}
    excluded: dict[str, str] = {}
    for z, tp in sorted(tbundle["zones"].items()):
        cp = cbundle["zones"].get(z)
        if not tp["plausibility"]["plausible"]:
            excluded[z] = "thermal model physically implausible"
        elif cp is None:
            excluded[z] = f"no controller: {cbundle['skipped'].get(z, 'not fitted')}"
        elif not cp["plausibility"]["plausible"]:
            excluded[z] = "controller physically implausible"
        else:
            actions = list(BASE_ACTIONS)
            setpoint = policy["setpoint"]
            if setpoint != "unsupported":
                actions.append("SET_SETPOINT")
            lag = cp.get("lag") or {}
            zones[z] = {"actions": actions, "setpoint": setpoint, "valve_kind": tp["kind"],
                        "thermal_structure": tp["structure"], "controller_structure": cp["structure"],
                        "setpoint_evidence": cp["setpoint_evidence"],
                        "valve_time_constant_h": (round(float(lag["valve_time_constant_h"]), 3)
                                                  if lag.get("selected") else 0.0)}
    for z, reason in sorted(cbundle["skipped"].items()):
        if z not in tbundle["zones"]:
            excluded[z] = reason
    power = cbundle.get("power")
    if power:
        fit = power["fits"][power["structure"]]
        energy = {"basis": "HVAC_THERMAL", "power_structure": power["structure"],
                  "zero_valve_kw": round(control.zero_valve_kw(fit), 6),
                  "notes": ["thermal energy (heat delivered plus heat removed), not electricity: no cost or CO2"]}
        others = sorted(z for z, tp in tbundle["zones"].items() if tp["kind"] and z not in power["zones"])
        if others:
            energy["notes"].append(f"the meter also covers rooms the twin does not simulate ({', '.join(others)})")
        if power["structure"] not in control.OFFSET_FREE:
            energy["notes"].append(f"power model has a constant offset of {fit['p0_kw']:.3f} kW: cooling differences "
                                   "are biased (milestone-2 model; comparison only)")
    else:
        energy = {"basis": "UNAVAILABLE", "notes": [f"'{building_id}' has no HVAC power measurement"]}
    return {"building_id": building_id, "protocol": protocol, "zones": zones, "excluded_zones": excluded,
            "unsupported_actions": {"SCHEDULE_SHIFT": "not supported by the data-driven twin"},
            "energy": energy, "notes": [*policy["notes"],
                                        "no intervention ground truth: intervention results are extrapolations"],
            "source": "approved milestone-3 scope (research doc 9.9)"}


def compose_envelope(conn: psycopg.Connection, building_id: str, tbundle: dict[str, Any], cbundle: dict[str, Any],
                     zones: list[str]) -> dict[str, Any]:
    """1st/99th percentiles (and counts) of inputs and states per zone and heating/cooling mode, over the
    training split only; the longest closed-valve run seen in training."""
    from twin import training
    info = building_info(conn, building_id)
    start, end = window(info.split, "train")
    loaded = load(conn, info, start - LOOKBACK, end)
    rows = training.mask(loaded.grid, start, end)
    out: dict[str, Any] = {"split": "train", "start": start.isoformat(), "end": end.isoformat(),
                           "percentiles": list(PERCENTILES), "zones": {}}
    for z in zones:
        if z not in loaded.zones:
            continue
        tp, cp = tbundle["zones"][z], cbundle["zones"][z]
        frame = rc.zone_frame(loaded.weather, loaded.zones[z]).loc[rows]
        trm = frame["Trm"].to_numpy(float)
        m = np.full(len(frame), np.nan)
        ok = np.isfinite(trm)
        m[ok] = control.mode(tp["kind"], tp["params"], trm[ok])
        zone_env: dict[str, Any] = {}
        for name, sign in (("heating", 1.0), ("cooling", -1.0)):
            sel = m == sign
            entry: dict[str, Any] = {"steps": int(sel.sum())}
            for col, label in ENVELOPE_VARS.items():
                x = frame[col].to_numpy(float)[sel]
                x = x[np.isfinite(x)]
                entry[label] = ([round(float(v), 4) for v in np.percentile(x, PERCENTILES)] + [int(len(x))]
                                if len(x) else None)
            zone_env[name] = entry
        u = frame["u"].to_numpy(float)
        zone_env["valve_closed_longest_h"] = round(_longest(np.isfinite(u) & (u <= CLOSED)) * rc.DT_H, 2)
        zone_env["switch_over_trm_degc"] = cp.get("switch_over_trm_degc")
        out["zones"][z] = zone_env
    return out


def _longest(flag: np.ndarray) -> int:
    best = run = 0
    for f in flag:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


# ---------------------------------------------------------------- convenience for the CLI

def create_and_compose(building_id: str, thermal_model_id: str, control_model_id: str, note: str | None = None,
                       created_by: str | None = None) -> dict[str, Any]:
    with db.connect() as conn:
        row = create(conn, building_id, thermal_model_id, control_model_id, note, created_by)
        conn.commit()
        return compose(conn, row["pairing_id"])

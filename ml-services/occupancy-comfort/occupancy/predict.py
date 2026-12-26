"""Occupancy predictions, comfort forecasts, comfort evaluation, comfort constraints and zone comfort scores."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from bm_common import db, registry
from bm_common.problems import ApiError
from occupancy import CONTRACT_VERSION, SERVICE, STEP_MIN, algorithms, comfort, comfort_forecast, comfort_model
from occupancy import comfort_range, constraints, features
from occupancy.data import LOOKBACK, Signal, building_info, load_holidays, load_zones, zone_info

MAX_SCORE_DAYS = 92


def _iso(ts: pd.Timestamp) -> str:
    return ts.isoformat().replace("+00:00", "Z")


def _provenance(row: dict[str, Any] | None) -> dict[str, Any]:
    out = {"module": SERVICE, "generated_at": datetime.now(timezone.utc).isoformat(), "contract_version": CONTRACT_VERSION}
    if row:
        out.update(model_id=row["model_id"], model_version=row["version"], dataset_id=row["dataset_id"])
    return out


def _active_occupancy_model(conn, building_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    row = conn.execute(f"""SELECT {registry.COLUMNS} FROM ml.model WHERE module = %s AND building_id = %s
                           AND status = 'ACTIVE' AND metrics ->> 'kind' = 'occupancy'""", (SERVICE, building_id)).fetchone()
    if row is None:
        raise ApiError("MODEL_NOT_READY", f"No active occupancy model for building '{building_id}'")
    return row, registry.load(row)


def _assumptions(gaps: dict[str, dict[str, set]], frame: pd.DataFrame, sensors: list[str]) -> list[dict[str, Any]]:
    """gaps: missing input column -> horizons it affects and how their models treat it."""
    by_field: dict[str, dict[str, Any]] = {}
    for h in sorted({h for g in gaps.values() for h in g["horizons"]}):
        columns = {c for c, g in gaps.items() if h in g["horizons"]}
        for name, reason in features.missing_inputs(columns, frame, sensors, LOOKBACK.days).items():
            e = by_field.setdefault(name, {"reasons": [], "horizons": []})
            e["horizons"].append(h)
            if reason not in e["reasons"]:
                e["reasons"].append(reason)
    treatment = " or ".join(sorted({t for g in gaps.values() for t in g["treatments"]}))
    return [{"field": name, "value": None, "unit": None,
             "reason": f"{' and '.join(e['reasons'])}; affects horizons {', '.join(map(str, e['horizons']))} min; {treatment}"}
            for name, e in by_field.items()]


def predict_occupancy(req: dict[str, Any]) -> dict[str, Any]:
    """req is checked by main; issue_time is a UTC Timestamp. It names the newest step used: steps are
    labelled by their start, so the data run to 15 minutes after it (data_through)."""
    response, stored, _ = _occupancy(req)
    _store_predictions(stored)
    return response


def _store_predictions(rows: list[tuple]) -> None:
    with db.connect() as conn:
        with conn.cursor() as cur:
            cur.executemany("""INSERT INTO occ.prediction (id, zone_id, model_id, issued_at, target_ts, count, presence_prob, source)
                               VALUES (%s, %s, %s, %s, %s, %s, %s, 'PREDICTED')""", rows)


def _occupancy(req: dict[str, Any], signals: list[Signal] | None = None) -> tuple[dict[str, Any], list[tuple], dict[str, pd.DataFrame]]:
    """The response, the rows to store and the frames read. `signals` (comfort forecast) are read with them."""
    building_id, zone_ids, horizons = req["building_id"], req["zone_ids"], req["horizons_min"]
    issue = req["issue_time"].floor(f"{STEP_MIN}min")
    with db.connect() as conn:
        info = building_info(conn, building_id, need_split=False)
        known = {r["id"] for r in conn.execute("SELECT id FROM core.zone WHERE building_id = %s", (building_id,)).fetchall()}
        unknown = [z for z in zone_ids if z not in known]
        if unknown:
            raise ApiError("NOT_FOUND", f"Zones not found in building '{building_id}': {unknown}")
        no_occupancy = [z for z in zone_ids if z not in info.zones]
        if no_occupancy:
            raise ApiError("CAPABILITY_MISSING", f"Zones without measured occupancy: {no_occupancy}",
                           missing=["occupancy_measured"])
        row, bundle = _active_occupancy_model(conn, building_id)
        missing = [h for h in horizons if h not in bundle["models"]]
        if missing:
            raise ApiError("MODEL_NOT_READY", f"model {row['model_id']} was not trained for horizons {missing}")
        unseen = [z for z in zone_ids if z not in bundle["zones"]]
        if unseen:  # a zone indicator the model never saw would be all zeros
            raise ApiError("MODEL_NOT_READY", f"model {row['model_id']} was not trained on zones {unseen}; retrain it")
        frames = load_zones(conn, building_id, zone_ids, issue - LOOKBACK, issue + pd.Timedelta(minutes=STEP_MIN), signals)
        holidays = load_holidays(conn, bundle["timezone"])
    has_count = bundle["has_count"]
    out: dict[str, dict[str, Any]] = {}
    for zone in zone_ids:
        f = frames[zone]
        count = f.at[issue, "occupancy_count"] if has_count and "occupancy_count" in f else np.nan
        presence, measured = (s.at[issue] for s in features.occupied(f))  # the same definition the model was trained on
        if np.isnan(presence):
            continue
        out[zone] = {"zone_id": zone, "forecast": [], "current": {
            "count": None if np.isnan(count) else float(count), "presence": bool(presence > 0),
            "source": "MEASURED_COUNT" if not np.isnan(count) else "MEASURED_PRESENCE", "measured": bool(measured)}}
    absent = [z for z in zone_ids if z not in out]
    if absent:
        raise ApiError("VALIDATION_FAILED", f"no measured occupancy at issue_time {_iso(issue)} for zones {absent}",
                       errors=[{"field": "issue_time", "message": f"no observation for {absent}"}])
    stored = []
    gaps: dict[str, dict[str, dict[str, set]]] = {z: {} for z in zone_ids}
    no_count: dict[str, list[int]] = {z: [] for z in zone_ids}
    for h in horizons:
        fs = features.for_model(bundle, frames, h, holidays)
        at = (fs.meta["issue"] == issue).to_numpy()
        if sorted(fs.meta["zone"][at]) != sorted(zone_ids):  # every accepted zone has a feature row
            raise RuntimeError(f"feature rows at {_iso(issue)} do not match zones {zone_ids}")
        part = bundle["models"][h]
        X = fs.X[at].reindex(columns=part["columns"])
        served = None if part.get("count") is None else bundle.get("count_served", "MODEL")
        for m in (part["presence"], part["count"] if served == "MODEL" else None):
            treatment = None if m is None else algorithms.missing_treatment(m)
            if treatment is None:
                continue
            read = algorithms.inputs_of(m, X)   # looked at only: the model gets the same values, gaps included
            for zone, empty in zip(fs.meta["zone"][at], read.isna().to_numpy()):
                for column in read.columns[empty]:
                    g = gaps[zone].setdefault(column, {"horizons": set(), "treatments": set()})
                    g["horizons"].add(h)
                    g["treatments"].add(treatment)
        prob = algorithms.presence_prob(part["presence"], X)
        if served == "PERSISTENCE":
            cnt, (lo, hi) = fs.persistence["count_now"].to_numpy(dtype=float)[at], part["persistence_q"]
        elif served == "MODEL":
            cnt, (lo, hi) = algorithms.count_pred(part["count"], X), part["count_q"]
        target = issue + pd.Timedelta(minutes=h)
        for j, zone in enumerate(fs.meta["zone"][at]):
            p = {"horizon_min": h, "lead_time_min": h - STEP_MIN, "target_time": _iso(target),
                 "presence_prob": round(float(prob[j]), 4), "count": None, "count_lower": None, "count_upper": None,
                 "count_method": None}
            if served and np.isnan(cnt[j]):
                no_count[zone].append(h)
            elif served:
                p.update(count_method=served, count=round(float(cnt[j]), 2), count_lower=round(max(0.0, float(cnt[j] + lo)), 2),
                         count_upper=round(max(0.0, float(cnt[j] + hi)), 2))
            out[zone]["forecast"].append(p)
            stored.append((str(uuid.uuid4()), zone, row["model_id"], issue.to_pydatetime(), target.to_pydatetime(),
                           p["count"], p["presence_prob"]))
    for zone in zone_ids:
        out[zone]["assumptions"] = _assumptions(gaps[zone], frames[zone], bundle["sensors"])
        if no_count[zone]:
            out[zone]["assumptions"].append({
                "field": "count", "value": None, "unit": None, "reason": "no count at the issue time, so no count is "
                f"predicted; affects horizons {', '.join(map(str, no_count[zone]))} min"})
    return {"data_through": _iso(issue + pd.Timedelta(minutes=STEP_MIN)),
            "predictions": [out[z] for z in zone_ids], "provenance": _provenance(row)}, stored, frames


def forecast_comfort(req: dict[str, Any]) -> dict[str, Any]:
    """Future comfort per zone. The data are read once, for both models and all horizons.

    A forecast is not a what-if: it assumes the building goes on being operated as in the past, and must
    not be used to say what a setpoint change would do (S4's task)."""
    building_id, zone_ids, horizons = req["building_id"], req["zone_ids"], req["horizons_min"]
    standard = req.get("standard") or "ISO7730_PMV"
    issue = req["issue_time"].floor(f"{STEP_MIN}min")
    with db.connect() as conn:
        row = conn.execute(f"""SELECT {registry.COLUMNS} FROM ml.model WHERE module = %s AND building_id = %s
                               AND status = 'ACTIVE' AND metrics ->> 'kind' = %s""", (SERVICE, building_id, comfort_forecast.KIND)).fetchone()
        bundle = registry.load(row) if row else None
    occupancy, stored, frames = _occupancy(req, bundle["signals"] if bundle else [])
    if bundle:
        untrained = [h for h in horizons if h not in bundle["models"]]
        unseen = [z for z in zone_ids if z not in bundle["zones"]]
        if untrained or unseen:
            raise ApiError("MODEL_NOT_READY", f"comfort-forecast model {row['model_id']} was not trained for "
                                              + (f"horizons {untrained}" if untrained else f"zones {unseen}"))
    now = {z: {k: float(frames[z].at[issue, c]) if c in frames[z] else np.nan for k, c in
               (("temperature", "zone_air_temperature"), ("humidity", "indoor_humidity"), ("outdoor", "outdoor_temperature"))} for z in zone_ids}
    cold = [z for z in zone_ids if np.isnan(now[z]["temperature"])]
    if cold:
        raise ApiError("CAPABILITY_MISSING", f"no zone temperature at issue_time {_iso(issue)} for zones {cold}", missing=["zone_air_temperature"])
    if standard == "ADAPTIVE_EN16798" and any(np.isnan(v["outdoor"]) for v in now.values()):
        raise ApiError("CAPABILITY_MISSING", f"no outdoor temperature at issue_time {_iso(issue)}; {standard} needs it", missing=["outdoor_temperature"])
    dataset_id = occupancy["provenance"]["dataset_id"]
    with db.connect() as conn:
        available = {r["point_type"] for r in conn.execute("SELECT DISTINCT point_type FROM core.point WHERE dataset_id = %s", (dataset_id,)).fetchall()}
    method = bundle["served"] if bundle else "PERSISTENCE"
    by_zone = {p["zone_id"]: p for p in occupancy["predictions"]}
    points: dict[str, list[dict[str, Any]]] = {z: [] for z in zone_ids}
    gaps: dict[str, dict[str, dict[str, set]]] = {z: {} for z in zone_ids}
    given = {k: req[k] for k in ("air_velocity_mps", "metabolic_rate_met", "clothing_clo") if req.get(k) is not None}
    for i, h in enumerate(horizons):
        part = bundle["models"][h] if bundle else {}
        ahead = {z: (now[z]["temperature"], now[z]["humidity"]) for z in zone_ids}
        if method == "MODEL":
            presence = pd.Series({(z, issue): by_zone[z]["forecast"][i]["presence_prob"] for z in zone_ids})
            fr = comfort_forecast.for_model(bundle, frames, h, presence)
            at = (fr.meta["issue"] == issue).to_numpy()
            out = comfort_forecast.predict(part, fr, at)
            ahead = {z: (float(t), float(r)) for z, t, r in zip(fr.meta["zone"][at], out["temperature"], out["humidity"])}
            X = fr.X[at].reindex(columns=part["columns"])
            for z, empty in zip(fr.meta["zone"][at], X.isna().to_numpy()):
                for column in X.columns[empty]:
                    g = gaps[z].setdefault(column, {"horizons": set(), "treatments": set()})
                    g["horizons"].add(h)
                    g["treatments"].add(algorithms.missing_treatment(part["temperature"]))
        items = [{"ref": z, "air_temperature_degc": ahead[z][0], "relative_humidity_pct": None if np.isnan(ahead[z][1]) else ahead[z][1],
                  "outdoor_temperature_degc": None if np.isnan(now[z]["outdoor"]) else now[z]["outdoor"], **given} for z in zone_ids]
        comfortable = comfort_range.comfortable_temperatures(comfort.fill_defaults(items), standard)
        for z, r, low, high in zip(zone_ids, comfort.evaluate(items, standard, available, dataset_id), *comfortable):
            o = by_zone[z]["forecast"][i]
            t, rh = ahead[z]
            limits = constraints.for_prediction(z, o["count"], o["presence_prob"], f"predicted for {o['target_time']}")
            people, why = comfort_range.expected_dissatisfied(o["count"], o["presence_prob"], r["ppd"])
            if not np.isnan(now[z]["outdoor"]):
                r["assumptions"].append({"field": "outdoor_temperature", "value": round(now[z]["outdoor"], 2), "unit": "degC",
                                         "reason": "value at the issue time used for the target time; no weather forecast is used"})
            errors = part["errors"][method] if part else {}
            t_low, t_high = errors.get("temperature", (np.nan, np.nan))
            rh_low, rh_high = errors.get("humidity", (np.nan, np.nan))
            points[z].append({
                **o, "forecast_method": method, "air_temperature_degc": round(t, 2),
                "air_temperature_lower_degc": _number(t + t_low), "air_temperature_upper_degc": _number(t + t_high),
                "relative_humidity_pct": _number(rh), "relative_humidity_lower_pct": _number(np.clip(rh + rh_low, 0, 100)),
                "relative_humidity_upper_pct": _number(np.clip(rh + rh_high, 0, 100)),
                **{k: r[k] for k in ("pmv", "ppd", "comfort_class", "comfort_score", "within_limits")}, "limits": limits,
                "allowed_range": comfort_range.temperature_range(limits, t, (float(low), float(high))),
                "expected_dissatisfied": people, "expected_dissatisfied_reason": why, "assumptions": r["assumptions"]})
    _store_predictions(stored)
    return {"data_through": occupancy["data_through"], "occupancy_provenance": occupancy["provenance"], "comfort_provenance": _provenance(row),
            "forecasts": [{"zone_id": z, "forecast": points[z], "assumptions": by_zone[z]["assumptions"] + _missing_comfort_inputs(gaps[z]),
                           "current": {"occupancy": by_zone[z]["current"], "air_temperature_degc": round(now[z]["temperature"], 2),
                                       "relative_humidity_pct": _number(now[z]["humidity"]), "outdoor_temperature_degc": _number(now[z]["outdoor"])}}
                          for z in zone_ids]}


def _number(v: float) -> float | None:
    return None if np.isnan(v) else round(float(v), 2)


def _missing_comfort_inputs(gaps: dict[str, dict[str, set]]) -> list[dict[str, Any]]:
    """One entry per input of the comfort-forecast model with a missing value."""
    fields: dict[str, dict[str, set]] = {}
    for column, g in gaps.items():
        e = fields.setdefault(comfort_forecast.input_name(column), {"horizons": set(), "treatments": set()})
        e["horizons"] |= g["horizons"]
        e["treatments"] |= g["treatments"]
    return [{"field": f"comfort_forecast.{name}", "value": None, "unit": None,
             "reason": f"no value for part of this input; affects horizons {', '.join(map(str, sorted(e['horizons'])))} min; "
                       + " or ".join(sorted(e["treatments"]))} for name, e in sorted(fields.items())]


def evaluate_comfort(req: dict[str, Any]) -> dict[str, Any]:
    items, standard, dataset_id = req["items"], req.get("standard") or "ISO7730_PMV", req.get("dataset_id")
    available = None
    learned = None
    with db.connect() as conn:
        if dataset_id is not None:
            if conn.execute("SELECT 1 FROM core.dataset WHERE id = %s", (dataset_id,)).fetchone() is None:
                raise ApiError("NOT_FOUND", f"Dataset '{dataset_id}' not found")
            available = {r["point_type"] for r in conn.execute(
                "SELECT DISTINCT point_type FROM core.point WHERE dataset_id = %s", (dataset_id,)).fetchall()}
        learned = comfort_model.active(conn)
    results = comfort.evaluate(items, standard, available, dataset_id)
    row = None
    if learned is not None:
        row, bundle = learned
        X, _ = comfort_model.featurise(items)
        classes = comfort_model.predict_class(bundle["model"], X[bundle["columns"]])
        for r, c in zip(results, classes):
            if c != r["comfort_class"]:
                r["assumptions"].append({"field": "comfort_class", "value": r["comfort_class"], "unit": None,
                                         "reason": "PMV class; comfort_class comes from the learned model"})
            r["comfort_class"] = str(c)
    return {"results": results, "provenance": _provenance(row)}


def comfort_constraints(zone_id: str, count: float | None, at: pd.Timestamp | None) -> dict[str, Any]:
    with db.connect() as conn:
        zone = zone_info(conn, zone_id)
        if count is not None or at is None:
            return constraints.constraints(zone_id, count, None, "given" if count is not None else None)
        t = at.floor(f"{STEP_MIN}min")
        f = load_zones(conn, zone["building_id"], [zone_id], t, t + pd.Timedelta(minutes=STEP_MIN))[zone_id]
        c = f["occupancy_count"].iloc[0] if "occupancy_count" in f else np.nan
        p, measured = (s.iloc[0] for s in features.occupied(f))
        if not np.isnan(p):
            count_now = None if np.isnan(c) else float(c)
            if measured:
                return constraints.constraints(zone_id, count_now, bool(p > 0), f"measured at {_iso(t)}")
            return constraints.for_filled(zone_id, count_now, bool(p > 0), f"filled in over a gap at {_iso(t)}")
        # the forecast issued last before the target time (issued_at is the forecast's issue time)
        pred = conn.execute("""SELECT count, presence_prob FROM occ.prediction WHERE zone_id = %s AND target_ts = %s
                                 AND issued_at <= %s ORDER BY issued_at DESC, target_ts LIMIT 1""",
                            (zone_id, t.to_pydatetime(), t.to_pydatetime())).fetchone()
    if pred is not None:
        return constraints.for_prediction(zone_id, pred["count"], pred["presence_prob"], f"predicted for {_iso(t)}")
    return constraints.constraints(zone_id, None, None)


def zone_score(zone_id: str, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    """ISO 7730 PMV at each 15-min step with an indoor temperature, except steps known to be
    unoccupied. Steps with unknown occupancy are scored (as for the constraints, unknown is
    treated as occupied); a zone without occupancy data has every step scored. Occupancy filled in
    over a gap is a guess and counts as unknown, so only a measured empty step is left out.
    violation_zone_h counts the hours with |PMV| > 0.5; assessed_h is the hours scored and
    unknown_occupancy_h the part of them with unknown occupancy. With nothing to assess,
    assessed_h is 0 and mean_pmv null (comfort_score 1, no violation)."""
    with db.connect() as conn:
        zone = zone_info(conn, zone_id)
        f = load_zones(conn, zone["building_id"], [zone_id], start, end)[zone_id]
    if "zone_air_temperature" not in f or f["zone_air_temperature"].notna().sum() == 0:
        raise ApiError("CAPABILITY_MISSING", f"Zone '{zone_id}' has no air temperature in the window",
                       missing=["zone_air_temperature"])
    f = f[f["zone_air_temperature"].notna()]
    presence, measured = features.occupied(f)
    presence = presence.where(measured)
    f, presence = f[presence != 0], presence[presence != 0]   # NaN != 0: unknown is kept
    hours = STEP_MIN / 60
    if f.empty:
        return {"zone_id": zone_id, "comfort_score": 1.0, "violation_zone_h": 0.0, "mean_pmv": None,
                "assessed_h": 0.0, "unknown_occupancy_h": 0.0}
    nan = pd.Series(np.nan, index=f.index)
    items = [{"ref": str(i), "air_temperature_degc": float(t),
              "relative_humidity_pct": None if pd.isna(rh) else float(rh),
              "outdoor_temperature_degc": None if pd.isna(to) else float(to)}
             for i, (t, rh, to) in enumerate(zip(f["zone_air_temperature"], f.get("indoor_humidity", nan),
                                                f.get("outdoor_temperature", nan)))]
    pmv, _ = comfort.pmv_ppd(comfort.fill_defaults(items), "ISO7730_PMV")
    return {"zone_id": zone_id, "comfort_score": round(float(np.mean(comfort.comfort_score(pmv))), 4),
            "violation_zone_h": round(float(np.sum(np.abs(pmv) > comfort.PMV_LIMIT)) * hours, 2),
            "mean_pmv": round(float(np.mean(pmv)), 3), "assessed_h": round(len(f) * hours, 2),
            "unknown_occupancy_h": round(float(presence.isna().sum()) * hours, 2)}

"""Training, selection and evaluation of the per-zone RC thermal twin (milestone 1 of S4).

Protocol (as S1-S3):
- every model (both RC structures and the ARX and direct-linear baselines) is fitted on training
  rows only; a training run's targets never leave the training split;
- per zone, the RC structure is selected on validation by the mean RMSE over the 1-h, 6-h and
  24-h simulations. Physically plausible structures are preferred, and among them the simpler
  (1R1C) unless 2R2C lowers the criterion by at least 2 % (PARSIMONY). Fixed on synthetic data before
  any real-data run: 24 h alone was rejected because a run of exactly one day lines up with the
  daily cycle; without the parsimony rule a degenerate 2R2C won by a hair on a 1R1C zone;
- the test split is read only by `evaluate(split="test")`, and only once per model: a second test
  evaluation is refused (409), so test results cannot be used to choose anything.

Evaluation runs start every hour; a run counts when its inputs are complete and the temperature
is measured at its start and end. Each horizon (1 h, 6 h, 24 h) compares all models on the same
runs. Errors are of the simulated temperature at the end of the run, driven by measured inputs
(outdoor temperature, sun and the measured valve opening: an open-loop check of the thermal model;
the controller that sets the valve in what-if runs is milestone 2).

The building HVAC meter (DFAB only) is never a model input: it is used once, on validation, to
check that the valve model heats and cools at the right times (sign agreement).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb

from bm_common import db, registry, validation
from bm_common.problems import ApiError
from twin import ALGORITHMS, SERVICE, rc
from twin.data import LOOKBACK, Loaded, building_info, load, window

log = logging.getLogger("bm.twin")
Progress = Callable[[float, str], None]
KIND = "thermal"
FEATURE_SET = "OUTDOOR_SOLAR_VALVE"
SPLITS = {"default": "validation", "validation": "validation", "test": "test"}
MIN_FIT_RUNS = 20                 # 24-h training runs a zone needs (5 days of complete data)
HVAC_SIGN_MIN_KW = 0.5
MODELS = ("persistence", "arx", "direct")
SELECTION_CRITERION = "mean validation RMSE of 1h, 6h and 24h simulations"
PARSIMONY = 0.02


def spec(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ApiError("VALIDATION_FAILED", "Training request must be a JSON object")
    if payload.get("algorithm") == "pi":
        from twin import control_training
        return control_training.spec(payload)
    errors: validation.Errors = []
    config = payload.get("config")
    if config is None:
        config = {}
    elif not isinstance(config, dict):
        errors.append({"field": "config", "message": "must be an object"})
        config = {}
    building_id, algorithm = payload.get("building_id"), payload.get("algorithm")
    if not isinstance(building_id, str) or not building_id:
        errors.append({"field": "building_id", "message": "required string"})
    if algorithm != "rc":
        errors.append({"field": "algorithm", "message": f"one of {list(ALGORITHMS)}"})
    structures = config.get("structures", list(rc.STRUCTURES))
    if (not isinstance(structures, list) or not structures or len(set(structures)) != len(structures)
            or any(s not in rc.STRUCTURES for s in structures)):
        errors.append({"field": "config.structures", "message": f"non-empty list without duplicates from {list(rc.STRUCTURES)}"})
    for key in config:
        if key != "structures":
            errors.append({"field": f"config.{key}", "message": "unknown; allowed: ['structures']"})
    split = payload.get("split")
    if split not in (None, "default"):
        errors.append({"field": "split", "message": "training always fits on train and selects on validation; omit or 'default'"})
    validation.raise_if(errors, "Invalid training request")
    return {"building_id": building_id, "algorithm": algorithm, "structures": list(structures)}


def check_evaluate(model_ids: Any, split: Any) -> str:
    errors: validation.Errors = []
    validation.str_list(model_ids, "model_ids", errors, max_items=50)
    if not isinstance(split, str) or split not in SPLITS:
        errors.append({"field": "split", "message": f"one of {list(SPLITS)}"})
    validation.raise_if(errors)
    return SPLITS[split]


def check_evaluable(row: dict[str, Any]) -> None:
    """Refuses (403) evaluation of a model trained under an unapproved research protocol (m2.2), on any split,
    so it can neither be queued nor use up its one test scoring. Other models are unaffected."""
    from twin import control_training
    control_training.require_research_approval((row["metrics"] or {}).get("protocol"), "evaluation")


def mask(index: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    return np.asarray((index >= start) & (index < end))


def score_zone(frame: pd.DataFrame, rows: np.ndarray, part: dict[str, Any], models: list[str]) -> dict[str, Any]:
    """Errors per horizon and model on the same runs, and the share of the split's temperatures that
    are gap-filled (never targets)."""
    out: dict[str, Any] = {}
    have = frame.loc[rows, "T"].notna()
    out["gap_filled_share"] = float((have & frame.loc[rows, "Tmeas"].isna()).sum() / max(int(have.sum()), 1))
    for hname, H in rc.HORIZONS.items():
        seg = rc.segments(frame, rows, H, rc.EVAL_STRIDE, part["kind"])
        out[hname] = {m: rc.errors(rc.predict_end(m, seg, part, hname), seg) for m in models}
        out[hname]["runs"] = len(seg)
    return out


def envelope(frame: pd.DataFrame, rows: np.ndarray) -> dict[str, Any]:
    def rng(col: str) -> list[float] | None:
        x = frame.loc[rows, col].dropna()
        return [round(float(x.min()), 3), round(float(x.max()), 3)] if len(x) else None
    return {"air_temperature_degc": rng("Tmeas"), "valve_position": rng("u"), "outdoor_temperature_degc": rng("To"),
            "outdoor_running_mean_degc": rng("Trm"), "solar_kw_m2": rng("I"), "setpoint_degc": rng("sp")}


def fit_zone(frame: pd.DataFrame, kind: str | None, train: np.ndarray, val: np.ndarray,
             structures: list[str]) -> dict[str, Any]:
    fit_runs = rc.segments(frame, train, rc.FIT_H, rc.FIT_STRIDE, kind)
    if len(fit_runs) < MIN_FIT_RUNS:
        raise ValueError(f"only {len(fit_runs)} complete 24-h training runs (need {MIN_FIT_RUNS})")
    arx = rc.one_step_init(frame, train, kind)
    fits: dict[str, Any] = {}
    for st in structures:
        starts = [arx] if st == "1r1c" else (rc.mass_starts(fits["1r1c"]["params"]) if "1r1c" in fits else [])
        fits[st] = rc.fit(st, kind, fit_runs, starts=starts)
    direct = {}
    for hname, H in rc.HORIZONS.items():
        direct[hname] = rc.fit_direct(rc.segments(frame, train, H, rc.EVAL_STRIDE, kind))
    part = {"kind": kind, "fits": fits, "arx": arx, "direct": direct, "train_runs": len(fit_runs)}
    val_scores = score_zone(frame, val, part, [*structures, *MODELS])
    crit = {}
    for st in structures:
        vals = [val_scores[h][st].get("rmse") for h in rc.HORIZONS]
        crit[st] = float(np.mean(vals)) if all(v is not None and np.isfinite(v) for v in vals) else None
    usable = {st: v for st, v in crit.items() if v is not None}
    if not usable:
        raise ValueError("no complete validation runs at every horizon to select a structure")
    checks = {st: rc.plausibility(st, kind, fits[st]["params"], fits[st]["at_bounds"]) for st in usable}
    selected = select(usable, {st: c["plausible"] for st, c in checks.items()})
    part.update({"structure": selected, "params": fits[selected]["params"], "validation": val_scores,
                 "selection": {"criterion": SELECTION_CRITERION, "parsimony": PARSIMONY, "values": crit,
                               "plausible": {st: c["plausible"] for st, c in checks.items()}},
                 "plausibility": checks[selected],
                 "envelope": envelope(frame, train)})
    return part


def select(crit: dict[str, float], plausible: dict[str, bool]) -> str:
    """Plausible before implausible; then the simplest structure unless a more complex one is at least
    PARSIMONY better on the criterion."""
    pool = [st for st in rc.STRUCTURES if st in crit and plausible[st]] or [st for st in rc.STRUCTURES if st in crit]
    chosen = pool[0]
    for st in pool[1:]:
        if crit[st] < crit[chosen] * (1 - PARSIMONY):
            chosen = st
    return chosen


def hvac_sign_agreement(loaded: Loaded, parts: dict[str, dict[str, Any]], rows: np.ndarray) -> dict[str, float] | None:
    """Share of steps where the summed model valve heat has the sign of the measured HVAC meter
    (|meter| >= HVAC_SIGN_MIN_KW, all modelled mixed-valve zones reporting). None without a meter."""
    w = loaded.weather
    if "hvac_power" not in w or not w["hvac_power"].notna().any():
        return None
    zones = [z for z, p in parts.items() if p["kind"] == "mixed"]
    if not zones:
        return None
    heat = np.zeros(len(w))
    have = np.ones(len(w), dtype=bool)
    for z in zones:
        u = loaded.zones[z]["u"].to_numpy(float)
        have &= np.isfinite(u)
        heat += np.nan_to_num(rc.hvac_heat(parts[z]["structure"], "mixed", parts[z]["params"], u, w["Trm"].to_numpy(float)))
    meter = w["hvac_power"].to_numpy(float)
    ok = rows & have & np.isfinite(meter) & (np.abs(meter) >= HVAC_SIGN_MIN_KW) & (np.abs(heat) > 1e-4) \
        & np.isfinite(w["Trm"].to_numpy(float))
    if not ok.any():
        return None
    agree = np.sign(heat[ok]) == np.sign(meter[ok])
    heating = meter[ok] > 0
    return {"agreement": float(agree.mean()), "steps": float(ok.sum()),
            "agreement_heating": float(agree[heating].mean()) if heating.any() else float("nan"),
            "agreement_cooling": float(agree[~heating].mean()) if (~heating).any() else float("nan")}


def pooled(scores: dict[str, dict[str, Any]], models: list[str], prefix: str) -> dict[str, float]:
    """Mean over zones of each model's MAE and RMSE per horizon (zones weighted equally), and runs."""
    out: dict[str, float] = {}
    for hname in rc.HORIZONS:
        for m in models:
            for k in ("mae", "rmse"):
                vals = [s[hname][m][k] for s in scores.values() if m in s[hname] and k in s[hname][m]]
                if vals:
                    out[f"{prefix}_{m}_{k}_{hname}"] = float(np.mean(vals))
        out[f"{prefix}_runs_{hname}"] = float(sum(s[hname]["runs"] for s in scores.values()))
    return out


def activate(conn, model_id: str) -> dict[str, Any]:
    """Activates a thermal model (one ACTIVE model per module and building: model_one_active_idx).
    Control models are not activated: each is tied to the thermal model it was fitted against
    (`thermal_model_id`), and how scenarios pick one is decided with the scenario engine (milestone 3).
    Activating one would also demote the frozen thermal model."""
    row = registry.get(conn, SERVICE, model_id)
    kind = (row["metrics"] or {}).get("kind")
    if kind == "control":
        raise ApiError("CONFLICT", f"Model {model_id} is a control model; control models are not activated "
                                   f"(each belongs to thermal model {row['metrics'].get('thermal_model_id')})")
    if kind != KIND:
        raise ApiError("CONFLICT", f"Model {model_id} is not a thermal twin model")
    return registry.activate(conn, SERVICE, model_id)


def model_version() -> str:
    """rc-<UTC second>-<8 hex>. The timestamp keeps versions readable and time-ordered like S1-S3's;
    the random suffix keeps two trainings of one building in the same second from colliding on
    ml.model's UNIQUE (module, name, version)."""
    return f"rc-{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:8]}"


def train(payload: dict[str, Any], job_id: str | None = None, progress: Progress | None = None) -> dict[str, Any]:
    if isinstance(payload, dict) and payload.get("algorithm") == "pi":
        from twin import control_training
        return control_training.train(payload, job_id=job_id, progress=progress)
    s = spec(payload)
    report = progress or (lambda f, m: None)
    started = time.time()
    with db.connect() as conn:
        info = building_info(conn, s["building_id"])
        tr_start, tr_end = window(info.split, "train")
        va_start, va_end = window(info.split, "validation")
        loaded = load(conn, info, tr_start - LOOKBACK, va_end)
    report(0.1, f"loaded {len(loaded.zones)} zones")
    train_rows, val_rows = mask(loaded.grid, tr_start, tr_end), mask(loaded.grid, va_start, va_end)
    parts: dict[str, dict[str, Any]] = {}
    skipped: dict[str, str] = {}
    for i, zone in enumerate(sorted(loaded.zones), 1):
        frame = rc.zone_frame(loaded.weather, loaded.zones[zone])
        kind = info.valve_kind(zone)
        if kind is not None and not frame.loc[train_rows, "u"].notna().any():
            kind = None   # valve point without usable training data: modelled without HVAC input
        try:
            parts[zone] = fit_zone(frame, kind, train_rows, val_rows, s["structures"])
        except ValueError as exc:
            skipped[zone] = str(exc)
        report(0.1 + 0.8 * i / len(loaded.zones), f"zone {zone} fitted")
    if not parts:
        raise ApiError("VALIDATION_FAILED", f"No zone of '{s['building_id']}' could be fitted: {skipped}")
    version = model_version()
    models = [*s["structures"], "selected", *MODELS]
    val_scores = {z: {h: {**p["validation"][h], "selected": p["validation"][h][p["structure"]]} for h in rc.HORIZONS}
                  for z, p in parts.items()}
    metrics: dict[str, Any] = {"kind": KIND, "zones": float(len(parts)), "zones_skipped": float(len(skipped)),
                               "zones_plausible": float(sum(p["plausibility"]["plausible"] for p in parts.values()))}
    metrics.update(pooled(val_scores, models, "val"))
    sign = hvac_sign_agreement(loaded, parts, val_rows)
    if sign:
        metrics.update({f"val_hvac_sign_{k}": v for k, v in sign.items()})
    for z, p in parts.items():
        metrics[f"{z}_structure_{p['structure']}"] = 1.0
        metrics[f"{z}_val_gap_filled_share"] = p["validation"]["gap_filled_share"]
        for h in rc.HORIZONS:
            for m in ("selected", "persistence", "arx", "direct"):
                r = val_scores[z][h][m]
                if "rmse" in r:
                    metrics[f"{z}_val_{m}_rmse_{h}"] = r["rmse"]
                    metrics[f"{z}_val_{m}_mae_{h}"] = r["mae"]
            metrics[f"{z}_val_runs_{h}"] = float(val_scores[z][h]["runs"])
    metrics["train_seconds"] = round(time.time() - started, 1)
    filtered = loaded.filtered.to_dict("records")
    bundle = {"kind": KIND, "version": version, "building_id": s["building_id"], "timezone": info.timezone,
              "split": info.split, "spec": s, "zones": parts, "skipped": skipped, "filtered_rows": filtered,
              "hvac_sign_validation": sign}
    envelope_all = {z: p["envelope"] for z, p in parts.items()}
    val_summary = {"validation": {k: v for k, v in metrics.items() if k.startswith("val_")},
                   "plausibility": {z: p["plausibility"] for z, p in parts.items()},
                   "structures": {z: p["structure"] for z, p in parts.items()}, "skipped": skipped}
    with db.connect() as conn:
        row = registry.save(conn, SERVICE, bundle, building_id=s["building_id"], dataset_id=info.dataset_id,
                            algorithm=s["algorithm"], name=f"{s['building_id']}-twin-rc", version=version,
                            feature_set=FEATURE_SET, metrics=metrics, config={"structures": s["structures"]},
                            split="validation", job_id=job_id)
        conn.execute("""INSERT INTO twin.twin_model (id, building_id, backend, version, validation_metrics, training_envelope)
                        VALUES (%s, %s, 'DATA_DRIVEN', %s, %s, %s)""",
                     (row["model_id"], s["building_id"], version, Jsonb(_jsonable(val_summary)),
                      Jsonb(_jsonable(envelope_all))))
    log.info("twin %s trained for %s: %d zones, %d skipped", version, s["building_id"], len(parts), len(skipped))
    return registry.summary(row)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def evaluate(model_ids: Any, split: Any = "test", progress: Progress | None = None) -> dict[str, Any]:
    name = check_evaluate(model_ids, split)
    report = progress or (lambda f, m: None)
    results = []
    for i, model_id in enumerate(model_ids, 1):
        with db.connect() as conn:
            # lock the row, then read it: two concurrent test evaluations of one model cannot both pass
            # the check (a read before the lock could be stale)
            registry.get(conn, SERVICE, model_id)                      # validates the id, 404 if unknown
            conn.execute("SELECT 1 FROM ml.model WHERE id = %s FOR UPDATE", (model_id,))
            row = registry.get(conn, SERVICE, model_id)
            metrics = row["metrics"] or {}
            if metrics.get("kind") not in (KIND, "control"):
                raise ApiError("VALIDATION_FAILED", f"model {model_id} is not a twin model")
            check_evaluable(row)                                       # before the test-once stamp is touched
            if name == "test" and metrics.get("test_scored_at"):
                raise ApiError("CONFLICT", f"Model {model_id} was already scored on test at {metrics['test_scored_at']}; "
                                           "the test split is scored once per model")
            if name == "test" and metrics.get("protocol") == "m2.2" and row["status"] == "RETIRED":
                raise ApiError("CONFLICT", f"Model {model_id} failed its m2.2 validation confirmation and is not test-scored")
            if metrics.get("kind") == "control":
                from twin import control_training
                out = registry.clean(control_training.evaluate_locked(conn, row, name))
                stamp = {f"{name}_scored_at": datetime.now(timezone.utc).isoformat()}
                conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s", (Jsonb({**out, **stamp}), model_id))
                results.append({"model_id": model_id, "split": name, "metrics": out})
                report(i / len(model_ids), f"evaluated {model_id}")
                continue
            bundle = registry.load(row)
            info = building_info(conn, row["building_id"])
            start, end = window(info.split, name)
            loaded = load(conn, info, start - LOOKBACK, end)
            rows = mask(loaded.grid, start, end)
            scores = {}
            for zone, part in bundle["zones"].items():
                if zone not in loaded.zones:
                    continue
                frame = rc.zone_frame(loaded.weather, loaded.zones[zone])
                s = score_zone(frame, rows, part, [part["structure"], *MODELS])
                scores[zone] = {h: {**s[h], "selected": s[h][part["structure"]]} for h in rc.HORIZONS}
                scores[zone]["gap_filled_share"] = s["gap_filled_share"]
            out = pooled(scores, ["selected", *MODELS], name)
            for z, s in scores.items():
                for h in rc.HORIZONS:
                    for m in ("selected", *MODELS):
                        if "rmse" in s[h][m]:
                            out[f"{z}_{name}_{m}_rmse_{h}"] = s[h][m]["rmse"]
                            out[f"{z}_{name}_{m}_mae_{h}"] = s[h][m]["mae"]
                    out[f"{z}_{name}_runs_{h}"] = float(s[h]["runs"])
                out[f"{z}_{name}_gap_filled_share"] = s["gap_filled_share"]
            sign = hvac_sign_agreement(loaded, bundle["zones"], rows)
            if sign:
                out.update({f"{name}_hvac_sign_{k}": v for k, v in sign.items()})
            out = registry.clean(out)
            stamp = {f"{name}_scored_at": datetime.now(timezone.utc).isoformat()}
            conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s", (Jsonb({**out, **stamp}), model_id))
            conn.execute("""UPDATE twin.twin_model SET validation_metrics = validation_metrics || %s WHERE id = %s""",
                         (Jsonb({name: _jsonable(out)}), model_id))
        results.append({"model_id": model_id, "split": name, "metrics": out})
        report(i / len(model_ids), f"evaluated {model_id}")
    return {"results": results}

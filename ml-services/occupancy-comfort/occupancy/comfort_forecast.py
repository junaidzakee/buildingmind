"""Forecast of zone temperature and humidity, and through comfort.py of PMV (research doc, section 8,
addition of 2026-12-26, which fixes the rules this module follows).

A model predicts the change of temperature, and of relative humidity where it is measured, from the
issue step to the target step; one model per building, horizon and quantity, pooled over the zones.
Input groups are added one at a time:
- HISTORY: temperature and humidity now, over the last hour and day, the same time yesterday,
  outdoor temperature now, calendar of the target time, zone.
- HISTORY_HVAC: + the building's HVAC signals (data.find_signals) now and over the last hour.
- HISTORY_HVAC_OCCUPANCY: + measured occupancy now and over the last hour.
- HISTORY_HVAC_OCCUPANCY_PREDICTED: + S2's own presence forecast for the target step.
TRUE_FUTURE replaces that forecast by what happened. It is an upper bound for the report, never
registered, so it can be neither chosen nor served.

A forecast is not a what-if. The models learn from past operation, in which HVAC reacts to
temperature. They must not be used to say what a setpoint change would do; that is S4's task.

Persistence means "conditions stay the same". The model is served only if its validation PMV error on
occupied steps, averaged over the horizons, is lower than that of persistence.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from bm_common import db, registry, validation
from bm_common.problems import ApiError
from occupancy import HORIZONS, SERVICE, STEP_MIN, algorithms, comfort, features, scoring_guard
from occupancy.data import LOOKBACK, BuildingInfo, Signal, building_info, find_signals, load_holidays, load_zones, window
from occupancy.training import MIN_TRAIN_ROWS, MIN_VALIDATION_ROWS, _quantiles, rows

log = logging.getLogger("bm.occupancy.comfort_forecast")
KIND = "comfort_forecast"
PREDICTED = "HISTORY_HVAC_OCCUPANCY_PREDICTED"
FEATURE_SETS = ("HISTORY", "HISTORY_HVAC", "HISTORY_HVAC_OCCUPANCY", PREDICTED)
TRUE_FUTURE = "HISTORY_HVAC_OCCUPANCY_TRUE_FUTURE"
ALGORITHMS = algorithms.CLASSICAL
BLOCK = pd.Timedelta(days=91)        # predicted occupancy: length of a forward block in the training period
MIN_FIRST_BLOCK = pd.Timedelta(days=28)
HOUR, DAY = 60 // STEP_MIN, features.DAY
QUANTITIES = {"temperature": "zone_air_temperature", "humidity": "indoor_humidity"}


@dataclass
class ForecastRows:
    X: pd.DataFrame       # one row per (zone, issue step with a temperature)
    meta: pd.DataFrame    # zone, issue, target_time
    now: pd.DataFrame     # temperature, humidity, outdoor at the issue step
    target: pd.DataFrame  # the same at the target step (NaN unless measured), and presence
    measured_now: np.ndarray   # temperature, and humidity where the building has it, measured at the issue step


# ---------------------------------------------------------------------------- inputs

def _recent(s: pd.Series, name: str) -> dict[str, pd.Series]:
    return {f"{name}_now": s, f"{name}_mean_1h": s.rolling(HOUR, min_periods=1).mean(), f"{name}_change_1h": s - s.shift(HOUR)}


def _history(s: pd.Series, name: str, k: int) -> dict[str, pd.Series]:
    """Relative to the value now, because the target is a change."""
    out = {f"{name}_now": s, **{f"{name}_lag_{i}": s.shift(i) - s for i in range(1, HOUR + 1)},
           f"{name}_mean_24h": s.rolling(DAY, min_periods=DAY // 4).mean() - s, f"{name}_yesterday": s.shift(DAY) - s}
    if k < DAY:
        out[f"{name}_same_time_yesterday"] = s.shift(DAY - k) - s
        out[f"{name}_change_yesterday"] = s.shift(DAY - k) - s.shift(DAY)
    return out


def _hvac(frame: pd.DataFrame, signals: list[Signal]) -> dict[str, pd.Series]:
    """A plain `valve_position` serves heating and cooling: opening it warms the room in one mode and
    cools it in the other. Where heating and cooling power are known, it is split by the mode of the
    last 24 h (the larger power), so that each part has one meaning."""
    out: dict[str, pd.Series] = {}
    power = {}
    for kind in ("heating_power", "cooling_power"):
        columns = [f"hvac_{s.name}" for s in signals if s.point_type == kind]
        if columns:
            power[kind] = frame[columns].mean(axis=1).rolling(DAY, min_periods=HOUR).mean()
    mode = power["heating_power"] - power["cooling_power"] if len(power) == 2 else None
    for s in signals:
        v = frame[f"hvac_{s.name}"]
        if s.point_type == "valve_position" and mode is not None:
            for name, active in (("heating", mode > 0), ("cooling", mode < 0)):
                out.update(_recent(v.where(active, 0.0).where(v.notna() & mode.notna()), f"hvac_{s.name}_{name}"))
        else:
            out.update(_recent(v, f"hvac_{s.name}"))
        if s.point_type == "zone_setpoint":
            out[f"hvac_{s.name}_gap"] = v - frame["zone_air_temperature"]
    return out


def build(frames: dict[str, pd.DataFrame], zones: list[str], h: int, feature_set: str, timezone: str, has_humidity: bool,
          signals: list[Signal], season: bool, has_count: bool, presence_forecast: pd.Series | None = None) -> ForecastRows:
    """presence_forecast: presence probability at the target step, indexed by (zone, issue)."""
    k = h // STEP_MIN
    parts, metas, nows, targets, measured = [], [], [], [], []
    for zone, f in frames.items():
        nan = pd.Series(np.nan, index=f.index)
        ta, rh, out = (f.get(c, nan) for c in ("zone_air_temperature", "indoor_humidity", "outdoor_temperature"))
        presence, presence_measured = features.occupied(f)
        cols = _history(ta, "temperature", k)
        if has_humidity:
            cols.update(_history(rh, "humidity", k))
        cols["outdoor_now"], cols["outdoor_gap"] = out, out - ta
        if feature_set != "HISTORY":
            cols.update(_hvac(f, signals))
        if feature_set not in ("HISTORY", "HISTORY_HVAC"):
            cols["presence_now"], cols["presence_mean_1h"] = presence, presence.rolling(HOUR, min_periods=1).mean()
            if has_count:
                count = f.get("occupancy_count", nan)
                cols["count_now"], cols["count_mean_1h"] = count, count.rolling(HOUR, min_periods=1).mean()
        if feature_set == PREDICTED:
            cols["presence_forecast"] = (nan if presence_forecast is None or zone not in presence_forecast.index.get_level_values(0)
                                         else presence_forecast.loc[zone].reindex(f.index))
        if feature_set == TRUE_FUTURE:
            cols["presence_future"] = presence.shift(-k)
            if has_count:
                cols["count_future"] = f.get("occupancy_count", nan).shift(-k)
        X = pd.DataFrame(cols, index=f.index)
        target_index = f.index + pd.Timedelta(minutes=h)
        X = X.join(features._calendar(target_index, timezone).set_axis(f.index))
        if season:
            X = X.join(features._holidays_and_season(target_index, timezone, {"season": True}, set()).set_axis(f.index))
        for z in zones:
            X[f"zone_{z}"] = float(z == zone)
        ok_ta = f.get("zone_air_temperature_measured", ta.notna())
        ok_rh = f.get("indoor_humidity_measured", rh.notna())
        keep = ta.notna().to_numpy()   # a temperature at the issue step is required
        parts.append(X[keep])
        metas.append(pd.DataFrame({"zone": zone, "issue": f.index[keep], "target_time": target_index[keep]}))
        nows.append(pd.DataFrame({"temperature": ta, "humidity": rh, "outdoor": out})[keep])
        targets.append(pd.DataFrame({
            "temperature": ta.where(ok_ta).shift(-k), "humidity": rh.where(ok_rh).shift(-k), "outdoor": out.shift(-k),
            "presence": presence.where(presence_measured).shift(-k)})[keep])
        measured.append((ok_ta & (ok_rh if has_humidity else True))[keep])
    X = pd.concat(parts, ignore_index=True)
    return ForecastRows(X.reindex(columns=sorted(X.columns)), pd.concat(metas, ignore_index=True),
                        pd.concat(nows, ignore_index=True), pd.concat(targets, ignore_index=True),
                        np.concatenate(measured).astype(bool))


def input_name(column: str) -> str:
    """The input a column of build belongs to, for messages about missing values."""
    base = column
    for end in ("_now", "_mean_1h", "_change_1h", "_gap", "_heating", "_cooling"):
        base = base.removesuffix(end)
    if column.startswith("hvac_"):
        return base.removeprefix("hvac_")
    return next((full for start, full in (("temperature_", "zone_air_temperature"), ("humidity_", "indoor_humidity"),
                                          ("outdoor_", "outdoor_temperature"), ("presence", "occupancy"), ("count", "occupancy_count"))
                 if column.startswith(start)), column)


def for_model(bundle: dict[str, Any], frames: dict[str, pd.DataFrame], h: int,
              presence_forecast: pd.Series | None = None) -> ForecastRows:
    return build(frames, bundle["zones"], h, bundle["feature_set"], bundle["timezone"], bundle["has_humidity"],
                 bundle["signals"], bundle["season"], bundle["has_count"], presence_forecast)


def forward_cuts(info: BuildingInfo) -> list[pd.Timestamp] | None:
    """Block boundaries in the training period for predicted occupancy, ending where it ends. None when
    there is too little data before the first prediction."""
    start, end = window(info.split, "train")
    block = min(BLOCK, (end - start) / 4)
    if block < MIN_FIRST_BLOCK:
        return None
    n = int((end - start) / block)
    return [start + block * i for i in range(1, n) if end - (start + block * i) >= block / 2] + [end]


def forward_presence(frames: dict[str, pd.DataFrame], info: BuildingInfo, holidays: set, occupancy_spec: dict[str, Any],
                     inputs: dict[str, Any], cuts: list[pd.Timestamp], end: pd.Timestamp, h: int) -> pd.Series:
    """Presence probability at the target step, indexed by (zone, issue), for issue steps from cuts[0] to
    end. Block i, [cuts[i], cuts[i + 1]), is predicted by a model fitted on rows whose target lies before
    cuts[i]. So no prediction comes from a model that saw the row, or anything after its issue time."""
    start = window(info.split, "train")[0]
    fs = features.build(frames, info.zones, h, occupancy_spec["feature_set"], info.timezone, info.has_count,
                        inputs["sensors"], inputs, holidays)
    y, out = fs.presence.to_numpy(), []
    issue = fs.meta["issue"]
    for a, b in zip(cuts, [*cuts[1:], end]):
        fit = rows(fs, start, a) & ~np.isnan(y)
        block = ((issue >= a) & (issue < b)).to_numpy()
        model, _ = algorithms.fit_presence(occupancy_spec["algorithm"], fs.X[fit], y[fit], issue[fit].reset_index(drop=True),
                                           h, occupancy_spec["hyper"])
        out.append(pd.Series(algorithms.presence_prob(model, fs.X[block]),
                             index=pd.MultiIndex.from_frame(fs.meta.loc[block, ["zone", "issue"]])))
    return pd.concat(out)


# ---------------------------------------------------------------------------- PMV and scores

def pmv_of(temperature, humidity, outdoor) -> np.ndarray:
    """PMV through comfort.py with the service's defaults. NaN humidity or outdoor temperature gets its default."""
    def value(v):
        return None if np.isnan(v) else float(v)
    items = [{"ref": "", "air_temperature_degc": float(t), "relative_humidity_pct": value(r), "outdoor_temperature_degc": value(o)}
             for t, r, o in zip(temperature, humidity, outdoor)]
    return comfort.pmv_ppd(comfort.fill_defaults(items), "ISO7730_PMV")[0] if items else np.empty(0)


def scorable(fr: ForecastRows, has_humidity: bool) -> np.ndarray:
    """Rows measured at the issue and at the target step, with an outdoor temperature at both."""
    t = fr.target
    return (fr.measured_now & t["temperature"].notna() & t["outdoor"].notna() & fr.now["outdoor"].notna()
            & (t["humidity"].notna() if has_humidity else True)).to_numpy()


def predict(part: dict[str, Any], fr: ForecastRows, mask: np.ndarray) -> pd.DataFrame:
    """Forecast temperature and humidity; persistence when part is empty. Humidity is NaN where it is not forecast."""
    now = fr.now[mask]
    out = pd.DataFrame({"temperature": now["temperature"], "humidity": now["humidity"]})
    if part:
        X = fr.X[mask].reindex(columns=part["columns"])
        for q in QUANTITIES:
            if part.get(q) is not None:
                out[q] = now[q] + part[q].predict(X)
        out["humidity"] = out["humidity"].clip(0, 100)
    return out


def errors(forecast: pd.DataFrame, fr: ForecastRows, mask: np.ndarray) -> pd.DataFrame:
    """Row by row: absolute errors of PMV, temperature and humidity, and whether |PMV| > 0.5 was right.
    The forecast PMV uses the outdoor temperature at the issue time, the measured PMV that of the target."""
    t = fr.target[mask]
    p = pmv_of(forecast["temperature"], forecast["humidity"], fr.now["outdoor"][mask])
    y = pmv_of(t["temperature"], t["humidity"], t["outdoor"])
    return pd.DataFrame({"pmv": np.abs(p - y), "temperature": (forecast["temperature"] - t["temperature"]).abs().to_numpy(),
                         "humidity": (forecast["humidity"] - t["humidity"]).abs().to_numpy(),
                         "limit_right": ((np.abs(p) > comfort.PMV_LIMIT) == (np.abs(y) > comfort.PMV_LIMIT)).astype(float)},
                        index=pd.DatetimeIndex(fr.meta["issue"][mask]))


def scores(part: dict[str, Any], fr: ForecastRows, mask: np.ndarray, prefix: str) -> tuple[dict[str, float], dict[str, pd.DataFrame]]:
    """Metrics of the model and of persistence on the same rows (occupied steps of the mask)."""
    occupied = mask & (fr.target["presence"] == 1).to_numpy()
    e = {"model": errors(predict(part, fr, occupied), fr, occupied), "persistence": errors(predict({}, fr, occupied), fr, occupied)}
    out: dict[str, float] = {f"{prefix}_n": float(occupied.sum())}
    for who, d in e.items():
        out.update({f"{prefix}_{who}_{name}": float(d[c].mean()) for name, c in
                    (("pmv_mae", "pmv"), ("temperature_mae", "temperature"), ("humidity_mae", "humidity"), ("limit_accuracy", "limit_right"))})
        everything = predict(part if who == "model" else {}, fr, mask)
        out[f"{prefix}_{who}_temperature_mae_all"] = float((everything["temperature"] - fr.target["temperature"][mask]).abs().mean())
    return out, e


# ---------------------------------------------------------------------------- training

def spec(payload: dict[str, Any], allow_upper_bound: bool = False) -> dict[str, Any]:
    errors_: validation.Errors = []
    config = dict(payload.get("config") or {})
    building_id, algorithm = payload.get("building_id"), payload.get("algorithm")
    if not isinstance(building_id, str) or not building_id:
        errors_.append({"field": "building_id", "message": "required string"})
    if algorithm not in ALGORITHMS:
        errors_.append({"field": "algorithm", "message": f"one of {list(ALGORITHMS)}"})
    feature_set, allowed = config.pop("feature_set", "HISTORY"), (*FEATURE_SETS, *((TRUE_FUTURE,) if allow_upper_bound else ()))
    if feature_set not in allowed:
        errors_.append({"field": "config.feature_set", "message": f"one of {list(allowed)}"})
    horizons = validation.int_list(config.pop("horizons", list(HORIZONS)), "config.horizons", HORIZONS, errors_)
    source = config.pop("occupancy_model_id", None)
    if (feature_set == PREDICTED) != (source is not None):
        errors_.append({"field": "config.occupancy_model_id", "message": f"required for {PREDICTED}, and only for it"})
    errors_ += [{"field": f"config.{k}", "message": "unknown"} for k in config]
    validation.raise_if(errors_, "Invalid comfort-forecast training request")
    return {"building_id": building_id, "algorithm": algorithm, "feature_set": feature_set, "horizons": horizons,
            "occupancy_model_id": source}


@dataclass
class Loaded:
    """Training and validation data of a building, read once for several models."""
    info: BuildingInfo
    frames: dict[str, pd.DataFrame]
    holidays: set
    signals: list[Signal]
    has_humidity: bool
    season: bool

    def shape(self, feature_set: str) -> dict[str, Any]:
        return {"zones": self.info.zones, "timezone": self.info.timezone, "has_humidity": self.has_humidity, "season": self.season,
                "signals": self.signals, "has_count": self.info.has_count, "feature_set": feature_set}


def load(building_id: str, until: str = "validation") -> Loaded:
    """Reads to the end of the validation period, never the test period, unless `until` says "test" (only the
    one confirmation run of the energy study does). Signals, humidity and season come from training alone."""
    with db.connect() as conn:
        info = building_info(conn, building_id)
        start, train_end = window(info.split, "train")
        signals = find_signals(conn, building_id, info.zones)
        frames = load_zones(conn, building_id, info.zones, start - LOOKBACK, window(info.split, until)[1], signals)
        holidays = load_holidays(conn, info.timezone)
    training = [f[(f.index >= start) & (f.index < train_end)] for f in frames.values()]
    if not any(f.get("zone_air_temperature", pd.Series(dtype=float)).notna().any() for f in training):
        raise ApiError("CAPABILITY_MISSING", f"Building '{building_id}' has no zone temperature in the training period",
                       missing=["zone_air_temperature"])
    signals = [s for s in signals if any(f[f"hvac_{s.name}"].notna().any() for f in training)]
    humidity = any("indoor_humidity" in f and f["indoor_humidity"].notna().any() for f in training)
    return Loaded(info, frames, holidays, signals, humidity, train_end - start >= pd.Timedelta(days=365))


def occupancy_inputs(conn, model_id: str, building_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The specification and the input choices of a registered occupancy model, to repeat it forward in time."""
    row = registry.get(conn, SERVICE, model_id)
    if (row["metrics"] or {}).get("kind") != "occupancy" or row["building_id"] != building_id:
        raise ApiError("VALIDATION_FAILED", f"model {model_id} is not an occupancy model of building '{building_id}'")
    bundle = registry.load(row)
    return bundle["spec"], {**(bundle.get("inputs") or {}), "sensors": bundle["sensors"]}


def fit(data: Loaded, algorithm: str, fr: ForecastRows, mask: np.ndarray, h: int, seed: int = 42) -> dict[str, Any]:
    """Models of the change, fitted on the masked rows (measured at both ends)."""
    issue = fr.meta["issue"][mask].reset_index(drop=True)
    part: dict[str, Any] = {"columns": list(fr.X.columns), "humidity": None}
    for q in ("temperature", "humidity") if data.has_humidity else ("temperature",):
        change = (fr.target[q] - fr.now[q])[mask].to_numpy()
        part[q] = algorithms.fit_change(algorithm, fr.X[mask], change, issue, h, seed)
    return part


def fit_and_score(data: Loaded, s: dict[str, Any], occupancy: tuple[dict, dict] | None = None,
                  forward: dict[int, pd.Series] | None = None) -> tuple[dict[int, dict], dict[str, Any], dict[int, dict[str, pd.DataFrame]]]:
    """Fits every horizon on the training period and scores it on validation. `forward` caches the
    presence forecasts by horizon, so that several models of one run share them."""
    tr, va = window(data.info.split, "train"), window(data.info.split, "validation")
    forward = {} if forward is None else forward
    models, metrics, by_row = {}, {}, {}
    if s["feature_set"] == PREDICTED:
        cuts = forward_cuts(data.info)
        if cuts is None:
            raise ApiError("CAPABILITY_MISSING", "the training period is too short for occupancy forecasts made forward in "
                           f"time ({MIN_FIRST_BLOCK.days} days of data are needed before the first one)", missing=["occupancy_forecast"])
    for h in s["horizons"]:
        if s["feature_set"] == PREDICTED and h not in forward:
            forward[h] = forward_presence(data.frames, data.info, data.holidays, *occupancy, cuts, va[1], h)
        fr = for_model(data.shape(s["feature_set"]), data.frames, h, forward.get(h))
        ok = scorable(fr, data.has_humidity)
        fit_rows, score_rows = rows(fr, *tr) & ok, rows(fr, *va) & ok
        occupied = score_rows & (fr.target["presence"] == 1).to_numpy()
        if fit_rows.sum() < MIN_TRAIN_ROWS or occupied.sum() < MIN_VALIDATION_ROWS:
            raise ApiError("VALIDATION_FAILED", f"too little measured temperature for horizon {h} min: {fit_rows.sum()} "
                                                f"training rows, {occupied.sum()} occupied validation rows")
        part = fit(data, s["algorithm"], fr, fit_rows, h)
        out, by_row[h] = scores(part, fr, score_rows, f"val_h{h}")
        metrics.update(out)
        metrics[f"train_h{h}_rows"] = int(fit_rows.sum())
        part["errors"] = {}
        for method, use in (("MODEL", part), ("PERSISTENCE", {})):   # error range: all validation rows
            diff = fr.target[score_rows] - predict(use, fr, score_rows)
            part["errors"][method] = {q: _quantiles(diff[q].to_numpy()) for q in QUANTITIES if q == "temperature" or data.has_humidity}
        models[h] = part
    for who in ("model", "persistence"):
        metrics[f"val_{who}_mean_pmv_mae"] = float(np.mean([metrics[f"val_h{h}_{who}_pmv_mae"] for h in s["horizons"]]))
        metrics[f"val_{who}_mean_temperature_mae"] = float(np.mean([metrics[f"val_h{h}_{who}_temperature_mae"] for h in s["horizons"]]))
    return models, metrics, by_row


def train(payload: dict[str, Any], data: Loaded | None = None, forward: dict[int, pd.Series] | None = None) -> dict[str, Any]:
    """Trains, scores on validation and registers a READY model."""
    s = spec(payload)
    started = time.time()
    data = data or load(s["building_id"])
    occupancy = None
    if s["occupancy_model_id"]:
        with db.connect() as conn:
            occupancy = occupancy_inputs(conn, s["occupancy_model_id"], s["building_id"])
    models, metrics, _ = fit_and_score(data, s, occupancy, forward)
    served = "MODEL" if metrics["val_model_mean_pmv_mae"] < metrics["val_persistence_mean_pmv_mae"] else "PERSISTENCE"
    metrics |= {"kind": KIND, "served": served, "has_humidity": data.has_humidity, "zones": len(data.info.zones),
                "signals": [x.name for x in data.signals] if s["feature_set"] != "HISTORY" else [],
                "train_seconds": round(time.time() - started, 1)}
    bundle = {**data.shape(s["feature_set"]), "spec": s, "models": models, "served": served}
    version = f"{s['algorithm']}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:8]}"
    with db.connect() as conn:
        row = registry.save(conn, SERVICE, bundle, building_id=s["building_id"], dataset_id=data.info.dataset_id,
                            algorithm=s["algorithm"], name=f"{s['building_id']}-comfort-forecast-{s['feature_set'].lower()}",
                            version=version, feature_set=s["feature_set"], metrics=metrics,
                            config={k: v for k, v in s.items() if k != "building_id"}, split="validation", job_id=None)
    return registry.summary(row)


def evaluate(model_id: str, split: str = scoring_guard.DEFAULT_SPLIT) -> dict[str, Any]:
    """Scores a registered model on a split; on test once (scoring_guard)."""
    with db.connect() as conn:
        scoring_guard.check(conn, [model_id], split)
        row = registry.get(conn, SERVICE, model_id)
        if (row["metrics"] or {}).get("kind") != KIND:
            raise ApiError("VALIDATION_FAILED", f"model {model_id} is not a comfort-forecast model")
        bundle = registry.load(row)
        if bundle["feature_set"] == PREDICTED:
            raise ApiError("VALIDATION_FAILED", f"scoring a {PREDICTED} model outside its training is not built")
        info = building_info(conn, row["building_id"])
        start, end = window(info.split, split)
        frames = load_zones(conn, row["building_id"], bundle["zones"], start - LOOKBACK, end, bundle["signals"])
    out: dict[str, Any] = {}
    for h, part in bundle["models"].items():
        fr = for_model(bundle, frames, h)
        out |= scores(part, fr, rows(fr, start, end) & scorable(fr, bundle["has_humidity"]), f"{split}_h{h}")[0]
    out = registry.clean(out)
    with db.connect() as conn:
        scoring_guard.store(conn, model_id, split, out)
    return out

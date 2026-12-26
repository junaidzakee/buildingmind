"""Control strategies of the simulated energy study (research doc, section 8, design of Phase 4), driven by
measured occupancy and weather. Research code: nothing here controls a building or is used by an endpoint.

A Scene is one zone over one uninterrupted stretch of time: what happens there whatever the control does,
plus what a controller may know. Every strategy gets the same scenes. Decision k is made when step k
starts, so it may use the step labelled k - 1 and forecasts issued on it, and nothing later. Only the
strategies named PERFECT read the future (Scene.present from k on).

The test period is not loaded, unless load() is told to for the one confirmation run (final_run.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pandas as pd
from numba import njit

from bm_common import db
from occupancy import STEP_MIN, comfort, comfort_range, constraints, features
from occupancy import comfort_forecast as cf
from occupancy import room_model as rm
from occupancy.data import window

ROBOD, SOLACE = "b-robod", "b-solace"
OCCUPANCY_MODELS = {ROBOD: "050545f5-e809-4131-84c7-71967d8de879", SOLACE: "701dc31e-2373-47f9-b3af-dc88391c833b"}   # READY; their configuration is refitted
HORIZONS = (15, 30, 60)
LEADS, THRESHOLDS, MARGINS = (15, 30, 60), (0.3, 0.5, 0.7), (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
LEAD, THRESHOLD, MARGIN = 30, constraints.LIKELY, 0.5
MIN_STEPS = 2                 # a state lasts at least 30 minutes
HOLD_STEPS = 4
RULE_COUNT = 5
SOLACE_PEOPLE = {"z-solace-living": 2.0, "z-solace-office": 1.0}   # assumed; presence only is measured
SOLACE_LIGHTS, SOLACE_EQUIPMENT = 9.0, 1.6                         # W/m2
WARM_UP_DAYS = 5              # ROBOD: copies of the first day. SolAce: the 14 days before
SOLACE_WARM_UP = pd.Timedelta(days=14)
CASES = {"main": {ROBOD: {"v": 0.2}, SOLACE: {}}, "warmer": {ROBOD: {"v": 0.1}, SOLACE: {"clo": 0.7}},
         "cooler": {ROBOD: {"v": 0.3}, SOLACE: {"met": 1.1}}}
GRID = np.arange(5.0, 45.01, 0.25)   # degC, for the PMV table


class Strategy(NamedTuple):
    name: str
    lead: int = LEAD
    threshold: float = THRESHOLD


# Exploratory additions of Phase 5 (research doc, section 13): not part of the planned study.
TRAINED = ("TIMETABLE_7_22", "TIMETABLE_TRAINED", "TIMETABLE_TYPICAL")
EARLY_START = 30              # minutes before the first occupied step seen in training
TYPICAL = (0.05, 0.95)        # of the occupied weekday steps
SETBACK_BAND = (16.0, 30.0)   # the planned setback, constraints.py's band for an empty zone
PLAIN = ("ALWAYS_ON", "TIMETABLE", "RULE_5", "CURRENT", "CURRENT_HOLD")
FORECASTING = ("PERSISTENCE_FORECAST", "S2_ARRIVALS", "S2_FULL", "PERFECT_ARRIVALS", "PERFECT_FULL")


def strategies(building_id: str) -> list[Strategy]:
    """The planned strategies at the main lead and threshold. SolAce has no counts, so no RULE_5."""
    return [Strategy(n) for n in (*PLAIN, *FORECASTING) if n != "RULE_5" or building_id == ROBOD]


@dataclass
class Scene:
    building_id: str
    zone: str
    room: rm.Room
    index: pd.DatetimeIndex    # UTC start of each step; warm-up copies repeat
    local: pd.DatetimeIndex
    scored: np.ndarray
    present: np.ndarray        # bool
    people: np.ndarray
    count: np.ndarray          # NaN where only presence is known
    drivers: rm.Drivers
    limits: tuple[float, float]
    moisture: np.ndarray       # kg/kg
    forecast: dict[int, np.ndarray]   # horizon -> probability known when step k starts, for step k - 1 + horizon
    ranges: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)   # allowed(), kept per comfort case
    hours: dict[str, tuple[int, int]] = field(default_factory=dict)   # timetables learned in training, minutes of the local day

    @property
    def days(self) -> np.ndarray:
        return np.asarray(self.local.strftime("%Y-%m-%d"))


# ---------------------------------------------------------------------------- moisture

def saturation(t) -> np.ndarray:
    return 610.94 * np.exp(17.625 * np.asarray(t, dtype=float) / (np.asarray(t, dtype=float) + 243.04))   # Pa, Magnus


def moisture_content(t, rh) -> np.ndarray:
    p = np.asarray(rh, dtype=float) / 100 * saturation(t)
    return 0.622 * p / (101325 - p)


def relative_humidity(t, w) -> np.ndarray:
    p = 101325 * np.asarray(w) / (0.622 + np.asarray(w))
    return np.clip(100 * p / saturation(t), 0, 100)


# ---------------------------------------------------------------------------- data

def _signal(conn, building_id: str, point_type: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """One column per zone ('' for the building); means per step."""
    rows = conn.execute("""SELECT coalesce(p.zone_id, '') AS zone, o.ts, avg(o.value) AS value FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                            WHERE p.building_id = %s AND p.point_type = %s AND o.quality < 3 AND o.ts >= %s AND o.ts < %s GROUP BY 1, 2""",
                        (building_id, point_type, index[0].to_pydatetime(), (index[-1] + pd.Timedelta(minutes=STEP_MIN)).to_pydatetime())).fetchall()
    d = pd.DataFrame(rows, columns=["zone", "ts", "value"])
    d["ts"], d["value"] = pd.to_datetime(d["ts"], utc=True), d["value"].astype(float)
    return d.pivot(index="ts", columns="zone", values="value").reindex(index)


def forecasts(data: cf.Loaded, until: str = "validation") -> dict[int, pd.Series]:
    """Out-of-sample presence forecasts with the READY model's configuration, indexed by (zone, issue). Steps
    after the training period are always predicted by models fitted on training data only."""
    building = data.info.building_id
    with db.connect() as conn:
        spec, inputs = cf.occupancy_inputs(conn, OCCUPANCY_MODELS[building], building)
    train, end = window(data.info.split, "train"), window(data.info.split, until)[1]
    cuts = cf.forward_cuts(data.info) or [train[1]]
    return {h: cf.forward_presence(data.frames, data.info, data.holidays, spec, inputs, cuts, end, h) for h in HORIZONS}


@dataclass
class Building:
    """Everything read once: a frame of drivers per zone over training and validation."""
    data: cf.Loaded
    zones: dict[str, pd.DataFrame]
    room: rm.Room
    limits: dict[str, tuple[float, float]]
    forecast: dict[int, pd.Series]
    hours: dict[str, dict[str, tuple[int, int]]] = field(default_factory=dict)


def trained_hours(z: pd.DataFrame, timezone: str, train_end: pd.Timestamp) -> dict[str, tuple[int, int]]:
    """Working hours of one zone from its measured training weekdays only: from 30 minutes before the first
    (or 5th percentile) to the end of the last (95th) occupied step. Minutes of the local day, never across
    midnight. A zone used around the clock, or never seen in use, gets the whole day: with no pattern to
    trust, a timetable cannot switch off without leaving people uncomfortable."""
    t = z[(z.index < train_end) & z["measured"] & (z["presence"] > 0)]
    local = t.index.tz_convert(timezone)
    local = local[local.day_of_week < 5]
    if not len(local):
        return {name: (0, 1440) for name in TRAINED[1:]}
    minute = np.asarray(local.hour * 60 + local.minute)
    return {name: (max(0, int(np.quantile(minute, a, method="lower")) - EARLY_START), int(np.quantile(minute, b, method="higher")) + STEP_MIN)
            for name, (a, b) in zip(TRAINED[1:], ((0, 1), TYPICAL))}


def load(building_id: str, forecast: dict[int, pd.Series] | None = None, area_m2: float | None = None, until: str = "validation") -> Building:
    data = cf.load(building_id, until)
    start, train_end = window(data.info.split, "train")
    end = window(data.info.split, until)[1]
    index = pd.date_range(start, end, freq=f"{STEP_MIN}min", inclusive="left")
    with db.connect() as conn:
        sun = _signal(conn, building_id, "solar_irradiance", index)[""]
        electric = (1000 * (_signal(conn, building_id, "lighting_power", index) + _signal(conn, building_id, "plug_power", index))
                    if building_id == ROBOD else None)
    if building_id == ROBOD:
        room = rm.ROBOD_ROOM if area_m2 is None else rm.replace(rm.ROBOD_ROOM, area_m2=area_m2)
    else:
        inside = sun[index < train_end]
        room = rm.solace_room(float(inside.mean() * 8.766))
    zones, limits = {}, {}
    for zone in data.info.zones:
        f = data.frames[zone].reindex(index)
        presence, measured = features.occupied(f)
        count = f["occupancy_count"] if building_id == ROBOD else pd.Series(np.nan, index=index)
        z = pd.DataFrame({"presence": presence, "measured": measured, "count": count, "outdoor": f["outdoor_temperature"], "sun": sun,
                          "indoor": f["zone_air_temperature"], "rh": f["indoor_humidity"] if building_id == ROBOD else 50.0})
        here = presence.fillna(0)
        z["people"] = count if building_id == ROBOD else SOLACE_PEOPLE[zone] * here
        z["electric"] = electric[zone] if building_id == ROBOD else room.area_m2 * (SOLACE_EQUIPMENT + SOLACE_LIGHTS * here)
        zones[zone] = z
        t = z[(index < train_end) & z[["presence", "outdoor", "sun", "electric"]].notna().all(axis=1)]
        limits[zone] = rm.size(room, rm.drivers(room, t["outdoor"], t["sun"], t["people"], t["electric"]))
    return Building(data, zones, room, limits, forecasts(data, until) if forecast is None else forecast,
                    {zone: trained_hours(z, data.info.timezone, train_end) for zone, z in zones.items()})


def _usable(z: pd.DataFrame, local: pd.DatetimeIndex, robod: bool) -> pd.Series:
    """Local days that can be scored: every step has its inputs, and occupancy measured all day."""
    ok = z["measured"] & z[["presence", "outdoor", "sun", "electric", "rh"]].notna().all(axis=1)
    g = ok.groupby(np.asarray(local.date))
    return g.all() & (g.size() >= (96 if robod else 92))


def scenes(b: Building, start: pd.Timestamp, end: pd.Timestamp) -> list[Scene]:
    """ROBOD: each stretch of complete days on its own. SolAce: the whole period, unscored where a day is
    not fully measured (gaps are filled only so that the simulation can go on)."""
    info, out = b.data.info, []
    robod = info.building_id == ROBOD
    for zone, full in b.zones.items():
        z = full[(full.index >= (start if robod else max(start - SOLACE_WARM_UP, full.index[0]))) & (full.index < end)]
        local = z.index.tz_convert(info.timezone)
        good = _usable(z, local, robod)
        ok = pd.Series(np.asarray(local.date), index=z.index).map(good).to_numpy(dtype=bool)
        if robod:
            k = np.flatnonzero(ok)
            for part in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1):
                if len(part):
                    out.append(_scene(b, zone, z.iloc[np.r_[np.tile(part[:96], WARM_UP_DAYS), part]],
                                      np.r_[np.zeros(96 * WARM_UP_DAYS, bool), np.ones(len(part), bool)]))
        else:
            z = z.copy()
            z[["outdoor", "sun", "indoor"]] = z[["outdoor", "sun", "indoor"]].interpolate(limit_direction="both")
            out.append(_scene(b, zone, z, ok & (local.normalize() >= start)))   # whole local days only
    return out


def _scene(b: Building, zone: str, z: pd.DataFrame, scored: np.ndarray) -> Scene:
    present = z["presence"].fillna(0).to_numpy() > 0
    issue = z.index - pd.Timedelta(minutes=STEP_MIN)
    known = last(present).astype(float)
    forecast = {}
    for h, s in b.forecast.items():
        p = s.loc[zone].reindex(issue).to_numpy()
        forecast[h] = np.where(np.isnan(p), known, p)      # no forecast: the last completed step
    return Scene(b.data.info.building_id, zone, b.room, z.index, z.index.tz_convert(b.data.info.timezone), scored, present, z["people"].to_numpy(dtype=float),
                 z["count"].to_numpy(dtype=float), rm.drivers(b.room, z["outdoor"], z["sun"], z["people"], z["electric"]), b.limits[zone],
                 moisture_content(z["indoor"], z["rh"]), forecast, hours=b.hours.get(zone, {}))


# ---------------------------------------------------------------------------- comfort

def last(x: np.ndarray) -> np.ndarray:
    """The value of the last completed step when step k starts."""
    return np.r_[x[:1], x[:-1]]


def person(building_id: str, case: str, outdoor: np.ndarray, t: np.ndarray, w: np.ndarray) -> comfort.Inputs:
    c, n = CASES[case][building_id], len(t)
    return comfort.Inputs(t, t, relative_humidity(t, w), np.full(n, c.get("v", comfort.DEFAULTS["air_velocity_mps"])),
                          np.full(n, c.get("met", comfort.DEFAULTS["metabolic_rate_met"])),
                          np.full(n, c["clo"]) if "clo" in c else comfort.clothing_from_outdoor(outdoor), outdoor, [])


def allowed(s: Scene, case: str) -> tuple[np.ndarray, np.ndarray]:
    """Ends of the allowed range for an occupied zone, from what is known when each step starts: S2's
    comfortable temperatures inside S2's band. Humidity belongs to the temperature at each end."""
    if case in s.ranges:
        return s.ranges[case]
    out, w, count = last(s.drivers.outdoor), last(s.moisture), last(s.count)
    ends = []
    for side in (0, 1):
        t = np.full(len(out), 24.0)
        for _ in range(4):
            x = person(s.building_id, case, out, t, w)
            t = comfort_range.comfortable_temperatures(x)[side]
        ends.append(t)
    many = count >= constraints.HIGH_COUNT
    high_band, low_band = constraints.BANDS["OCCUPIED_HIGH"], constraints.BANDS["OCCUPIED_LOW"]
    floor = np.where(many, high_band["t_min_degc"], low_band["t_min_degc"])
    ceiling = np.where(many, high_band["t_max_degc"], low_band["t_max_degc"])
    s.ranges[case] = np.clip(ends[0], floor, ceiling), np.clip(ends[1], floor, ceiling)
    return s.ranges[case]


def pmv_table(s: Scene, case: str) -> np.ndarray:
    """PMV of each scored occupied step on GRID, with S2's own comfort function; NaN elsewhere."""
    table = np.full((len(s.present), len(GRID)), np.nan)
    k = np.flatnonzero(s.scored & s.present)
    if len(k):
        t = np.tile(GRID, len(k))
        x = person(s.building_id, case, np.repeat(s.drivers.outdoor[k], len(GRID)), t, np.repeat(s.moisture[k], len(GRID)))
        table[k] = comfort.pmv_ppd(x, "ISO7730_PMV")[0].reshape(len(k), -1)
    return table


# ---------------------------------------------------------------------------- strategies

def wanted(s: Scene, strategy: Strategy) -> np.ndarray:
    """The state each strategy asks for, step by step, before the common limit on switching."""
    name, lead, threshold = strategy
    known = last(s.present)
    n = len(known)
    if name == "ALWAYS_ON":
        return np.full(n, rm.COMFORT, np.int8)
    if name == "TIMETABLE":
        on = (s.local.hour >= 8) & (s.local.hour < 18) & (s.local.day_of_week < 5)
    elif name in TRAINED:
        start, end = (7 * 60, 22 * 60) if name == "TIMETABLE_7_22" else s.hours[name]
        minute = s.local.hour * 60 + s.local.minute
        on = (minute >= start) & (minute < end) & (s.local.day_of_week < 5)
    elif name == "RULE_5":
        on = last(s.count) >= RULE_COUNT
    elif name == "CURRENT":
        on = known
    elif name == "CURRENT_HOLD":
        on = known.copy()
        for i in range(1, HOLD_STEPS + 1):
            on[i:] |= known[:n - i]
    else:
        ahead = [h for h in HORIZONS if h <= lead]
        if name.startswith("PERFECT"):
            p = {h: s.present[np.minimum(np.arange(n) + h // STEP_MIN - 1, n - 1)].astype(float) for h in ahead}
        elif name == "PERSISTENCE_FORECAST":
            p = {h: known.astype(float) for h in ahead}
        else:
            p = {h: s.forecast[h] for h in ahead}
        expected = np.max([p[h] for h in ahead], axis=0) >= threshold
        if name.endswith("ARRIVALS"):
            on = known | expected
        else:
            leaving = (p[ahead[0]] >= threshold) & (p[ahead[-1]] < threshold)
            return np.where(~expected, rm.SETBACK, np.where(leaving, rm.EASE, rm.COMFORT)).astype(np.int8)
    return np.where(np.asarray(on), rm.COMFORT, rm.SETBACK).astype(np.int8)


@njit(cache=True)
def limit_switching(want: np.ndarray, min_steps: int) -> np.ndarray:
    out, since = want.copy(), min_steps
    for i in range(1, len(want)):
        if want[i] != out[i - 1] and since >= min_steps:
            since = 1
        else:
            out[i] = out[i - 1]
            since += 1
    return out


def decide(s: Scene, strategy: Strategy) -> np.ndarray:
    return limit_switching(wanted(s, strategy), MIN_STEPS)


# ---------------------------------------------------------------------------- one simulated run

METRICS = ("electric_kwh", "heat_kwh", "occupied_h", "warm_h", "cool_h", "warm_operative_h", "cool_operative_h", "person_h", "discomfort_h",
           "changes", "peak_kw")


@njit(cache=True)
def score(trace, state, scored, present, people, table, day, n_days, area):
    """One row of METRICS per day; people is 1 where only presence is known."""
    out = np.zeros((n_days, 11))
    for i in range(len(state)):
        if not scored[i]:
            continue
        r = out[day[i]]
        kw = trace[i, rm.ELECTRIC] * area / 1000
        r[0] += kw / 4
        r[1] += (trace[i, rm.HEAT_IN] + trace[i, rm.COOL_OUT]) * area / 4000
        r[10] = max(r[10], kw)
        if i and state[i] != state[i - 1]:
            r[9] += 1
        if present[i]:
            r[2] += 0.25
            for c in range(2):
                x = min(max((trace[i, c] - 5.0) / 0.25, 0.0), table.shape[1] - 1.001)
                j = int(x)
                pmv = table[i, j] + (x - j) * (table[i, j + 1] - table[i, j])
                r[3 + 2 * c] += 0.25 * (pmv > 0.5)
                r[4 + 2 * c] += 0.25 * (pmv < -0.5)
                if c == 0:
                    r[7] += 0.25 * people[i]
                    r[8] += 0.25 * people[i] * (1 - 0.95 * np.exp(-0.03353 * pmv ** 4 - 0.2179 * pmv ** 2))
    return out


class Prepared:
    """A scene with what one comfort case needs, computed once for all strategies."""

    def __init__(self, s: Scene, case: str):
        self.scene, self.case = s, case
        self.low, self.high = allowed(s, case)
        self.table = pmv_table(s, case)
        self.day, self.dates = pd.factorize(s.days)
        self.people = np.where(np.isnan(s.count), 1.0, s.people)

    def run(self, strategy: Strategy, mass: str, equipment: str, margin: float = MARGIN, limits: tuple[float, float] | None = None,
            setback: tuple[float, float] = SETBACK_BAND) -> pd.DataFrame:
        return self.score(*self.trace(strategy, mass, equipment, margin, limits, setback))

    def trace(self, strategy: Strategy, mass: str, equipment: str, margin: float = MARGIN,
              limits: tuple[float, float] | None = None, setback: tuple[float, float] = SETBACK_BAND) -> tuple[np.ndarray, np.ndarray]:
        s = self.scene
        state = decide(s, strategy)
        p = rm.parameters(s.room, mass, equipment, *(limits or s.limits))
        return rm.run(p, s.drivers, state, self.low, self.high, margin, setback=setback), state

    def score(self, trace: np.ndarray, state: np.ndarray, part: np.ndarray | None = None) -> pd.DataFrame:
        """part: only these steps count, for example the night. Every scored day keeps its row."""
        s = self.scene
        rows = score(trace, state, s.scored if part is None else s.scored & part, s.present, self.people, self.table, self.day, len(self.dates), s.room.area_m2)
        d = pd.DataFrame(rows, columns=list(METRICS), index=pd.Index(self.dates, name="day"))
        return d[np.bincount(self.day, weights=s.scored) > 0]

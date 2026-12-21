"""Historical input builder for scenario replay (milestone 3, stage 2b.3; research doc 13.15).

load_inputs turns a validated ScenarioRequest into the frozen run inputs (control.Runs) of the requested
zones, read causally from the building's history under the split policy of twin.scenario_split:

1. request checks that need no data (scenario_split.read_window);
2. metadata: data.building_info(need_split=False), then one core.dataset_mapping query for every dataset
   of the building's points (the point set data.load reads);
3. split consistency: every contributing dataset has a mapping row, valid = true and a well-formed split,
   and all splits are the same UTC instants; otherwise class C;
4. the split policy (rules M and X, option A); otherwise class B;
5. the only ts.observation query: data.load(conn, info, s - L D, s + H D), nothing at or after s + H D;
6. post-load assertions on the grid (FR6);
7. build_inputs: on copies, one all-NaN row at s + H D (T2 structural target), rc.zone_frame, and
   control.runs(frame, rows, H, 1, kind) per zone; exactly one run at grid index L per zone, otherwise the
   whole request is refused (class D).
Steps 1-4 run before any observation query.

Reuse (D-2b3-5). Runs are built by the frozen rc.zone_frame, rc.segments and control.runs, so they equal
hand-built runs on the same loaded data in every field except seg.Y[:, -1] (the structural NaN). The
frozen requirements therefore apply: a complete 288-step warm-up (measured air temperature with gaps up to
2 h carried, valve, setpoint, running mean), complete inputs and measured air temperature over the
horizon, and a measured start temperature. The 480-step lookback is a read window, not a requirement that
every step hold data. No filling is added beyond the frozen loader's (weather carried at most 1 h).
Research inputs are never added: no meter mode, closure-gate history or meter read (R2, R3).

Outcome boundary (binding on stage 2b.4 and later). seg.Y exists only because the frozen run interface
requires it. Under T2 its final column is a structural NaN, not a measured observation; no new code uses
seg.Y. ScenarioInputs exposes no outcome, target, error metric or KPI. Scenario output is historical
replay, not a forecast; there is no intervention ground truth.

Errors (owner decision D-2b3-7). Classes B and C come from scenario_split. Class D (permitted dates, but
the measured history does not form exactly one run for every requested zone) is 400 VALIDATION_FAILED with
the fixed entry {start: "insufficient measured history at this start"}. No error carries a zone, building,
dataset or point id, a value, a timestamp, a count or a path. A broken invariant raises AssertionError
with fixed text (500 INTERNAL through the service's generic handler). The frozen building_info messages
(unknown building; no zone or outdoor temperature) are passed through unchanged; the dataset-id message
is unreachable because need_split=False.

Determinism (D-2b3-13, option N). build_inputs is a pure function: identical Loaded inputs give
byte-equal output. Across equal database contents this is not guaranteed, because the frozen data.load
has no ORDER BY and averages a group's points in arrival order. order_sensitive_aggregation is a
conservative warning from metadata only: true if some aggregation group the scenario uses has three or
more points (its average could depend on row order); false means only that this threshold is not met, not
that aggregation is proven deterministic. It never says whether loaded values actually differed.

hvac_power is read by the frozen loader and discarded (D-2b3-9): it is not part of the output.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd
from psycopg.rows import tuple_row

from bm_common.problems import ApiError
from twin import control, data, rc
from twin import scenario_split as split
from twin.scenario_request import ScenarioRequest

WARMUP_STEPS = 288                            # rc.WARMUP; re-declared (D-2b3-10), equality tested
KINDS = ("mixed", "heating", "cooling")       # scenario_timeline.SUPPORTED_KINDS
ORDER_SENSITIVE_POINTS = 3                    # a mean over 3+ points may depend on the order of addition
HISTORY_ERROR = ("start", "insufficient measured history at this start")
REPLAY_NOTE = "historical replay, not a forecast; no intervention ground truth"
SPLIT_NOTES = {"train": "in-sample replay (training split)"}


def history_refused() -> ApiError:
    """Class D: permitted dates, but not enough measured history for exactly one run per zone."""
    return ApiError("VALIDATION_FAILED", split.INVALID, [{"field": HISTORY_ERROR[0], "message": HISTORY_ERROR[1]}])


@dataclass(frozen=True, slots=True)
class ZoneInputs:
    """One zone's run inputs: control.Runs with exactly one run of the request's steps, arrays read-only.
    runs.sp is the measured setpoint scenario_actions.zone_timeline needs, aligned by construction."""

    zone_id: str
    kind: str
    runs: control.Runs


@dataclass(frozen=True, slots=True)
class Provenance:
    option: str                            # D4 option
    validation_flag: bool | None           # None: the flag does not exist under option A
    membership_split: str
    read_start: pd.Timestamp               # inclusive
    read_end: pd.Timestamp                 # exclusive; nothing at or after it is read
    lookback_steps: int
    target_row: str                        # "structural_nan" (T2)
    order_sensitive_aggregation: bool      # conservative metadata warning (module docstring)
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ScenarioInputs:
    building_id: str
    start: pd.Timestamp
    steps: int
    zones: Mapping[str, ZoneInputs]        # read-only, sorted by zone id
    provenance: Provenance


def _invariant(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def _zone_kinds(zone_kinds: object) -> dict[str, str]:
    if not isinstance(zone_kinds, Mapping):
        raise TypeError("zone_kinds must be a mapping of zone id to valve kind")
    if not zone_kinds:
        raise ValueError("zone_kinds must name at least one zone")
    out: dict[str, str] = {}
    for zone, kind in zone_kinds.items():
        if type(zone) is not str or not zone:
            raise TypeError("zone ids must be non-empty str")
        if kind not in KINDS:
            raise ValueError("unsupported valve kind")
        out[zone] = kind
    return dict(sorted(out.items()))


def order_sensitive_aggregation(points: pd.DataFrame, zones: list[str]) -> bool:
    """True if an aggregation group the scenario uses has ORDER_SENSITIVE_POINTS or more points: a
    building-level weather type, or one requested zone's air temperature, setpoint or valves (all valve
    types of a zone are averaged together by data.load). Metadata only; false is not a proof."""
    if not isinstance(points, pd.DataFrame):
        raise TypeError("points must be the building's point metadata")
    building = points[points["zone_id"].isna()]
    counts = [int((building["point_type"] == t).sum()) for t in data.WEATHER_TYPES]
    for zone in zones:
        zp = points[points["zone_id"] == zone]
        counts.append(int((zp["point_type"] == "zone_air_temperature").sum()))
        counts.append(int((zp["point_type"] == "zone_setpoint").sum()))
        counts.append(int(zp["point_type"].isin(data.VALVE_TYPES).sum()))
    return max(counts, default=0) >= ORDER_SENSITIVE_POINTS


def _readonly(a: np.ndarray) -> np.ndarray:
    out = np.array(a, copy=True)
    out.flags.writeable = False
    return out


def _freeze(r: control.Runs) -> control.Runs:
    s = r.seg
    seg = rc.Segments(*(_readonly(x) for x in (s.starts, s.T0, s.Tw, s.uw, s.Trmw, s.To, s.I, s.u, s.Trm, s.Y)))
    return control.Runs(seg, _readonly(r.sp), _readonly(r.spw), _readonly(r.Tr))


def _check_frame(f: pd.DataFrame, grid: pd.DatetimeIndex) -> None:
    _invariant(isinstance(f, pd.DataFrame) and f.index.equals(grid) and str(f.index.tz) == "UTC",
               "loaded frame is not on the read grid")


def padded_grid(grid: pd.DatetimeIndex, rw: split.ReadWindow) -> pd.DatetimeIndex:
    """T2: the read grid [s - L D, s + H D) and one structural row at s + H D, uniform at D."""
    padded = grid.append(pd.DatetimeIndex([rw.target]))
    _invariant(len(padded) == split.LOOKBACK_STEPS + rw.steps + 1 and padded[-1] == rw.target
               and bool((padded[1:] - padded[:-1] == split.STEP).all()), "padded grid is not uniform")
    return padded


def build_inputs(loaded: data.Loaded, request: ScenarioRequest, zone_kinds: Mapping[str, str],
                 membership: split.SplitMembership, points: pd.DataFrame) -> ScenarioInputs:
    """The scenario's run inputs from one Loaded (pure; the Loaded is never modified)."""
    if type(loaded) is not data.Loaded:
        raise TypeError("loaded must be data.Loaded")
    if type(request) is not ScenarioRequest:
        raise TypeError("request must come from scenario_request.parse_request")
    if type(membership) is not split.SplitMembership:
        raise TypeError("membership must come from scenario_split.admit")
    kinds = _zone_kinds(zone_kinds)
    rw = membership.read
    L, H = split.LOOKBACK_STEPS, rw.steps
    _invariant(rw.start == pd.Timestamp(request.start) and H == request.steps,
               "read window does not match the request")
    grid = loaded.grid
    expected = pd.date_range(rw.context_start, rw.read_end, freq=split.STEP, inclusive="left")
    _invariant(isinstance(grid, pd.DatetimeIndex) and str(grid.tz) == "UTC", "loaded grid is not UTC")
    _invariant(grid.is_unique and grid.is_monotonic_increasing, "loaded grid is not strictly increasing")
    _invariant(grid.equals(expected), "loaded grid is not the read window")
    _invariant(len(grid) == L + H and grid[-1] < membership.test_start and grid[-1] < rw.read_end,
               "loaded grid reaches beyond the read window")
    _check_frame(loaded.weather, grid)
    padded = padded_grid(grid, rw)                                 # T2: one structural row, in memory only
    weather = loaded.weather.reindex(padded)                       # a new frame; the Loaded is untouched
    rows = np.zeros(len(padded), dtype=bool)
    rows[L:] = True                                                # [s, s + H D], the structural row included
    zones: dict[str, ZoneInputs] = {}
    for zone, kind in kinds.items():
        if zone not in loaded.zones:
            raise history_refused()
        _check_frame(loaded.zones[zone], grid)
        frame = rc.zone_frame(weather, loaded.zones[zone].reindex(padded))
        r = control.runs(frame, rows, H, 1, kind)
        if len(r) != 1 or int(r.seg.starts[0]) != L:
            raise history_refused()
        _invariant(r.mm is None and r.vc is None and r.mq is None, "research inputs present in the runs")
        _invariant(bool(np.isnan(r.seg.Y[0, -1])), "structural target row is not NaN")
        zones[zone] = ZoneInputs(zone_id=zone, kind=kind, runs=_freeze(r))
    notes = (REPLAY_NOTE, SPLIT_NOTES[membership.split])
    prov = Provenance(option=membership.option, validation_flag=membership.validation_flag,
                      membership_split=membership.split, read_start=rw.context_start, read_end=rw.read_end,
                      lookback_steps=L, target_row=split.TARGET_ROW,
                      order_sensitive_aggregation=order_sensitive_aggregation(points, list(kinds)), notes=notes)
    return ScenarioInputs(building_id=request.building_id, start=rw.start, steps=H,
                          zones=MappingProxyType(zones), provenance=prov)


def contributing_splits(conn, datasets: list[str]) -> split.SplitWindows:
    """The one consistent split of the contributing datasets (one metadata query), or class C."""
    with conn.cursor(row_factory=tuple_row) as cur:
        cur.execute("SELECT dataset_id, valid, mapping -> 'split' FROM core.dataset_mapping "
                    "WHERE dataset_id = ANY(%s) ORDER BY dataset_id", (datasets,))
        rows = cur.fetchall()
    found = [r[0] for r in rows]
    if sorted(found) != sorted(datasets) or len(set(found)) != len(found):
        raise split.config_refused()                               # a missing (or duplicated) mapping row
    if any(r[1] is not True for r in rows):
        raise split.config_refused()                               # D-2b3-12: valid = false is refused
    if any(r[2] is None for r in rows):
        raise split.config_refused()                               # no split key
    return split.consistent_split([r[2] for r in rows])


def load_inputs(conn, request: ScenarioRequest, zone_kinds: Mapping[str, str]) -> ScenarioInputs:
    """The scenario's run inputs from the database (module docstring, steps 1-7)."""
    if type(request) is not ScenarioRequest:
        raise TypeError("request must come from scenario_request.parse_request")
    kinds = _zone_kinds(zone_kinds)
    rw = split.read_window(request.start, request.steps)                       # 1 (no query)
    info = data.building_info(conn, request.building_id, need_split=False)      # 2 (metadata)
    present = set(info.zones())
    if any(zone in present and info.valve_kind(zone) != kind for zone, kind in kinds.items()):
        raise ValueError("a zone's valve kind does not match the building's point metadata")
    datasets = sorted({str(d) for d in info.points["dataset_id"]})
    windows = contributing_splits(conn, datasets)                               # 3 (metadata) -> class C
    membership = split.admit(windows, rw)                                       # 4 (pure) -> class B
    loaded = data.load(conn, info, rw.context_start, rw.read_end)               # 5 the observation query
    return build_inputs(loaded, request, kinds, membership, info.points)        # 6, 7 -> class D

"""M3 stage 2b.3: historical input builder (twin.scenario_inputs) on the synthetic test database.

Synthetic only: the session database of tests/conftest.py (b-twin and its synthetic split) and test-local
copies of b-twin's synthetic series (building b-loc-*, datasets ds-loc-*), created and removed by each test.
The service connects as the least-privilege bm_twin login. No real building data, metadata or model is
used. Expected acceptances were derived by hand from the fixture's coverage and injected faults (research
doc 13.15); these tests check software behaviour only, never model or intervention accuracy.
"""

from __future__ import annotations

import copy
import itertools
import os
import re
import subprocess
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from bm_common import db
from bm_common import problems
from bm_common.problems import ApiError
from tests.conftest import BAD_SP, QUALITY4_T, SPLIT
from twin import control, data, rc
from twin import scenario_actions as sa
from twin import scenario_inputs as si
from twin import scenario_split as ss
from twin.scenario_request import parse_request
from twin.scenario_timeline import Timeline, simulate_timeline

D = pd.Timedelta(minutes=15)
L = ss.LOOKBACK_STEPS
KINDS = {"z-1r": "mixed", "z-2r": "mixed"}
DATES = [{"field": "start", "message": "not permitted by the split policy"}]
CONFIG = [{"field": "building_id", "message": "no consistent train/validation/test split"}]
HISTORY = [{"field": "start", "message": "insufficient measured history at this start"}]
THERMAL_1R = {"a": 0.02, "b": 0.4, "c": 0.15, "d": -0.01, "e": 0.01}        # conftest TRUE_1R
CTRL_PI = {"kp": 0.4, "ki": 0.15, "u0": 0.0}


def _req(start: str, horizon_min: int = 1440, building: str = "b-twin", actions=()):
    return parse_request({"building_id": building, "start": start, "horizon_min": horizon_min,
                          "actions": list(actions)})


class SpyConn:
    """The real bm_twin connection, recording every statement (SQL text and parameters)."""

    def __init__(self, conn):
        self._conn, self.log = conn, []

    def execute(self, sql, params=None, **kw):
        self.log.append((sql, params))
        return self._conn.execute(sql, params, **kw)

    @contextmanager
    def cursor(self, **kw):
        with self._conn.cursor(**kw) as cur:
            spy = self

            class Cur:
                def execute(self, sql, params=None):
                    spy.log.append((sql, params))
                    return cur.execute(sql, params)

                def fetchall(self):
                    return cur.fetchall()
            yield Cur()

    def observation_queries(self):
        return [(q, p) for q, p in self.log if "ts.observation" in q]

    def writes(self):
        return [q for q, _ in self.log if not q.lstrip().upper().startswith("SELECT")]


def _load(request, kinds=KINDS):
    with db.connect() as conn:
        spy = SpyConn(conn)
        try:
            return si.load_inputs(spy, request, kinds), spy
        except Exception as e:                                           # noqa: BLE001 - re-raised with the log
            e.spy = spy
            raise


def _refusal(request, kinds=KINDS):
    with pytest.raises(ApiError) as exc:
        _load(request, kinds)
    return exc.value, exc.value.spy


def _assert_payload(e: ApiError, errors) -> None:
    assert e.code == "VALIDATION_FAILED" and e.status == 400 and e.detail == "Invalid scenario request"
    assert e.errors == errors and e.extra == {}


# ---------------------------------------------------------------- test-local synthetic buildings

@pytest.fixture()
def local(env):
    """A copy of b-twin's synthetic z-1r and building series on [2022-01-25, 2022-02-20) as building
    b-loc-<id>: zone points in dataset ds-loc-<id>-z, weather and meter in ds-loc-<id>-w, both mapped with
    the synthetic SPLIT (valid). Removed afterwards."""
    admin = env
    tag = uuid.uuid4().hex[:8]
    b, z, dz, dw = f"b-loc-{tag}", f"zl-{tag}", f"ds-loc-{tag}-z", f"ds-loc-{tag}-w"
    for d in (dz, dw):
        admin.execute("INSERT INTO core.dataset (id, name, status) VALUES (%s, %s, 'READY')", (d, d))
        admin.execute("INSERT INTO core.dataset_mapping (dataset_id, adapter, mapping, checksum, valid) "
                      "VALUES (%s, 'wide_csv', %s, repeat('0', 64), true)", (d, Jsonb({"split": SPLIT})))
    admin.execute("INSERT INTO core.building (id, name, timezone) VALUES (%s, 'Local', 'UTC')", (b,))
    admin.execute("INSERT INTO core.zone (id, building_id, code) VALUES (%s, %s, %s)", (z, b, z))
    src = admin.execute("SELECT id, zone_id, point_type FROM core.point WHERE building_id = 'b-twin' "
                        "AND (zone_id = 'z-1r' OR zone_id IS NULL) ORDER BY id").fetchall()
    ids = {}
    for pid, zone, ptype in src:
        new = admin.execute("""INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                               VALUES (%s, %s, %s, %s, 'x', 'sensor', %s) RETURNING id""",
                            (b, z if zone else None, dz if zone else dw, ptype, f"src-{pid}")).fetchone()[0]
        ids[pid] = new
        admin.execute("""INSERT INTO ts.observation (point_id, ts, value, quality)
                         SELECT %s, ts, value, quality FROM ts.observation
                          WHERE point_id = %s AND ts >= '2022-01-25' AND ts < '2022-02-20'""", (new, pid))
    points = {ptype: [ids[p] for p, _, t in src if t == ptype] for ptype in {t for _, _, t in src}}
    yield {"building": b, "zone": z, "datasets": (dz, dw), "points": points, "admin": admin}
    admin.execute("DELETE FROM core.building WHERE id = %s", (b,))
    admin.execute("DELETE FROM core.dataset WHERE id = ANY(%s)", ([dz, dw],))


LOCAL_START = "2022-02-10T00:00:00Z"


def _local_req(local, start=LOCAL_START, horizon_min=1440):
    return _req(start, horizon_min, building=local["building"])


def _local_kinds(local):
    return {local["zone"]: "mixed"}


# ---------------------------------------------------------------- the policy matrix on the database

TRAIN_ACCEPT = ["2022-01-03T00:00:00Z", "2022-01-05T23:45:00Z", "2022-01-06T00:00:00Z", "2022-02-28T23:45:00Z",
                "2022-03-01T00:00:00Z"]


@pytest.mark.parametrize("start", TRAIN_ACCEPT)
def test_accepted_cases_build_one_run_per_zone_and_read_only_the_window(env, start):
    out, spy = _load(_req(start))
    rw = ss.read_window(pd.Timestamp(start).to_pydatetime(), 96)
    assert list(out.zones) == ["z-1r", "z-2r"] and out.steps == 96 and out.start == rw.start
    for z in out.zones.values():
        assert len(z.runs) == 1 and int(z.runs.seg.starts[0]) == L and z.runs.seg.To.shape == (1, 96)
    (sql, params), = spy.observation_queries()                    # exactly one observation query
    assert "o.ts >= %s AND o.ts < %s" in sql
    assert pd.Timestamp(params[2]) == rw.context_start and pd.Timestamp(params[3]) == rw.read_end
    assert pd.Timestamp(params[3]) <= pd.Timestamp(SPLIT["test"]["start"])
    assert spy.writes() == []
    p = out.provenance
    assert (p.option, p.validation_flag, p.membership_split, p.target_row) == ("A", None, "train", "structural_nan")
    assert (p.read_start, p.read_end, p.lookback_steps) == (rw.context_start, rw.read_end, 480)
    assert p.order_sensitive_aggregation is False                 # b-twin: groups of at most two points
    assert "historical replay, not a forecast; no intervention ground truth" in p.notes


@pytest.mark.parametrize("start", ["2022-03-01T00:15:00Z", "2022-03-02T00:00:00Z", "2022-03-21T23:45:00Z",
                                   "2022-03-22T00:00:00Z", "2022-03-22T00:15:00Z", "2022-03-23T00:00:00Z",
                                   "2022-04-12T00:00:00Z", "2022-05-01T00:00:00Z", "2021-12-31T00:00:00Z"])
def test_refused_dates_never_reach_an_observation_query(env, start):
    e, spy = _refusal(_req(start))
    _assert_payload(e, DATES)
    assert spy.observation_queries() == []
    assert any("core.dataset_mapping" in q for q, _ in spy.log)     # the metadata was read, nothing else


def test_short_history_inside_a_permitted_window_is_class_d_not_class_b(env):
    """s = 2022-01-01: dates permitted (context may precede the training start), but the running mean at
    the first warm-up step has a single outdoor value (fixture data begins 2021-12-29)."""
    e, spy = _refusal(_req("2022-01-01T00:00:00Z"))
    _assert_payload(e, HISTORY)
    assert len(spy.observation_queries()) == 1


@pytest.mark.parametrize("steps", [1, 4, 96, 192])
def test_horizon_ending_exactly_at_the_training_end(env, steps):
    start = pd.Timestamp(SPLIT["train"]["end"]) - steps * D
    out, spy = _load(_req(start.strftime("%Y-%m-%dT%H:%M:%SZ"), steps * 15))
    assert out.provenance.read_end == pd.Timestamp(SPLIT["train"]["end"])
    e, _ = _refusal(_req((start + D).strftime("%Y-%m-%dT%H:%M:%SZ"), steps * 15))
    _assert_payload(e, DATES)


# ---------------------------------------------------------------- oracle and T2

def _oracle(start: str, zone: str, kind: str, steps: int = 96):
    """Hand-built runs as training builds them: load through the target row s + H D (inside the training
    split here), rows from s, frozen zone_frame and runs."""
    s = pd.Timestamp(start)
    with db.connect() as conn:
        info = data.building_info(conn, "b-twin", need_split=False)
        loaded = data.load(conn, info, s - L * D, s + (steps + 1) * D)
    frame = rc.zone_frame(loaded.weather, loaded.zones[zone])
    return control.runs(frame, np.asarray(loaded.grid >= s), steps, 1, kind)


FIELDS = ("starts", "T0", "Tw", "uw", "Trmw", "To", "I", "u", "Trm")


@pytest.mark.parametrize("start", ["2022-01-06T00:00:00Z", "2022-02-14T06:00:00Z"])
def test_runs_equal_the_frozen_construction_except_the_structural_target(env, start):
    out, _ = _load(_req(start))
    for zone, kind in KINDS.items():
        ref = _oracle(start, zone, kind)
        got = out.zones[zone].runs
        assert len(ref) >= 1 and int(ref.seg.starts[0]) == L
        for f in FIELDS:
            a, b = getattr(got.seg, f), getattr(ref.seg, f)[:1]
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), f
        for f in ("sp", "spw", "Tr"):
            assert getattr(got, f).tobytes() == getattr(ref, f)[:1].tobytes(), f
        assert got.seg.Y[:, :-1].tobytes() == ref.seg.Y[:1, :-1].tobytes()
        assert np.isnan(got.seg.Y[0, -1]) and np.isfinite(ref.seg.Y[0, -1])     # structural vs measured


def test_t2_reads_nothing_at_the_target_row_and_pads_in_memory(local):
    req = _local_req(local)
    before = local["admin"].execute("SELECT count(*) FROM ts.observation o JOIN core.point p ON p.id = o.point_id "
                                    "WHERE p.building_id = %s", (local["building"],)).fetchone()[0]
    out, spy = _load(req, _local_kinds(local))
    target = pd.Timestamp(LOCAL_START) + 96 * D
    (_, params), = spy.observation_queries()
    assert pd.Timestamp(params[3]) == target                       # exclusive upper bound s + H D
    after = local["admin"].execute("SELECT count(*) FROM ts.observation o JOIN core.point p ON p.id = o.point_id "
                                   "WHERE p.building_id = %s", (local["building"],)).fetchone()[0]
    assert before == after and all(q.lstrip().upper().startswith("SELECT") for q, _ in spy.log)
    r = out.zones[local["zone"]].runs
    assert np.isnan(r.seg.Y[:, -1]).all() and np.isfinite(r.seg.Y[:, :-1]).all()
    # sentinels exactly at s + H D, for every point type, never change the output
    local["admin"].execute("UPDATE ts.observation SET value = 33.0 WHERE point_id = ANY(%s) AND ts = %s",
                           ([p for ps in local["points"].values() for p in ps], target.to_pydatetime()))
    again, _ = _load(req, _local_kinds(local))
    _assert_same(out, again)


def _assert_same(a: si.ScenarioInputs, b: si.ScenarioInputs) -> None:
    assert list(a.zones) == list(b.zones) and a.provenance == b.provenance
    for zone in a.zones:
        ra, rb = a.zones[zone].runs, b.zones[zone].runs
        for f in (*FIELDS, "Y"):
            assert getattr(ra.seg, f).tobytes() == getattr(rb.seg, f).tobytes(), f
        for f in ("sp", "spw", "Tr"):
            assert getattr(ra, f).tobytes() == getattr(rb, f).tobytes(), f


def _loaded(start: str = "2022-02-14T06:00:00Z", steps: int = 96):
    rw = ss.read_window(pd.Timestamp(start).to_pydatetime(), steps)
    with db.connect() as conn:
        info = data.building_info(conn, "b-twin", need_split=False)
        loaded = data.load(conn, info, rw.context_start, rw.read_end)
    m = ss.admit(ss.parse_split(SPLIT), rw)
    return loaded, m, info, _req(start, steps * 15)


def test_t2_padding_geometry_and_alignment(env):
    loaded, m, info, req = _loaded()
    out = si.build_inputs(loaded, req, KINDS, m, info.points)
    s = pd.Timestamp("2022-02-14T06:00:00Z")
    k = loaded.grid.get_loc(s)
    assert k == L and len(loaded.grid) == L + 96
    for zone in KINDS:
        r = out.zones[zone].runs
        frame = rc.zone_frame(loaded.weather, loaded.zones[zone])
        assert r.seg.To[0].tobytes() == frame["To"].to_numpy(float)[L:].tobytes()
        assert r.seg.I[0].tobytes() == frame["I"].to_numpy(float)[L:].tobytes()
        assert r.seg.Trm[0].tobytes() == frame["Trm"].to_numpy(float)[L:].tobytes()
        assert r.sp[0].tobytes() == frame["sp"].to_numpy(float)[L:].tobytes()     # FR11: measured setpoint
        assert r.Tr[0].tobytes() == frame["Tff"].to_numpy(float)[L:].tobytes()
        assert r.seg.T0[0] == frame["Tmeas"].to_numpy(float)[L]
        assert r.seg.Y[0, :-1].tobytes() == frame["Tmeas"].to_numpy(float)[L + 1:].tobytes()
        assert np.isnan(r.seg.Y[0, -1])


def test_padded_grid_ends_exactly_at_the_target_row(env):
    loaded, m, _, _ = _loaded()
    padded = si.padded_grid(loaded.grid, m.read)
    assert len(padded) == L + 96 + 1 and padded[-1] == pd.Timestamp("2022-02-14T06:00:00Z") + 96 * D
    assert padded[:-1].equals(loaded.grid) and bool((padded[1:] - padded[:-1] == D).all())
    with pytest.raises(AssertionError):
        si.padded_grid(loaded.grid[:-1], m.read)


def test_build_inputs_never_modifies_the_loaded_data(env):
    loaded, m, info, req = _loaded()
    snapshot = copy.deepcopy(loaded)
    si.build_inputs(loaded, req, KINDS, m, info.points)
    assert loaded.grid.equals(snapshot.grid)
    pd.testing.assert_frame_equal(loaded.weather, snapshot.weather)
    for z in snapshot.zones:
        pd.testing.assert_frame_equal(loaded.zones[z], snapshot.zones[z])


def test_build_inputs_is_deterministic_for_identical_loaded_data(env):
    loaded, m, info, req = _loaded()
    _assert_same(si.build_inputs(loaded, req, KINDS, m, info.points),
                 si.build_inputs(copy.deepcopy(loaded), req, KINDS, m, info.points))


def test_simulation_ignores_the_target_column(env):
    loaded, m, info, req = _loaded()
    r = si.build_inputs(loaded, req, {"z-1r": "mixed"}, m, info.points).zones["z-1r"].runs
    tl = Timeline.constant(1, 96, u_scale=0.5)
    outs = []
    for value in (np.nan, 0.0, 1e6):
        Y = np.array(r.seg.Y, copy=True)
        Y[:, -1] = value
        seg = rc.Segments(r.seg.starts, r.seg.T0, r.seg.Tw, r.seg.uw, r.seg.Trmw, r.seg.To, r.seg.I, r.seg.u,
                          r.seg.Trm, Y)
        res = simulate_timeline("1r1c", THERMAL_1R, "mixed", CTRL_PI, control.Runs(seg, r.sp, r.spw, r.Tr), tl,
                                controller_structure="pi")
        outs.append((res.T.tobytes(), res.u.tobytes()))
    assert outs[0] == outs[1] == outs[2]


# ---------------------------------------------------------------- frame checks (FR6) and type checks

def _shifted(loaded: data.Loaded, how: str) -> data.Loaded:
    g = loaded.grid
    if how == "late":
        g = g + D
    elif how == "naive":
        g = g.tz_localize(None)
    elif how == "zurich":
        g = g.tz_convert("Europe/Zurich")
    elif how == "duplicate":
        g = g[:-1].append(g[-2:-1])
    elif how == "unsorted":
        g = g[::-1]
    elif how == "short":
        g = g[:-1]
    elif how == "long":
        g = g.append(pd.DatetimeIndex([g[-1] + D]))
    w = loaded.weather.copy()
    if how in ("short", "long"):
        w = w.reindex(g)
    else:
        w.index = g
    zones = {}
    for k, f in loaded.zones.items():
        f = f.copy()
        if how in ("short", "long"):
            f = f.reindex(g)
        else:
            f.index = g
        zones[k] = f
    return data.Loaded(g, w, zones, loaded.filtered)


@pytest.mark.parametrize("how", ["late", "naive", "zurich", "duplicate", "unsorted", "short", "long"])
def test_malformed_loaded_frames_are_refused_as_broken_invariants(env, how):
    loaded, m, info, req = _loaded()
    with pytest.raises(AssertionError) as exc:
        si.build_inputs(_shifted(loaded, how), req, KINDS, m, info.points)
    assert not re.search(r"\d{4}-\d{2}|z-1r|z-2r|b-twin", str(exc.value))


def test_frame_off_the_grid_is_refused(env):
    loaded, m, info, req = _loaded()
    bad = data.Loaded(loaded.grid, loaded.weather.iloc[:-1], loaded.zones, loaded.filtered)
    with pytest.raises(AssertionError):
        si.build_inputs(bad, req, KINDS, m, info.points)


def test_request_and_window_must_agree(env):
    loaded, m, info, _ = _loaded()
    with pytest.raises(AssertionError):
        si.build_inputs(loaded, _req("2022-02-14T06:15:00Z"), KINDS, m, info.points)
    with pytest.raises(AssertionError):
        si.build_inputs(loaded, _req("2022-02-14T06:00:00Z", 1425), KINDS, m, info.points)


@pytest.mark.parametrize("kinds, exc", [({}, ValueError), ([("z-1r", "mixed")], TypeError),
                                        ({"z-1r": None}, ValueError), ({"z-1r": "Mixed"}, ValueError),
                                        ({"": "mixed"}, TypeError), ({1: "mixed"}, TypeError)])
def test_zone_kinds_are_checked(env, kinds, exc):
    loaded, m, info, req = _loaded()
    with pytest.raises(exc):
        si.build_inputs(loaded, req, kinds, m, info.points)
    with pytest.raises(exc):
        with db.connect() as conn:
            si.load_inputs(conn, req, kinds)


def test_wrong_valve_kind_for_the_building_is_refused_before_any_observation_query(env):
    with pytest.raises(ValueError) as exc:
        _load(_req("2022-02-14T06:00:00Z"), {"z-1r": "heating"})
    assert exc.value.spy.observation_queries() == []


def test_argument_types(env):
    loaded, m, info, req = _loaded()
    raw = {"building_id": "b-twin", "start": "2022-02-14T06:00:00Z", "horizon_min": 1440, "actions": []}
    with pytest.raises(TypeError):
        si.build_inputs(loaded, raw, KINDS, m, info.points)
    with pytest.raises(TypeError):
        si.build_inputs(copy.copy(vars(loaded)), req, KINDS, m, info.points)
    with pytest.raises(TypeError):
        si.build_inputs(loaded, req, KINDS, (m.split, m.read), info.points)
    with pytest.raises(TypeError):
        si.build_inputs(loaded, req, KINDS, m, info.points.to_dict())
    with pytest.raises(TypeError):
        with db.connect() as conn:
            si.load_inputs(conn, raw, KINDS)
    with pytest.raises(TypeError):
        with db.connect() as conn:
            si.load_inputs(conn, req, KINDS, allow_validation=False)     # option A: no such parameter


def test_unknown_zone_is_class_d(env):
    e, spy = _refusal(_req("2022-02-14T06:00:00Z"), {"z-1r": "mixed", "z-unknown": "mixed"})
    _assert_payload(e, HISTORY)


def test_zone_without_valve_cannot_form_runs(env):
    """z-nov has no valve: the caller cannot name a valve kind for it; with one it is refused."""
    with pytest.raises(ValueError):
        _load(_req("2022-02-14T06:00:00Z"), {"z-nov": "mixed"})


# ---------------------------------------------------------------- outputs

def test_outputs_are_read_only_and_frozen(env):
    out, _ = _load(_req("2022-02-14T06:00:00Z"))
    r = out.zones["z-1r"].runs
    for a in (*(getattr(r.seg, f) for f in (*FIELDS, "Y")), r.sp, r.spw, r.Tr):
        assert not a.flags.writeable
        with pytest.raises(ValueError):
            a[...] = 0
    with pytest.raises(TypeError):
        out.zones["z-9"] = out.zones["z-1r"]
    for obj, field in ((out, "start"), (out.provenance, "option"), (out.zones["z-1r"], "kind")):
        with pytest.raises((AttributeError, TypeError)):
            setattr(obj, field, None)
    assert r.mm is None and r.vc is None and r.mq is None          # no research inputs (R2, R3)


def test_outputs_carry_no_outcome_and_no_hvac_power(env):
    names = set()
    for cls in (si.ScenarioInputs, si.ZoneInputs, si.Provenance):
        names |= {f for f in cls.__dataclass_fields__}
    assert not names & {"outcome", "outcomes", "target", "targets", "kpi", "kpis", "error", "rmse", "hvac_power",
                        "power", "energy", "savings", "Y"}
    out, _ = _load(_req("2022-02-14T06:00:00Z"))
    assert "hvac_power" not in repr(out.provenance)


def test_inputs_module_imports_no_training_registry_or_guard():
    code = ("import sys, twin.scenario_inputs; bad = [m for m in ('twin.training', 'twin.evaluation', "
            "'bm_common.registry', 'twin.execution_guard', 'twin.verified_loader', 'twin.control_training', "
            "'twin.experiments') if m in sys.modules]; print(bad)")
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), str(root.parent / "common")])}
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# ---------------------------------------------------------------- split consistency (class C)

def _set_mapping(local, which: int, sql: str, *params):
    local["admin"].execute(sql, (*params, local["datasets"][which]))


def test_local_building_baseline_is_accepted(local):
    out, _ = _load(_local_req(local), _local_kinds(local))
    assert len(out.zones[local["zone"]].runs) == 1


@pytest.mark.parametrize("case", ["missing row", "valid false", "no split key", "null split", "malformed",
                                  "one step", "extra split"])
def test_mapping_problems_are_class_c_before_any_observation_query(local, case):
    if case == "missing row":
        _set_mapping(local, 1, "DELETE FROM core.dataset_mapping WHERE dataset_id = %s")
    elif case == "valid false":
        _set_mapping(local, 1, "UPDATE core.dataset_mapping SET valid = false WHERE dataset_id = %s")
    elif case == "no split key":
        _set_mapping(local, 1, "UPDATE core.dataset_mapping SET mapping = mapping - 'split' WHERE dataset_id = %s")
    elif case == "null split":
        _set_mapping(local, 1, "UPDATE core.dataset_mapping SET mapping = %s WHERE dataset_id = %s",
                     Jsonb({"split": None}))
    elif case == "malformed":
        bad = copy.deepcopy(SPLIT)
        bad["train"]["start"] = "2022-01-01T00:00:00"                     # no offset
        _set_mapping(local, 1, "UPDATE core.dataset_mapping SET mapping = %s WHERE dataset_id = %s",
                     Jsonb({"split": bad}))
    elif case == "one step":
        bad = copy.deepcopy(SPLIT)
        bad["train"]["end"] = "2022-03-01T23:45:00Z"                      # one 15-min step earlier
        _set_mapping(local, 1, "UPDATE core.dataset_mapping SET mapping = %s WHERE dataset_id = %s",
                     Jsonb({"split": bad}))
    else:
        _set_mapping(local, 1, "UPDATE core.dataset_mapping SET mapping = %s WHERE dataset_id = %s",
                     Jsonb({"split": {**SPLIT, "holdout": SPLIT["test"]}}))
    e, spy = _refusal(_local_req(local), _local_kinds(local))
    _assert_payload(e, CONFIG)
    assert spy.observation_queries() == []


def test_same_instants_in_another_notation_are_accepted(local):
    plus = {n: {k: v.replace("Z", "+00:00") for k, v in w.items()} for n, w in SPLIT.items()}
    _set_mapping(local, 1, "UPDATE core.dataset_mapping SET mapping = %s WHERE dataset_id = %s", Jsonb({"split": plus}))
    out, spy = _load(_local_req(local), _local_kinds(local))
    assert len(spy.observation_queries()) == 1 and len(out.zones[local["zone"]].runs) == 1


def test_datasets_without_any_split_give_class_c_not_the_frozen_dataset_message(local):
    for i in (0, 1):
        _set_mapping(local, i, "UPDATE core.dataset_mapping SET mapping = mapping - 'split' WHERE dataset_id = %s")
    e, _ = _refusal(_local_req(local), _local_kinds(local))
    _assert_payload(e, CONFIG)
    assert "declares no" not in e.detail and not any(d in str(e.__dict__) for d in local["datasets"])


# ---------------------------------------------------------------- missing observations and quality (class D)

def _delete(local, ptype, start, steps, which=None):
    ids = local["points"][ptype] if which is None else [local["points"][ptype][which]]
    t0 = pd.Timestamp(start)
    local["admin"].execute("DELETE FROM ts.observation WHERE point_id = ANY(%s) AND ts >= %s AND ts < %s",
                           (ids, t0.to_pydatetime(), (t0 + steps * D).to_pydatetime()))


S = pd.Timestamp(LOCAL_START)


@pytest.mark.parametrize("ptype, at, steps, accepted", [
    ("zone_air_temperature", S, 1, False),                        # start temperature missing
    ("zone_air_temperature", S - 100 * D, 8, True),                # warm-up gap 2 h: carried
    ("zone_air_temperature", S - 100 * D, 9, False),               # warm-up gap 2 h 15 min
    ("zone_air_temperature", S + 10 * D, 8, True),                 # horizon gap 2 h: Tr carried
    ("zone_air_temperature", S + 10 * D, 9, False),
    ("outdoor_temperature", S + 10 * D, 4, True),                  # weather gap 1 h: carried
    ("outdoor_temperature", S + 10 * D, 5, False),                 # 1 h 15 min
    ("solar_irradiance", S - 50 * D, 5, True),                     # irradiance is not a warm-up input
    ("solar_irradiance", S + 50 * D, 5, False),                    # but is needed over the horizon
    ("zone_setpoint", S + 95 * D, 1, False),                       # last horizon step
    ("zone_setpoint", S - 288 * D, 1, False),                      # first warm-up step
    ("zone_setpoint", S - 289 * D, 1, True),                       # before the warm-up
    ("zone_setpoint", S + 96 * D, 1, True),                        # at the target row: never read
    ("hvac_power", S, 96, True),                                   # discarded, never required
])
def test_missing_observations(local, ptype, at, steps, accepted):
    _delete(local, ptype, at, steps)
    if accepted:
        out, _ = _load(_local_req(local), _local_kinds(local))
        assert len(out.zones[local["zone"]].runs) == 1
    else:
        e, spy = _refusal(_local_req(local), _local_kinds(local))
        _assert_payload(e, HISTORY)


@pytest.mark.parametrize("where", [S + 5 * D, S - 5 * D])
def test_one_of_two_valves_missing_is_never_read_as_a_closing_valve(local, where):
    _delete(local, "valve_position", where, 1, which=0)
    e, _ = _refusal(_local_req(local), _local_kinds(local))
    _assert_payload(e, HISTORY)


@pytest.mark.parametrize("quality, accepted", [(1, False), (2, False), (3, False), (4, False), (0, True)])
def test_start_temperature_quality(local, quality, accepted):
    local["admin"].execute("UPDATE ts.observation SET quality = %s WHERE point_id = ANY(%s) AND ts = %s",
                           (quality, local["points"]["zone_air_temperature"], S.to_pydatetime()))
    if accepted:
        _load(_local_req(local), _local_kinds(local))
    else:
        e, _ = _refusal(_local_req(local), _local_kinds(local))
        _assert_payload(e, HISTORY)


def test_implausible_start_temperature_is_dropped(local):
    local["admin"].execute("UPDATE ts.observation SET value = 48.0 WHERE point_id = ANY(%s) AND ts = %s",
                           (local["points"]["zone_air_temperature"], S.to_pydatetime()))
    e, _ = _refusal(_local_req(local), _local_kinds(local))
    _assert_payload(e, HISTORY)


def test_injected_fixture_faults(env):
    """b-twin z-1r: the quality-4 temperature at 2022-01-21T10:00Z as a start is class D; the implausible
    setpoint at 2022-01-22T10:00Z inside the horizon is class D; z-2r is unaffected on those dates."""
    for start in (QUALITY4_T, BAD_SP - 4 * D):
        e, _ = _refusal(_req(start.strftime("%Y-%m-%dT%H:%M:%SZ"), 240), {"z-1r": "mixed"})
        _assert_payload(e, HISTORY)
        out, _ = _load(_req(start.strftime("%Y-%m-%dT%H:%M:%SZ"), 240), {"z-2r": "mixed"})
        assert len(out.zones["z-2r"].runs) == 1
    e, _ = _refusal(_req(QUALITY4_T.strftime("%Y-%m-%dT%H:%M:%SZ"), 240))     # the whole request is refused
    _assert_payload(e, HISTORY)


# ---------------------------------------------------------------- causality

def test_rows_after_the_start_do_not_change_the_context(local):
    base, _ = _load(_local_req(local), _local_kinds(local))
    moved_types = ("outdoor_temperature", "zone_air_temperature", "zone_setpoint")     # stay plausible
    local["admin"].execute("UPDATE ts.observation SET value = value + 1.5 WHERE point_id = ANY(%s) AND ts >= %s",
                           ([p for t in moved_types for p in local["points"][t]], S.to_pydatetime()))
    moved, _ = _load(_local_req(local), _local_kinds(local))
    a, b = base.zones[local["zone"]].runs, moved.zones[local["zone"]].runs
    for f in ("Tw", "uw", "Trmw"):
        assert getattr(a.seg, f).tobytes() == getattr(b.seg, f).tobytes(), f
    assert a.spw.tobytes() == b.spw.tobytes()
    assert a.seg.T0.tobytes() != b.seg.T0.tobytes()                # the start itself is in the horizon


def test_rows_after_the_read_window_never_matter(local):
    base, _ = _load(_local_req(local, horizon_min=240), _local_kinds(local))
    local["admin"].execute("UPDATE ts.observation SET value = value + 3.0 WHERE point_id = ANY(%s) AND ts >= %s",
                           ([p for ps in local["points"].values() for p in ps], (S + 16 * D).to_pydatetime()))
    _assert_same(base, _load(_local_req(local, horizon_min=240), _local_kinds(local))[0])


# ---------------------------------------------------------------- row order (D-2b3-13, option N)

class StubConn:
    """Feeds data.load a fixed list of rows (any order); records nothing else."""

    def __init__(self, rows):
        self.rows = rows

    @contextmanager
    def cursor(self, **kw):
        rows = self.rows

        class Cur:
            def execute(self, sql, params=None):
                pass

            def fetchall(self):
                return list(rows)
        yield Cur()


def test_permuted_rows_give_the_same_loaded_data_for_groups_of_at_most_two_points(env):
    """A regression check on this pandas version, not a proof of determinism across execution plans."""
    rw = ss.read_window(pd.Timestamp("2022-02-14T06:00:00Z").to_pydatetime(), 96)
    with db.connect() as conn:
        info = data.building_info(conn, "b-twin", need_split=False)
        with conn.cursor() as cur:
            cur.execute("""SELECT p.id, p.zone_id, p.point_type, o.ts, o.value, o.quality
                             FROM ts.observation o JOIN core.point p ON p.id = o.point_id
                            WHERE p.building_id = 'b-twin' AND p.point_type = ANY(%s) AND o.ts >= %s AND o.ts < %s
                            ORDER BY p.id, o.ts""",
                        (list(data.ALL_TYPES), rw.context_start.to_pydatetime(), rw.read_end.to_pydatetime()))
            rows = [tuple(r.values()) for r in cur.fetchall()]
    rng = np.random.default_rng(11)
    shuffled = [rows[i] for i in rng.permutation(len(rows))]
    reverse = rows[::-1]
    loads = [data.load(StubConn(x), info, rw.context_start, rw.read_end) for x in (rows, shuffled, reverse)]
    for other in loads[1:]:
        pd.testing.assert_frame_equal(loads[0].weather, other.weather, check_exact=True)
        for z in loads[0].zones:
            pd.testing.assert_frame_equal(loads[0].zones[z], other.zones[z], check_exact=True)


def _points(groups: dict[tuple[str | None, str], int]) -> pd.DataFrame:
    rows = []
    for (zone, ptype), n in groups.items():
        rows += [{"id": len(rows) + i, "zone_id": zone, "point_type": ptype, "dataset_id": "x"} for i in range(n)]
    return pd.DataFrame(rows)


BASE_GROUPS = {(None, "outdoor_temperature"): 1, (None, "solar_irradiance"): 1, ("z", "zone_air_temperature"): 1,
               ("z", "zone_setpoint"): 1, ("z", "valve_position"): 2}


@pytest.mark.parametrize("change, expected", [
    ({}, False),
    ({("z", "valve_position"): 3}, True),
    ({("z", "zone_air_temperature"): 3}, True),
    ({("z", "zone_setpoint"): 4}, True),
    ({(None, "outdoor_temperature"): 3}, True),
    ({(None, "solar_irradiance"): 2}, False),
    ({("z", "valve_position"): 2, ("z", "heating_valve_position"): 1}, True),   # all valve types average together
    ({("other", "valve_position"): 5}, False),                                  # a zone the scenario does not use
    ({(None, "hvac_power"): 5}, False),                                         # discarded, not aggregated into output
])
def test_order_warning_is_a_metadata_threshold(change, expected):
    assert si.order_sensitive_aggregation(_points({**BASE_GROUPS, **change}), ["z"]) is expected


def test_order_warning_does_not_depend_on_values(env):
    loaded, m, info, req = _loaded()
    moved = copy.deepcopy(loaded)
    for f in moved.zones.values():
        f["u"] = f["u"] * 0.5
    a = si.build_inputs(loaded, req, KINDS, m, info.points).provenance.order_sensitive_aggregation
    b = si.build_inputs(moved, req, KINDS, m, info.points).provenance.order_sensitive_aggregation
    assert a is b is False
    three = pd.concat([info.points, info.points[info.points["point_type"] == "valve_position"].head(1)
                       .assign(id=-1)], ignore_index=True)
    assert si.build_inputs(loaded, req, KINDS, m, three).provenance.order_sensitive_aggregation is True
    with pytest.raises(TypeError):
        si.order_sensitive_aggregation(info.points.to_dict(), ["z-1r"])


# ---------------------------------------------------------------- serialized errors (problem+json)

def _app():
    app = FastAPI()
    problems.install(app)

    @app.get("/test/scenario-inputs/{case}")
    def run(case: str):
        if case == "chained":
            try:
                raise ValueError("secret /var/lib/x b-twin z-1r 2022-02-14T06:00:00Z")
            except ValueError:
                raise ss.dates_refused()
        if case == "assert":
            loaded, m, info, req = _loaded()
            si.build_inputs(_shifted(loaded, "late"), req, KINDS, m, info.points)
        starts = {"B": "2022-03-05T00:00:00Z", "D": "2022-01-01T00:00:00Z", "ok": "2022-02-14T06:00:00Z",
                  "frozen-404": "2022-02-14T06:00:00Z", "frozen-422": "2022-02-14T06:00:00Z"}
        building = {"frozen-404": "b-nowhere", "frozen-422": "b-novalue"}.get(case, "b-twin")
        with db.connect() as conn:
            si.load_inputs(conn, _req(starts[case], building=building), KINDS)
        return {"ok": True}
    return app


SENSITIVE = [r"\d{4}-\d{2}-\d{2}", r"z-1r", r"z-2r", r"z-nov", r"twinsyn", r"ds-loc", r"/var/", r"secret",
             r"48\.0", r"45\.0"]


@pytest.mark.parametrize("case, errors", [("B", DATES), ("D", HISTORY), ("chained", DATES)])
def test_serialized_error_bodies_are_exactly_the_fixed_payload(env, case, errors):
    with TestClient(_app(), raise_server_exceptions=False) as client:
        resp = client.get(f"/test/scenario-inputs/{case}")
    assert resp.status_code == 400 and resp.headers["content-type"].startswith("application/problem+json")
    path = f"/test/scenario-inputs/{case}"
    assert resp.json() == {"type": "https://buildingmind.ai/problems/validation-failed", "title": "Bad Request",
                           "status": 400, "code": "VALIDATION_FAILED", "detail": "Invalid scenario request",
                           "instance": path, "errors": errors}
    text = resp.text.replace(path, "")
    assert not any(re.search(p, text) for p in SENSITIVE), text
    assert "b-twin" not in text


def test_serialized_class_c_body(local):
    _set_mapping(local, 1, "UPDATE core.dataset_mapping SET valid = false WHERE dataset_id = %s")
    app = FastAPI()
    problems.install(app)

    @app.get("/test/c")
    def run():
        with db.connect() as conn:
            si.load_inputs(conn, _local_req(local), _local_kinds(local))

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/test/c")
    assert resp.status_code == 400
    assert resp.json() == {"type": "https://buildingmind.ai/problems/validation-failed", "title": "Bad Request",
                           "status": 400, "code": "VALIDATION_FAILED", "detail": "Invalid scenario request",
                           "instance": "/test/c", "errors": CONFIG}
    assert local["building"] not in resp.text and not any(d in resp.text for d in local["datasets"])


def test_broken_invariant_is_the_generic_500(env):
    with TestClient(_app(), raise_server_exceptions=False) as client:
        resp = client.get("/test/scenario-inputs/assert")
    assert resp.status_code == 500
    assert resp.json() == {"type": "https://buildingmind.ai/problems/internal", "title": "Internal Server Error",
                           "status": 500, "code": "INTERNAL", "detail": "Unexpected error; see logs with this trace_id",
                           "instance": "/test/scenario-inputs/assert"}


def test_frozen_building_info_messages_pass_through_unchanged(env):
    with TestClient(_app(), raise_server_exceptions=False) as client:
        r404 = client.get("/test/scenario-inputs/frozen-404")
        r422 = client.get("/test/scenario-inputs/frozen-422")
    assert r404.status_code == 404 and r404.json()["detail"] == "Building 'b-nowhere' not found"
    assert r422.status_code == 422 and r422.json()["code"] == "CAPABILITY_MISSING"
    assert r422.json()["missing"] == ["outdoor_temperature"]


# ---------------------------------------------------------------- integration with 2b.1 and 2b.2

SCOPE_ZONE = {"setpoint": "unsupported", "valve_kind": "mixed", "thermal_structure": "1r1c",
              "controller_structure": "pi", "setpoint_evidence": "consistent", "valve_time_constant_h": 0.0,
              "actions": ["NO_ACTION", "HVAC_REDUCE", "HVAC_OFF"]}


def _scope():
    return {"building_id": "b-twin", "protocol": "m2.1", "zones": {"z-1r": dict(SCOPE_ZONE)}, "excluded_zones": {},
            "unsupported_actions": {"SCHEDULE_SHIFT": "not supported by the data-driven twin"},
            "energy": {"basis": "UNAVAILABLE"}, "notes": ["synthetic scope"], "source": "synthetic test scope"}


def test_request_to_simulation_chain_without_set_setpoint(env):
    """parse_request -> check_capability -> assess_validity -> load_inputs -> zone_timeline ->
    simulate_timeline, synthetic parameters. SET_SETPOINT is excluded (D-2b3-11 not approved for 2b.3).
    The test checks that the pieces fit and that the inputs are aligned; it computes no outcome."""
    actions = [{"zone_id": "z-1r", "action_type": "HVAC_REDUCE", "value": 0.5, "start_offset_min": 60,
                "duration_min": 120},
               {"zone_id": "z-1r", "action_type": "HVAC_OFF", "start_offset_min": 300, "duration_min": 60}]
    req = _req("2022-02-14T06:00:00Z", 480, actions=actions)
    cap = sa.check_capability(req, _scope())
    assert sa.assess_validity(req).in_distribution
    kinds = {z: c.valve_kind for z, c in cap.zones.items()}
    out, _ = _load(req, kinds)
    zi = out.zones["z-1r"]
    tl = sa.zone_timeline(req, "z-1r", len(zi.runs), zi.runs.sp)
    base = simulate_timeline("1r1c", THERMAL_1R, zi.kind, CTRL_PI, zi.runs, Timeline.constant(1, req.steps),
                             controller_structure="pi")
    what_if = simulate_timeline("1r1c", THERMAL_1R, zi.kind, CTRL_PI, zi.runs, tl, controller_structure="pi")
    assert base.T.shape == what_if.T.shape == (1, 32)
    assert np.array_equal(what_if.u[:, 20:24], np.zeros((1, 4)))           # HVAC_OFF steps deliver no valve
    assert np.array_equal(base.T[:, :4], what_if.T[:, :4])                 # identical before the first action
    ref = control.closed_loop("1r1c", THERMAL_1R, "mixed", CTRL_PI, zi.runs)
    assert ref[0].tobytes() == base.T.tobytes() and ref[1].tobytes() == base.u.tobytes()


def test_repeated_requests_give_identical_inputs(env):
    req = _req("2022-02-14T06:00:00Z")
    a, _ = _load(req)
    b, _ = _load(req)
    _assert_same(a, b)


def test_action_order_does_not_change_the_inputs(env):
    acts = [{"zone_id": "z-1r", "action_type": "HVAC_OFF", "start_offset_min": 0, "duration_min": 60},
            {"zone_id": "z-2r", "action_type": "HVAC_OFF", "start_offset_min": 0, "duration_min": 60}]
    a, _ = _load(_req("2022-02-14T06:00:00Z", actions=acts))
    b, _ = _load(_req("2022-02-14T06:00:00Z", actions=acts[::-1]))
    c, _ = _load(_req("2022-02-14T06:00:00Z"), dict(reversed(list(KINDS.items()))))
    _assert_same(a, b)
    _assert_same(a, c)

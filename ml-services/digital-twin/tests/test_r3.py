"""Remediation step R3 (research doc 13.11): the closure gate, candidates A and B. Historical
forecasting only. Unit tests use small synthetic zones. Database tests use the session's synthetic
b-twin and its frozen m2.1 control model, which must stay untouched."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bm_common.problems import ApiError
from twin import control, evaluation
from tests.test_control import THERMAL, _zone

CTRL = {"kp": 0.5, "ki": 0.0, "u0": 0.1}
W = control.GATE_WINDOW


# ---------------------------------------------------------------- gate conditions

def test_valve_history_uses_only_the_previous_24_hours_and_needs_complete_history():
    u = np.r_[np.full(100, 0.4), np.zeros(200), np.full(50, 0.3), np.zeros(150)]
    vc = control.valve_closed_history(u)
    assert not vc[:W].any()                                         # fewer than 96 earlier steps
    assert not vc[100 + W - 1] and vc[100 + W]                      # step 196 sees steps 100-195, all closed
    assert vc[300] and not vc[301]                                  # step 301 sees the 0.3 at step 300
    assert not vc[350 + W - 1] and vc[350 + W]
    for t in (150, 196, 300, 446, 499):                             # nothing at or after t matters
        changed = u.copy()
        changed[t:] = 1.0 - changed[t:]
        assert control.valve_closed_history(changed)[t] == vc[t]
    almost = np.zeros(300)
    almost[150] = control.GATE_CLOSED                               # at the threshold: not closed
    assert not control.valve_closed_history(almost)[151 + W - 1] and control.valve_closed_history(almost)[151 + W]
    gap = np.zeros(300)
    gap[200] = np.nan                                               # one missing reading: incomplete history
    vg, cg = control.valve_closed_history(gap), control.valve_history_complete(gap)
    assert vg[200] and not vg[201] and not vg[200 + W] and vg[201 + W]
    assert np.array_equal(vg, cg)                                   # all present readings are closed here


def test_meter_quiet_needs_48_readings_and_a_small_mean():
    net = np.r_[np.full(200, 0.05), np.full(200, 0.5), np.full(200, -0.02)]
    mq = control.meter_quiet(net, len(net))
    assert not mq[:control.METER_MODE_MIN_STEPS].any() and mq[control.METER_MODE_MIN_STEPS]
    assert mq[199] and not mq[300] and mq[599]
    for t in (100, 300, 599):
        changed = net.copy()
        changed[t:] = 9.0
        assert control.meter_quiet(changed, len(net))[t] == mq[t]
    sparse = np.full(300, np.nan)
    sparse[::3] = 0.0                                               # 32 readings per 96 steps: too few
    assert not control.meter_quiet(sparse, 300).any()
    assert not control.meter_quiet(None, 50).any()


# ---------------------------------------------------------------- the gated controller

def _gated_frame(seed: int = 0):
    f = _zone(12, CTRL)
    rng = np.random.default_rng(seed)
    f["Gv"] = rng.random(len(f)) < 0.4
    f["Gm"] = rng.random(len(f)) < 0.5
    return f


def test_gate_holds_gated_runs_at_zero_and_leaves_the_rest_unchanged():
    f = _gated_frame()
    rows = np.ones(len(f), bool)
    r = control.runs(f, rows, 96, 8, "mixed")
    plain = control.replay(CTRL, "mixed", THERMAL, r)
    A = control.replay({**CTRL, "closure_gate": 1.0}, "mixed", THERMAL, r)
    B = control.replay({**CTRL, "closure_gate": 2.0}, "mixed", THERMAL, r)
    gA, gB = r.vc, r.vc & r.mq
    assert gA.any() and (~gA).any() and (gA & ~gB).any()
    assert (A[gA] == 0).all() and np.array_equal(A[~gA], plain[~gA])
    assert (B[gB] == 0).all() and np.array_equal(B[~gB], plain[~gB])
    T0, u0 = control.closed_loop("1r1c", THERMAL, "mixed", CTRL, r)
    TA, uA = control.closed_loop("1r1c", THERMAL, "mixed", {**CTRL, "closure_gate": 1.0}, r)
    assert (uA[gA] == 0).all() and np.array_equal(uA[~gA], u0[~gA]) and np.array_equal(TA[~gA], T0[~gA])
    # without the flag the gate columns change nothing
    r_plain = control.runs(f.drop(columns=["Gv", "Gm"]), rows, 96, 8, "mixed")
    assert r_plain.vc is None and np.array_equal(control.replay(CTRL, "mixed", THERMAL, r_plain), plain)


def test_gate_is_refused_in_what_if_runs_and_needs_its_columns():
    f = _gated_frame()
    rows = np.ones(len(f), bool)
    r = control.runs(f, rows, 96, 8, "mixed")
    g = {**CTRL, "closure_gate": 1.0}
    for kw in ({"sp_delta": 1.0}, {"u_scale": 0.5}, {"valve_off": True}):
        with pytest.raises(ValueError, match="never in what-if"):
            control.closed_loop("1r1c", THERMAL, "mixed", g, r, **kw)
    control.closed_loop("1r1c", THERMAL, "mixed", CTRL, r, sp_delta=1.0)          # ungated what-if still runs
    bare = control.runs(f.drop(columns=["Gv", "Gm"]), rows, 96, 8, "mixed")
    with pytest.raises(ValueError, match="gate history"):
        control.replay(g, "mixed", THERMAL, bare)
    with pytest.raises(ValueError, match="unknown closure gate"):
        control.replay({**CTRL, "closure_gate": 3.0}, "mixed", THERMAL, r)


def test_masked_losses_keep_units_matched():
    t = pd.date_range("2022-01-03", periods=4, freq="h", tz="UTC")
    x = evaluation.loss(np.ones((4, 2)), np.zeros((4, 2)), t)
    m = evaluation.masked(x, np.array([True, False, True, False]))
    assert m.t.equals(x.t) and m.n.tolist() == [2, 0, 2, 0] and evaluation.summary(m)["units"] == 2


# ---------------------------------------------------------------- cross-validation on b-twin

def _rows(env):
    return env.execute("SELECT id, md5(m::text) FROM ml.model m ORDER BY id").fetchall()


def test_r3_cross_validation_decides_without_touching_any_model(env, trained, control_m21_trained):
    before = _rows(env)
    mid = control_m21_trained["model_id"]
    plain = evaluation.cross_validate("b-twin", mid, boot=50)
    result = evaluation.cross_validate("b-twin", mid, boot=50, r3=True)
    assert _rows(env) == before
    assert result["meta"]["stage"] == "R3" and result["meta"]["gate"]["closed"] == control.GATE_CLOSED
    for name, c in plain["comparisons"].items():                    # the M2.1 baseline reproduces exactly
        assert result["comparisons"][name]["average"].get("rel") == c["average"].get("rel")
    for cand in evaluation.R3_CANDIDATES:
        d = result["r3_decision"][cand]
        assert isinstance(d["passed"], bool) and len(d["checks"]) == 11
        assert f"V1: {cand} vs persistence" in result["comparisons"]
    for direction in result["directions"].values():
        for z in ("z-1r", "z-2r"):
            g = direction["zones"][z]["gate"]
            assert 0 <= g["gate_B_share"] <= g["gate_A_share"] <= 1
            assert set(g["false_open"]) >= {"m21_refit", "r3_gate_A", "r3_gate_B", "persistence"}
            assert g["valve_history_incomplete_share"] is not None
    assert set(result["r3_false_open"]) == {"pooled", "A->B", "B->A"}
    with pytest.raises(ValueError):
        evaluation.cross_validate("b-twin", mid, boot=10, r2=True, r3=True)
    assert evaluation.save(result).name.startswith("r3-cv-")


# ---------------------------------------------------------------- validation confirmation on b-twin

def test_r3_validation_confirmation_scores_once_without_touching_any_model(env, trained, control_m21_trained, monkeypatch):
    # b-twin is not an approved pair; the harness is exercised on it by widening the approved set in this test only
    monkeypatch.setattr(evaluation, "R3_VALIDATION_APPROVED", evaluation.R3_VALIDATION_APPROVED | {("b-twin", "r3_gate_B")})
    before = _rows(env)
    mid = control_m21_trained["model_id"]
    result = evaluation.validate_r3("b-twin", mid, "r3_gate_B", boot=50)
    assert _rows(env) == before                                       # no model row written or changed
    meta = result["meta"]
    assert meta["candidate"] == "r3_gate_B" and meta["reference"] == evaluation.VAL_REF
    assert meta["git_tree_clean"] in (True, False, None)
    assert pd.Timestamp(meta["data_window"][1]) < pd.Timestamp(meta["validation"][1])   # never the test year
    d = result["r3_validation_decision"]
    assert isinstance(d["passed"], bool) and len(d["checks"]) == 7
    assert set(d["reported_not_deciding"]) == {"3_v1_rel_ci95", "3_v1_interval_upper_below_zero",
                                               "7_criterion_rel_ci95", "7_criterion_interval_upper_within_6pct"}
    assert "V1: r3_gate_B vs m21_frozen" in result["comparisons"]
    assert not any("gate_A" in k for z in result["zones"].values() for k in z.get("gate", {}))
    assert not any("r3_gate_A" in k for k in result["comparisons"])
    for z in ("z-1r", "z-2r"):
        g = result["zones"][z]["gate"]
        assert set(g["false_open"]) >= {"m21_frozen", "r3_gate_B", "persistence"}
    with pytest.raises(ApiError):                                     # one time only
        evaluation.validate_r3("b-twin", mid, "r3_gate_B", boot=10)
    assert evaluation.save(result, tag="val").name.startswith("r3-val-")


# ---------------------------------------------------------------- validation restricted to the approved pair

class _Touched(Exception):
    pass


def _forbid_reads(monkeypatch, marker=None):
    """Any database connection, data load or marker lookup raises, so a test can show where the run stops."""
    def boom(*a, **k):
        raise _Touched("read attempted")
    monkeypatch.setattr(evaluation.db, "connect", boom)
    monkeypatch.setattr(evaluation, "load", boom)
    monkeypatch.setattr(evaluation, "validation_marker", (lambda b, c: marker) if marker else boom)


@pytest.mark.parametrize("building, cand", [("b-solace", "r3_gate_B"), ("b-umar", "r3_gate_B"), ("b-dfab", "r3_gate_A"),
                                            ("b-solace", "r3_gate_A"), ("b-twin", "r3_gate_B")])
def test_r3_validation_rejects_unapproved_pairs_before_reading_anything(monkeypatch, building, cand):
    _forbid_reads(monkeypatch)
    with pytest.raises(ApiError) as exc:
        evaluation.validate_r3(building, "any-model-id", cand, boot=10)
    assert exc.value.code == "FORBIDDEN" and "b-dfab/r3_gate_B" in exc.value.detail


def test_r3_validation_rejects_unknown_candidates_before_reading_anything(monkeypatch):
    _forbid_reads(monkeypatch)
    with pytest.raises(ValueError):
        evaluation.validate_r3("b-dfab", "any-model-id", "r3_gate_C", boot=10)


def test_r3_validation_accepts_the_approved_pair(monkeypatch, tmp_path):
    assert evaluation.R3_VALIDATION_APPROVED == {("b-dfab", "r3_gate_B")}
    evaluation.require_approved_validation("b-dfab", "r3_gate_B")            # no error
    _forbid_reads(monkeypatch, marker=tmp_path / "r3-val-r3_gate_B.started")
    with pytest.raises(_Touched):                                         # passes the restriction, stops at the database
        evaluation.validate_r3("b-dfab", "any-model-id", "r3_gate_B", boot=10)
    assert not (tmp_path / "r3-val-r3_gate_B.started").exists()

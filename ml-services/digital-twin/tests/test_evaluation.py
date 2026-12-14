"""Remediation step R1 (protocol m2.2): training-year cross-validation, leakage guards, matched runs,
metrics and the weekly-block bootstrap.

Unit tests use small synthetic zones (tests/test_control.py's _zone). Database tests use the
session's synthetic b-twin and its milestone-2.1 control model, which must stay untouched."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from twin import control, evaluation, rc
from tests.test_control import THERMAL, _zone

REAL_SPLIT = {"train": {"start": "2019-07-01T00:00:00Z", "end": "2021-07-01T00:00:00Z"},
              "validation": {"start": "2021-07-01T00:00:00Z", "end": "2022-07-01T00:00:00Z"},
              "test": {"start": "2022-07-01T00:00:00Z", "end": "2023-07-01T00:00:00Z"}}
TP = {"kind": "mixed", "structure": "1r1c", "params": THERMAL}


def _frame(n_days: int = 60) -> pd.DataFrame:
    f = _zone(n_days, {"kp": 0.5, "ki": 0.0, "u0": 0.1})
    f.index = pd.date_range("2022-01-01", periods=len(f), freq="15min", tz="UTC")
    return f


def _folds(f: pd.DataFrame) -> dict[str, evaluation.Fold]:
    start = f.index[0] + pd.Timedelta(days=4)
    mid = start + pd.Timedelta(days=28)
    return {"A": evaluation.Fold("A", start, mid), "B": evaluation.Fold("B", mid, f.index[-1] + pd.Timedelta(minutes=15))}


# ---------------------------------------------------------------- folds and leakage

def test_folds_are_the_two_training_years_chronological_and_disjoint():
    fs = evaluation.folds(REAL_SPLIT)
    assert (fs["A"].start, fs["A"].end) == (pd.Timestamp("2019-07-01", tz="UTC"), pd.Timestamp("2020-07-01", tz="UTC"))
    assert (fs["B"].start, fs["B"].end) == (pd.Timestamp("2020-07-01", tz="UTC"), pd.Timestamp("2021-07-01", tz="UTC"))
    from tests.conftest import SPLIT
    short = evaluation.folds(SPLIT)                     # 60-day synthetic split: two halves
    assert short["A"].start == pd.Timestamp(SPLIT["train"]["start"]) and short["B"].end == pd.Timestamp(SPLIT["train"]["end"])
    assert short["A"].end == short["B"].start
    grid = pd.date_range("2019-06-26", "2021-07-10", freq="15min", tz="UTC")
    a, b = fs["A"].rows(grid), fs["B"].rows(grid)
    assert not (a & b).any() and grid[a | b].min() >= fs["A"].start and grid[a | b].max() < fs["B"].end


def test_fitting_after_the_held_out_fold_embargoes_its_warm_up():
    f = _frame()
    fs = _folds(f)
    after = evaluation.fit_rows(f.index, fs["B"], fs["A"])          # held-out A lies before B
    before = evaluation.fit_rows(f.index, fs["A"], fs["B"])         # held-out B lies after A: nothing to embargo
    assert np.array_equal(before, fs["A"].rows(f.index))
    assert after.sum() == fs["B"].rows(f.index).sum() - evaluation.EMBARGO_STEPS
    r = control.runs(f, after, rc.FIT_H, 48, "mixed")
    first_warmup = f.index[r.seg.starts - rc.WARMUP - evaluation.RUNNING_MEAN_STEPS]
    assert len(r) and first_warmup.min() >= fs["B"].start            # no warm-up or running mean from fold A
    assert f.index[r.seg.starts + rc.FIT_H - 1].max() < fs["B"].end


def test_refit_ignores_everything_in_the_held_out_fold():
    f = _frame()
    fs = _folds(f)
    frozen = {"structure": "p", "controller": {"kp": 0.5, "ki": 0.0, "u0": 0.1}}
    for fit_name, held_name in evaluation.DIRECTIONS:
        fit = evaluation.fit_rows(f.index, fs[fit_name], fs[held_name])
        score = fs[held_name].rows(f.index)
        _, _, params = evaluation.evaluate_zone(f, fit, score, TP, frozen, None)
        g = f.copy()
        rng = np.random.default_rng(1)
        for col in ("T", "Tmeas", "Tff", "u", "sp", "To"):        # corrupt the held-out fold completely
            g.loc[score, col] = rng.uniform(0, 40, score.sum()) if col != "u" else rng.uniform(0, 1, score.sum())
        _, _, params2 = evaluation.evaluate_zone(g, fit, score, TP, frozen, None)
        assert params2 == params, (fit_name, held_name)
        assert params["kp"] == pytest.approx(0.5, rel=0.1)


def test_load_training_never_reads_beyond_the_training_split(env, monkeypatch):
    from bm_common import db
    from tests.conftest import SPLIT
    seen = []
    real = evaluation.load

    def spy(conn, info, start, end):
        seen.append(end)
        return real(conn, info, start, end)
    monkeypatch.setattr(evaluation, "load", spy)
    with db.connect() as conn:
        info = evaluation.building_info(conn, "b-twin")
        loaded = evaluation.load_training(conn, info)
        net, source = evaluation.meter(conn, info, loaded.grid)
    assert seen == [pd.Timestamp(SPLIT["train"]["end"])]
    assert loaded.grid[-1] < pd.Timestamp(SPLIT["train"]["end"])
    assert source == "hvac_power" and len(net) == len(loaded.grid)


# ---------------------------------------------------------------- matched runs and metrics

def test_every_model_is_scored_on_identical_runs():
    f = _frame()
    fs = _folds(f)
    fit, score = evaluation.fit_rows(f.index, fs["A"], fs["B"]), fs["B"].rows(f.index)
    rec, losses, _ = evaluation.evaluate_zone(f, fit, score, TP, {"structure": "p", "controller": {"kp": 0.5, "ki": 0.0, "u0": 0.1}}, None)
    for metric, ms in losses.items():
        ts = [x.t for x in ms.values()]
        assert all(t.equals(ts[0]) for t in ts), metric
        assert set(ms) >= {"persistence", "m21_refit", "m21_frozen_insample"}
    assert set(losses) == {"T_1h", "T_6h", "T_24h", "V1", "V2", "V3"}
    r = control.runs(f, score, 96, rc.EVAL_STRIDE, "mixed")
    assert rec["fingerprints"]["valve"] == evaluation.fingerprint(r) and rec["runs"] == len(r)
    # persistence and the controllers start from the same measured state: at k=0 the replayed valve is the
    # start valve relaxed once, and the persistence valve is the start valve itself
    assert losses["V1"]["persistence"].n.sum() == losses["V1"]["m21_refit"].n.sum() == len(r) * 96


def test_unmatched_runs_are_refused():
    t = pd.date_range("2022-01-01", periods=10, freq="h", tz="UTC")
    a = evaluation.loss(np.ones(10), np.zeros(10), t)
    b = evaluation.loss(np.ones(9), np.zeros(9), t[1:])
    with pytest.raises(ValueError, match="unmatched"):
        evaluation.boot_compare({"z": a}, {"z": b}, B=10)


def test_losses_give_rmse_mae_bias_and_the_average_opening_error():
    t = pd.date_range("2022-01-01", periods=2, freq="D", tz="UTC")
    pred = np.array([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    actual = np.array([[0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, np.nan]])
    s = evaluation.summary(evaluation.loss(pred, actual, t))
    assert s["n"] == 7 and s["rmse"] == pytest.approx(np.sqrt(4 / 7)) and s["bias"] == pytest.approx(0.0)
    # same mean opening, opposite timing: trajectory error 1, average-opening error 0
    v2 = evaluation.summary(evaluation.loss(pred[:1].mean(1), actual[:1].mean(1), t[:1]))
    assert v2["rmse"] == 0.0
    assert evaluation._blocks(np.arange(8.0)[None, :], 4).tolist() == [[1.5, 5.5]]
    assert list(evaluation.seasons_of(pd.DatetimeIndex(["2022-01-15", "2022-04-15", "2022-07-15", "2022-10-15", "2022-12-01"],
                                                         tz="UTC"))) == ["DJF", "MAM", "JJA", "SON", "DJF"]


def test_weekly_block_bootstrap_is_paired_deterministic_and_weights_zones_equally():
    t = pd.date_range("2022-01-03", periods=24 * 7 * 8, freq="h", tz="UTC")       # 8 weeks
    rng = np.random.default_rng(0)
    y = rng.normal(size=len(t))
    good = {"z1": evaluation.loss(y + rng.normal(0, 0.5, len(t)), y, t), "z2": evaluation.loss(y + rng.normal(0, 0.1, len(t)), y, t)}
    bad = {"z1": evaluation.loss(y + rng.normal(0, 1.0, len(t)), y, t), "z2": evaluation.loss(y + rng.normal(0, 0.2, len(t)), y, t)}
    rec, d, rel = evaluation.boot_compare(good, bad, B=200)
    rec2, _, _ = evaluation.boot_compare(good, bad, B=200)
    assert rec == rec2 and rec["weeks"] == 8 and rec["verdict"] == "improves" and rec["rel_ci95"][1] < 0
    assert rec["candidate_rmse"] == pytest.approx(np.mean([np.sqrt(good[z].sse.sum() / good[z].n.sum()) for z in good]))
    same, _, _ = evaluation.boot_compare(good, good, B=50)
    assert same["diff"] == 0 and same["diff_ci95"] == [0.0, 0.0] and same["verdict"] == "inconclusive"
    worse, _, rel_w = evaluation.boot_compare(bad, good, B=200)
    assert worse["verdict"] == "worsens"
    avg = evaluation.average_directions([rec, worse], [rel, rel_w])
    assert avg["consistent"] is False
    avg2 = evaluation.average_directions([rec, rec2], [rel, rel])
    assert avg2["consistent"] is True and avg2["verdict"] == "improves" and avg2["zones_improved_both_directions"] == ["z1", "z2"]


def test_direction_accuracy_counts_only_clear_meter_steps():
    f = _frame(10)
    n = len(f)
    m = control.mode("mixed", THERMAL, f["Trm"].to_numpy())
    net = np.where(np.arange(n) % 2 == 0, m * 2.0, 0.1)            # every other step is too small to count
    score = np.ones(n, bool)
    out = evaluation.direction_accuracy(f, score, TP, net)
    assert out["all"]["steps"] == (n + 1) // 2 and out["all"]["model_mode"] == 1.0
    assert evaluation.direction_accuracy(f, score, {**TP, "kind": "heating"}, net) == {"note": "mode fixed by valve kind"}


# ---------------------------------------------------------------- the full run on b-twin

def _rows(env):
    return env.execute("SELECT id, md5(m::text) FROM ml.model m ORDER BY id").fetchall()


def test_cross_validation_on_b_twin_leaves_every_model_untouched(env, trained, control_m21_trained):
    before = _rows(env)
    runs_before = env.execute("SELECT count(*) FROM ml.training_run").fetchone()[0]
    result = evaluation.cross_validate("b-twin", control_m21_trained["model_id"], boot=100)
    assert _rows(env) == before
    assert env.execute("SELECT count(*) FROM ml.training_run").fetchone()[0] == runs_before
    meta = result["meta"]
    assert meta["control_model"]["id"] == control_m21_trained["model_id"] and meta["direction_meter"] == "hvac_power"
    assert set(result["directions"]) == {"A->B", "B->A"}
    for key, d in result["directions"].items():
        for z in ("z-1r", "z-2r"):
            zr = d["zones"][z]
            assert "skipped" not in zr, zr
            assert zr["metrics"]["V2"]["m21_refit"]["rmse"] >= 0 and set(zr["metrics"]["V2"]["m21_refit"]["season"]) == set(evaluation.SEASONS)
        p = d["power"]
        assert p["P3_all_valves_closed"]["split_refit_analytic_kw"] == 0.0
        assert p["P6_min_heat_per_opening"]["split_refit"] >= 0 and p["runs_24h"] > 0
        assert set(p["metrics"]) == {"P1", "E24_measured_valves", "E24_closed_loop", "PEAK24_measured_valves",
                                     "PEAK24_closed_loop"}
    c = result["comparisons"]["V2: m21_refit vs persistence"]
    assert set(c["directions"]) == {"A->B", "B->A"} and "consistent" in c["average"]
    assert result["comparisons"]["P1: split_refit vs weather_refit"]["average"]["verdict"] == "improves"
    path = evaluation.save(result)
    text = path.read_text()
    assert json.loads(text)["meta"]["stage"] == "R1"
    import hashlib
    assert (path.parent / f"{path.name}.sha256").read_text().strip() == hashlib.sha256(text.encode()).hexdigest()


def test_cross_validation_refuses_a_model_of_another_kind(env, trained):
    from bm_common.problems import ApiError
    with pytest.raises(ApiError, match="not a control model"):
        evaluation.cross_validate("b-twin", trained["model_id"], boot=10)


def test_eval_cv_cli_needs_an_explicit_control_model(env):
    out = subprocess.run([sys.executable, "-m", "twin.experiments", "eval-cv", "--building", "b-twin"],
                         capture_output=True, text=True)
    assert out.returncode != 0 and "needs --control" in out.stderr

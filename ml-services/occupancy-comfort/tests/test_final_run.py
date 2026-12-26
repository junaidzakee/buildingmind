"""The one look at the test period: closed by default, open once, and the same numbers as the ordinary scorers."""

from __future__ import annotations

import inspect
import shutil
import sys

import pandas as pd
import pytest

from bm_common import db
from bm_common.problems import ApiError
from bm_common.settings import get_settings
from occupancy import SERVICE, comfort_forecast as cf, control_study as cs, energy_study as es, final_run, training
from tests.test_closed_test_period import TEST_START, requested  # noqa: F401 (fixture)
from tests.test_energy_study import runs

REQUEST = {"building_id": "b-room", "algorithm": "linear", "config": {"horizons": [30, 60]}}


@pytest.fixture()
def folder(env):
    root = get_settings().artefact_root / SERVICE / "final-run"
    shutil.rmtree(root, ignore_errors=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def metrics(env, model: str) -> dict:
    return env.execute("SELECT metrics FROM ml.model WHERE id = %s", (model,)).fetchone()[0]


def test_the_rehearsal_stays_out_of_the_test_period_and_changes_nothing(env, folder, requested):  # noqa: F811
    occupancy, comfort = training.train(REQUEST)["model_id"], cf.train({**REQUEST, "config": {"horizons": [60], "feature_set": "HISTORY"}})["model_id"]
    before = [metrics(env, m) for m in (occupancy, comfort)]
    requested.clear()
    out = final_run.run_models("validation", {"occupancy": occupancy, "comfort": comfort})
    assert requested and max(requested) <= TEST_START
    assert [metrics(env, m) for m in (occupancy, comfort)] == before
    for m in out["models"].values():
        d = m["largest_difference_to_stored"]
        assert d["compared"] > 10 and not d["not_stored"] and d["by"] < 1e-9
    presence = out["models"]["occupancy"]["against_persistence"]["presence_brier"]
    assert presence["60"]["model"] == pytest.approx(before[0]["val_h60_presence_brier"])
    assert presence["mean"]["difference"] == pytest.approx(presence["mean"]["model"] - presence["mean"]["persistence"])
    assert presence["mean"]["low"] <= presence["mean"]["difference"] <= presence["mean"]["high"]
    final_run.run_models("validation", {"occupancy": occupancy})      # a rehearsal may be repeated


def test_the_test_period_is_used_once_and_gives_the_ordinary_numbers(env, folder):
    model, twin = (training.train(REQUEST)["model_id"] for _ in range(2))
    final_run.run_models("test", {"m": model})
    training.evaluate([twin], "test")
    first = {k: v for k, v in metrics(env, model).items() if k.startswith("test_")}
    assert first and first == {k: v for k, v in metrics(env, twin).items() if k.startswith("test_")}
    with pytest.raises(ApiError, match="already scored on test"):      # the registry refuses
        final_run.run_models("test", {"m": model})
    with pytest.raises(final_run.AlreadyUsed):                         # and the marker, for any other model
        final_run.run_models("test", {"m": training.train(REQUEST)["model_id"]})


def test_one_model_with_test_results_stops_all_before_the_marker(env, folder):
    used, fresh = (training.train(REQUEST)["model_id"] for _ in range(2))
    training.evaluate([used], "test")
    with pytest.raises(ApiError):
        final_run.run_models("test", {"a": fresh, "b": used})
    assert not folder.exists() and not [k for k in metrics(env, fresh) if k.startswith("test_")]


def test_a_sensor_silent_all_through_the_split_does_not_stop_the_run(env, folder, monkeypatch):
    """Columns come from the whole history: a zone without any data in the split would otherwise lack them."""
    model, start = training.train(REQUEST)["model_id"], []
    original = final_run.load_zones
    monkeypatch.setattr(final_run, "load_zones", lambda conn, b, zones, a, e, *r: start.append(a) or original(conn, b, zones, a, e, *r))
    final_run.run_models("validation", {"m": model})
    with db.connect() as conn:
        train = final_run.building_info(conn, "b-room").split["train"]["start"]
    assert start[0] < pd.Timestamp(train)


def test_a_crash_halfway_is_not_repeated(env, folder, monkeypatch):
    """The marker is there before the data are read, so whoever sees the crash has to ask."""
    read = []
    monkeypatch.setattr(cs, "load", lambda b, **k: read.append(b) or 1 / 0)
    with pytest.raises(ZeroDivisionError):
        final_run.run_energy("test")
    with pytest.raises(final_run.AlreadyUsed):
        final_run.run_energy("test")
    assert read == [cs.ROBOD]


@pytest.mark.parametrize("argv,split", [([], "validation"), (["--final-test"], "test")])
def test_only_the_switch_opens_the_test_period(monkeypatch, argv, split):
    asked = []
    monkeypatch.setattr(final_run, "run_models", lambda s: asked.append(s))
    monkeypatch.setattr(final_run, "run_energy", lambda s: asked.append(s))
    for what in ("models", "energy"):
        monkeypatch.setattr(sys, "argv", ["final_run", what, *argv])
        final_run.main()
    assert asked == [split, split]


def test_the_energy_study_reads_to_the_end_of_validation_unless_told(env, requested):  # noqa: F811
    cf.load("b-room")
    assert max(requested) == TEST_START
    cf.load("b-room", "test")
    assert max(requested) > TEST_START
    for f in (cf.load, cs.load, cs.forecasts):
        assert inspect.signature(f).parameters["until"].default == "validation"


def test_other_margins_than_the_frozen_ones_stop_the_run():
    """SolAce's margins were chosen on its training year in Phase 4; nothing may move them now."""
    names = ("ALWAYS_ON", "CURRENT", "S2_ARRIVALS", "S2_FULL")
    table = {(s, m): (10 + m, 0.0) for s in names for m in cs.MARGINS}      # everything matches at margin 0
    frame = runs(table).assign(mass="light", equipment="slow")
    with pytest.raises(RuntimeError, match="frozen"):
        final_run.frozen(cs.SOLACE, frame)
    final_run.frozen(cs.ROBOD, None)


def test_the_protocol_names_the_chosen_models():
    assert set(final_run.MODELS.values()) == {"050545f5-e809-4131-84c7-71967d8de879", "33af2550-5236-4b39-bf2d-cde61f86d499",
                                              "701dc31e-2373-47f9-b3af-dc88391c833b", "bbaea95e-9fc2-4eb4-b461-b82170c75f40"}
    assert [es.MAIN[b] for b in (cs.ROBOD, cs.SOLACE)] == [("medium", "fast"), ("light", "slow")] and final_run.MIN_GROUPS == 10

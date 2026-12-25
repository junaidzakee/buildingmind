"""The test period is closed (research doc, section 8): experiments train and score on validation.
Only `--final-test <model id>` scores on test, one named model, once."""

from __future__ import annotations

import sys
from datetime import datetime, timezone

import pandas as pd
import pytest

from bm_common import db
from occupancy import comfort_model, experiments, training
from tests.conftest import SPLIT

TEST_START = pd.Timestamp(SPLIT["test"]["start"])


def run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["experiments", *argv])
    experiments.main()


@pytest.fixture()
def requested(monkeypatch) -> list[pd.Timestamp]:
    """Every time bound sent to the database in a query on observations, whoever sends it."""
    seen: list[pd.Timestamp] = []
    real = db.connect

    class Spy:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, query, params=None, **kw):
            if "ts.observation" in str(query):
                seen.extend(pd.Timestamp(p) for p in params if isinstance(p, datetime))
            return self._conn.execute(query, params, **kw)

        def __getattr__(self, name):
            return getattr(self._conn, name)

    class Connect:
        def __init__(self, *a, **k):
            self._cm = real(*a, **k)

        def __enter__(self):
            return Spy(self._cm.__enter__())

        def __exit__(self, *exc):
            return self._cm.__exit__(*exc)

    monkeypatch.setattr(db, "connect", Connect)
    return seen


def newest(env, kind: str) -> dict:
    row = env.execute("""SELECT id::text, metrics FROM ml.model WHERE metrics ->> 'kind' = %s
                          ORDER BY created_at DESC LIMIT 1""", (kind,)).fetchone()
    return {"id": row[0], "metrics": row[1]}


def test_an_occupancy_experiment_never_asks_for_the_test_period(env, monkeypatch, requested):
    run(monkeypatch, "occupancy", "--building", "b-room", "--algorithms", "linear", "--feature-sets", "CALENDAR_LAGS",
        "--horizons", "60")
    assert requested and max(requested) <= TEST_START
    metrics = newest(env, "occupancy")["metrics"]
    assert "val_h60_presence_brier" in metrics and not [k for k in metrics if k.startswith("test_")]


def test_a_comfort_experiment_never_uses_the_test_buildings(env, monkeypatch):
    used: list[str] = []
    real = comfort_model.items_from
    monkeypatch.setattr(comfort_model, "items_from", lambda df: used.extend(df["split"].unique()) or real(df))
    run(monkeypatch, "comfort", "--algorithms", "linear")
    assert set(used) == {"train", "validation"}
    metrics = newest(env, "comfort_class")["metrics"]
    assert "val_model_macro_f1" in metrics and not [k for k in metrics if k.startswith("test_")]


@pytest.mark.parametrize("command,kind,metric", [("occupancy", "occupancy", "test_h60_presence_brier"),
                                                 ("comfort", "comfort_class", "test_model_macro_f1")])
def test_final_test_scores_one_named_model_once(env, monkeypatch, command, kind, metric):
    model = (training.train({"building_id": "b-room", "algorithm": "linear", "config": {"horizons": [60]}})
             if command == "occupancy" else comfort_model.train("linear"))["model_id"]
    count = "SELECT count(*) FROM ml.model"
    before = env.execute(count).fetchone()
    run(monkeypatch, command, "--final-test", model)
    assert env.execute(count).fetchone() == before   # nothing was trained
    assert metric in newest(env, kind)["metrics"] and newest(env, kind)["id"] == model
    with pytest.raises(SystemExit, match="already"):
        run(monkeypatch, command, "--final-test", model)


def test_final_test_takes_one_model_and_no_grid(monkeypatch):
    for argv in (["occupancy", "--final-test"], ["occupancy", "--final-test", "a", "b"],
                 ["occupancy", "--final-test", "a", "--algorithms", "linear"], ["occupancy"]):
        with pytest.raises(SystemExit):
            run(monkeypatch, *argv)


def test_two_trainings_within_one_second_do_not_collide(env, monkeypatch):
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 1, tzinfo=timezone.utc)

    monkeypatch.setattr(training, "datetime", Frozen)
    monkeypatch.setattr(comfort_model, "datetime", Frozen)
    request = {"building_id": "b-room", "algorithm": "linear", "config": {"horizons": [60]}}
    versions = [training.train(request)["version"] for _ in range(2)]
    versions += [comfort_model.train("linear")["version"] for _ in range(2)]
    assert len(set(versions)) == 4 and all(v.startswith("linear-20260101000000-") for v in versions)


def test_an_experiment_covers_the_count_methods_and_skips_what_is_refused(env, monkeypatch, caplog):
    count = "SELECT count(*) FROM ml.model"
    before = env.execute(count).fetchone()[0]
    with caplog.at_level("INFO"):
        run(monkeypatch, "occupancy", "--building", "b-room", "--algorithms", "linear", "gru", "--feature-sets",
            "CALENDAR_LAGS", "CALENDAR_HOLIDAYS", "--count-methods", "median", "poisson", "--horizons", "15", "60")
    # linear with two methods; a gru has neither method; no holidays are loaded and 30 days give no season
    assert env.execute(count).fetchone()[0] == before + 2
    assert "skipped" in caplog.text and "adds nothing here" in caplog.text
    assert "h=15" in caplog.text and "h=60" in caplog.text and "persistence" in caplog.text

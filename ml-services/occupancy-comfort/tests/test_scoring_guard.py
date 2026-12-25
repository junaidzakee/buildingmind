"""Scoring on the test period happens on request only, and once per model, whoever asks."""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from bm_common import jobs
from bm_common.jobs import JobContext, PermanentJobError
from bm_common.problems import ApiError
from occupancy import comfort_model, training, worker


def stored(env, model_id: str) -> dict:
    return env.execute("SELECT metrics FROM ml.model WHERE id = %s", (model_id,)).fetchone()[0]


@pytest.mark.parametrize("train,evaluate", [
    (lambda: training.train({"building_id": "b-room", "algorithm": "linear", "config": {"horizons": [60]}}),
     lambda m, split: training.evaluate([m], split)),
    (lambda: comfort_model.train("linear"), comfort_model.evaluate)])
def test_every_scorer_refuses_a_second_test_scoring(env, train, evaluate):
    model = train()["model_id"]
    evaluate(model, "test")
    first = stored(env, model)
    with pytest.raises(ApiError, match="already scored on test") as e:
        evaluate(model, "test")
    assert e.value.code == "CONFLICT" and stored(env, model) == first
    evaluate(model, "validation")          # validation may be repeated
    evaluate(model, "validation")


def test_validation_is_the_default_everywhere(env):
    from occupancy.main import app
    model = training.train({"building_id": "b-room", "algorithm": "linear", "config": {"horizons": [60]}})["model_id"]
    learned = comfort_model.train("linear")["model_id"]
    training.evaluate([model])
    comfort_model.evaluate(learned)
    worker.handle_evaluate(JobContext({"id": str(uuid.uuid4()), "job_type": "occupancy.evaluate", "payload": {"model_ids": [model]}}, "w"))
    assert TestClient(app).post("/v1/evaluate", json={"model_ids": [model]}).status_code == 202
    assert jobs.run_worker(worker.HANDLERS, once=True) == 1
    for m in (model, learned):
        assert not [k for k in stored(env, m) if k.startswith("test_")]


def test_the_api_and_the_worker_refuse_before_any_model_is_scored(env):
    from occupancy.main import app
    request = {"building_id": "b-room", "algorithm": "linear", "config": {"horizons": [60]}}
    fresh, used = training.train(request)["model_id"], training.train(request)["model_id"]
    training.evaluate([used], "test")
    payload = {"model_ids": [fresh, used], "split": "test"}
    assert TestClient(app).post("/v1/evaluate", json=payload).status_code == 409
    with pytest.raises(PermanentJobError, match="already"):
        worker.handle_evaluate(JobContext({"id": str(uuid.uuid4()), "job_type": "occupancy.evaluate", "payload": payload}, "w"))
    assert not [k for k in stored(env, fresh) if k.startswith("test_")]

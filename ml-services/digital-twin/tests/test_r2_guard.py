"""Default-deny for the research protocol m2.2 (research doc 13.10): with RESEARCH_TRAINING_APPROVED empty,
no m2.2 training or evaluation is queued, run or registered, by the API, the worker, a direct call or the
CLI, and no test scoring is used up. m2 and m2.1 are unaffected. Approval is exercised only through a
test-only patch of the allow-list."""

from __future__ import annotations

import sys

import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from bm_common.problems import ApiError
from twin import EVALUATE_JOB, TRAIN_JOB
from twin import control_training as ct


def _config(base_id: str | None = None, **extra) -> dict:
    return {"protocol": "m2.2", "mode_source": "meter", "base_control_model_id": base_id or "unknown", **extra}


def _state(env):
    """Jobs, model rows (with a hash of each) and artefact files: everything a training could create."""
    from bm_common.settings import get_settings
    root = get_settings().artefact_root
    return (env.execute("SELECT count(*) FROM ops.job").fetchone()[0],
            env.execute("SELECT id, md5(m::text) FROM ml.model m ORDER BY id").fetchall(),
            sorted(str(p) for p in root.rglob("*") if p.is_file()) if root.exists() else [])


@pytest.fixture()
def client(env):
    from twin.main import app
    return TestClient(app)


@pytest.fixture()
def m22_row(env, control_m21_trained):
    """An m2.2 control model row (a copy of the m2.1 row relabelled m2.2, READY, never test-scored), so the
    evaluation guard is what refuses it. Removed afterwards."""
    mid = env.execute("""
        INSERT INTO ml.model SELECT (jsonb_populate_record(NULL::ml.model, to_jsonb(m) || jsonb_build_object(
            'id', gen_random_uuid(), 'version', m.version || '-m22-guard', 'status', 'READY',
            'metrics', (m.metrics - 'test_scored_at') || %s))).* FROM ml.model m WHERE id = %s RETURNING id::text""",
        (Jsonb({"protocol": "m2.2", "mode_source": "meter"}), control_m21_trained["model_id"])).fetchone()[0]
    yield mid
    env.execute("DELETE FROM ops.job WHERE payload::text LIKE %s", (f"%{mid}%",))
    env.execute("DELETE FROM ml.model WHERE id = %s", (mid,))


def _forbidden(exc: pytest.ExceptionInfo) -> None:
    assert exc.value.code == "FORBIDDEN" and exc.value.status == 403 and "not approved" in exc.value.detail


# ---------------------------------------------------------------- policy

def test_no_research_protocol_is_approved_by_default():
    assert isinstance(ct.RESEARCH_TRAINING_APPROVED, frozenset) and not ct.RESEARCH_TRAINING_APPROVED
    assert "m2.2" in ct.RESEARCH_PROTOCOLS and not {"m2", "m2.1"} & set(ct.RESEARCH_PROTOCOLS)


# ---------------------------------------------------------------- training: API

@pytest.mark.parametrize("config", [
    _config(),                                                     # complete request
    {"protocol": "m2.2"},                                          # missing base model and mode source
    _config(structures=["nonsense"], lr=1),                        # other invalid fields
    _config(mode_source="other"),
])
def test_api_refuses_unapproved_m22_training_before_queueing(client, env, control_m21_trained, config):
    before = _state(env)
    r = client.post("/v1/models/train", json={"dataset_id": "twinsyn", "building_id": "b-twin", "algorithm": "pi",
                                              "config": config})
    assert r.status_code == 403 and r.headers["content-type"].startswith("application/problem+json")
    assert r.json()["code"] == "FORBIDDEN"
    assert _state(env) == before                                   # no job, no model row, no artefact


@pytest.mark.parametrize("protocol", ["M2.2", "m2.2 ", "m2.3", ["m2.2"]])
def test_api_lookalike_protocols_are_invalid_not_queued(client, env, protocol):
    before = _state(env)
    r = client.post("/v1/models/train", json={"dataset_id": "twinsyn", "building_id": "b-twin", "algorithm": "pi",
                                              "config": {"protocol": protocol}})
    assert r.status_code == 400 and r.json()["code"] == "VALIDATION_FAILED"
    assert _state(env) == before


@pytest.mark.parametrize("protocol", ["m2", "m2.1", None])
def test_api_m2_and_m21_training_still_queue(client, env, trained, protocol):
    config = {"thermal_model_id": trained["model_id"]} | ({"protocol": protocol} if protocol else {})
    jobs = _state(env)[0]
    r = client.post("/v1/models/train", json={"dataset_id": "twinsyn", "building_id": "b-twin", "algorithm": "pi",
                                              "config": config})
    assert r.status_code == 202
    assert _state(env)[0] == jobs + 1
    env.execute("DELETE FROM ops.job WHERE id = %s", (r.json()["job_id"],))     # never run


def test_api_queues_m22_only_with_test_only_approval(client, env, control_m21_trained, monkeypatch):
    monkeypatch.setattr(ct, "RESEARCH_TRAINING_APPROVED", frozenset({"m2.2"}))
    r = client.post("/v1/models/train", json={"dataset_id": "twinsyn", "building_id": "b-twin", "algorithm": "pi",
                                              "config": _config(control_m21_trained["model_id"])})
    assert r.status_code == 202
    env.execute("DELETE FROM ops.job WHERE id = %s", (r.json()["job_id"],))     # never run


# ---------------------------------------------------------------- training: direct calls, worker, CLI

def test_spec_refuses_unapproved_m22():
    with pytest.raises(ApiError) as exc:
        ct.spec({"building_id": "b-twin", "algorithm": "pi", "config": _config()})
    _forbidden(exc)


def test_train_m22_refuses_a_direct_call_before_touching_anything(env, control_m21_trained, monkeypatch):
    def no_db(*a, **k):
        raise AssertionError("the database was opened before the approval check")
    before = _state(env)
    monkeypatch.setattr(ct.db, "connect", no_db)
    s = {"building_id": "b-twin", "algorithm": "pi", "structures": ["p"], "thermal_model_id": None,
         "protocol": "m2.2", "base_control_model_id": control_m21_trained["model_id"], "mode_source": "meter"}
    with pytest.raises(ApiError) as exc:
        ct.train_m22(s, None, lambda f, m: None)
    _forbidden(exc)
    monkeypatch.undo()
    assert _state(env) == before


@pytest.mark.parametrize("payload", [
    {"building_id": "b-twin", "algorithm": "pi", "config": _config()},
    {"building_id": "b-twin", "algorithm": "pi", "config": {"protocol": "m2.2"}},
])
def test_worker_refuses_a_stale_or_hand_made_m22_job(env, control_m21_trained, payload):
    from bm_common.jobs import JobContext, PermanentJobError
    from twin import worker
    payload = {**payload, "config": {**payload["config"], **({"base_control_model_id": control_m21_trained["model_id"]}
                                                             if "mode_source" in payload["config"] else {})}}
    job = env.execute("INSERT INTO ops.job (id, job_type, payload, created_by) VALUES (gen_random_uuid(), %s, %s, "
                      "'test') RETURNING *", (TRAIN_JOB, Jsonb(payload))).fetchone()
    job = dict(zip([c.name for c in env.execute("SELECT * FROM ops.job LIMIT 0").description], job))
    before = _state(env)
    with pytest.raises(PermanentJobError) as exc:
        worker.handle_train(JobContext(job, "test-worker"))
    assert exc.value.code == "FORBIDDEN"
    assert _state(env) == before
    env.execute("DELETE FROM ops.job WHERE id = %s", (job["id"],))


def test_cli_r2_train_fails_safely_without_approval(env, control_m21_trained, monkeypatch):
    from twin import experiments
    before = _state(env)
    monkeypatch.setattr(sys, "argv", ["experiments", "r2-train", "--building", "b-twin",
                                      "--control", control_m21_trained["model_id"]])
    with pytest.raises(SystemExit) as exc:
        experiments.main()
    assert str(exc.value).startswith("FORBIDDEN:")
    assert _state(env) == before


# ---------------------------------------------------------------- evaluation and test scoring

@pytest.mark.parametrize("split", ["test", "validation"])
def test_api_refuses_to_queue_evaluation_of_an_unapproved_m22_model(client, env, m22_row, split):
    before = _state(env)
    r = client.post("/v1/evaluate", json={"model_ids": [m22_row], "split": split})
    assert r.status_code == 403 and r.json()["code"] == "FORBIDDEN"
    assert _state(env) == before


def test_direct_evaluation_refuses_and_keeps_the_test_allowance(env, m22_row):
    from twin import training
    for split in ("test", "validation"):
        with pytest.raises(ApiError) as exc:
            training.evaluate([m22_row], split)
        _forbidden(exc)
    row = env.execute("SELECT status, metrics FROM ml.model WHERE id = %s", (m22_row,)).fetchone()
    assert row[0] == "READY" and not any(k.endswith("_scored_at") for k in row[1])


def test_evaluation_refuses_before_reaching_the_scorer(env, m22_row, monkeypatch):
    from twin import training
    def scorer(*a, **k):
        raise AssertionError("the scorer was reached")
    monkeypatch.setattr(ct, "evaluate_locked", scorer)
    with pytest.raises(ApiError) as exc:
        training.evaluate([m22_row], "test")
    _forbidden(exc)


def test_scorer_refuses_on_its_own(env, m22_row):
    from bm_common import db, registry
    with db.connect() as conn:
        row = registry.get(conn, "digital-twin", m22_row)
        with pytest.raises(ApiError) as exc:
            ct.evaluate_locked(conn, row, "test")
    _forbidden(exc)


def test_worker_refuses_a_stale_m22_evaluation_job(env, m22_row):
    from bm_common.jobs import JobContext, PermanentJobError
    from twin import worker
    job = env.execute("INSERT INTO ops.job (id, job_type, payload, created_by) VALUES (gen_random_uuid(), %s, %s, "
                      "'test') RETURNING *", (EVALUATE_JOB, Jsonb({"model_ids": [m22_row], "split": "test"}))).fetchone()
    job = dict(zip([c.name for c in env.execute("SELECT * FROM ops.job LIMIT 0").description], job))
    with pytest.raises(PermanentJobError) as exc:
        worker.handle_evaluate(JobContext(job, "test-worker"))
    assert exc.value.code == "FORBIDDEN"
    metrics = env.execute("SELECT metrics FROM ml.model WHERE id = %s", (m22_row,)).fetchone()[0]
    assert "test_scored_at" not in metrics


def test_cli_r2_test_fails_safely_without_approval(env, m22_row, monkeypatch):
    from twin import experiments
    monkeypatch.setattr(sys, "argv", ["experiments", "r2-test", "--building", "b-twin", "--model", m22_row])
    with pytest.raises(SystemExit) as exc:
        experiments.main()
    assert str(exc.value).startswith("FORBIDDEN:")
    assert "test_scored_at" not in env.execute("SELECT metrics FROM ml.model WHERE id = %s", (m22_row,)).fetchone()[0]


def test_m21_evaluation_is_not_affected(client, env, control_m21_trained):
    from bm_common import db, registry
    from twin import training
    with db.connect() as conn:
        training.check_evaluable(registry.get(conn, "digital-twin", control_m21_trained["model_id"]))
    r = client.post("/v1/evaluate", json={"model_ids": [control_m21_trained["model_id"]], "split": "validation"})
    assert r.status_code == 202
    env.execute("DELETE FROM ops.job WHERE id = %s", (r.json()["job_id"],))     # never run

"""Starts, pauses, resumes and finishes live cycles.

A cycle runs in a background thread. LangGraph keeps its state in PostgreSQL (schema agent_graph), so a cycle that waits
for an operator survives a restart. agent_graph.cycle holds the answer of GET /v1/cycles/{id}; the backend gets a copy at
every change of status.
"""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from agentic.tools.llm import Llm
from agentic.tools.services import Tools
from agentic.workflows.cycle import CycleGraph
from agentic.workflows.scopes import scope_of
from agentic.workflows.state import now_iso
from bm_common import db
from bm_common.problems import ApiError
from bm_common.settings import get_settings

log = logging.getLogger("bm.agent")
STALE_AFTER = "10 minutes"              # a cycle takes seconds; one silent for longer lost its process
MAX_ATTEMPTS = 3
BUSY = ("RUNNING", "ACTING", "EVALUATING")


def _pool() -> ConnectionPool:
    s = get_settings()
    return ConnectionPool(min_size=1, max_size=8, open=True, kwargs={
        "host": s.db_host, "port": s.db_port, "user": s.db_user, "password": s.db_password, "dbname": s.db_name,
        "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "options": "-c search_path=agent_graph"})


class Runner:
    def __init__(self, tools: Tools | None = None, llm: Llm | None = None):
        self.tools = tools or Tools()
        self._pool = _pool()
        saver = PostgresSaver(self._pool)
        saver.setup()
        self.graph = CycleGraph(self.tools, llm, saver).graph
        self._threads = ThreadPoolExecutor(max_workers=4, thread_name_prefix="cycle")
        self._stop = threading.Event()

    def close(self) -> None:
        self._stop.set()
        self._threads.shutdown(wait=True)
        self._pool.close()

    # ------------------------------------------------------------ requests
    def start(self, request: dict[str, Any], key: str | None = None) -> dict[str, Any]:
        cycle_id = str(uuid.uuid4())
        state = {"cycle_id": cycle_id, "request": request, "mode": "LIVE", "started_at": now_iso(), "status": "RUNNING", "steps": []}
        with db.connect() as conn:
            if key and (old := conn.execute("SELECT id::text AS cycle_id, status FROM agent_graph.cycle WHERE idempotency_key = %s", (key,)).fetchone()):
                return old
            try:
                conn.execute("INSERT INTO agent_graph.cycle (id, building_id, status, record, idempotency_key) VALUES (%s, %s, 'RUNNING', %s, %s)",
                             (cycle_id, request["building_id"], Jsonb(record(state)), key))
            except psycopg.errors.UniqueViolation:
                raise ApiError("CONFLICT", f"A cycle of building '{request['building_id']}' is already running") from None
        self._threads.submit(self._run, cycle_id, state)
        return {"cycle_id": cycle_id, "status": "RUNNING"}

    def get(self, cycle_id: str) -> dict[str, Any]:
        try:
            key = str(uuid.UUID(cycle_id))
        except ValueError:
            key = None
        with db.connect() as conn:
            row = key and conn.execute("SELECT record FROM agent_graph.cycle WHERE id = %s", (key,)).fetchone()
        if not row:
            raise ApiError("NOT_FOUND", f"Cycle '{cycle_id}' not found")
        return row["record"]

    def resume(self, cycle_id: str, answer: dict[str, Any]) -> dict[str, Any]:
        found = self.get(cycle_id)
        if (found.get("recommendation") or {}).get("id") != answer["recommendation_id"]:
            raise ApiError("CONFLICT", "The recommendation does not belong to this cycle")
        with db.connect() as conn:      # one answer only, however many arrive
            taken = conn.execute("""UPDATE agent_graph.cycle SET status = 'ACTING', answer = %s, record = record || '{"status": "ACTING"}', updated_at = now()
                                    WHERE id = %s AND status = 'AWAITING_APPROVAL'""", (Jsonb(answer), cycle_id)).rowcount
        if not taken:
            raise ApiError("CONFLICT", f"The cycle is not waiting for approval (status {self.get(cycle_id)['status']})")
        self._threads.submit(self._run, cycle_id, Command(resume=answer))
        return {"cycle_id": cycle_id, "status": "ACTING"}

    # ------------------------------------------------------------ running
    def _run(self, cycle_id: str, payload: Any) -> None:
        config = {"configurable": {"thread_id": cycle_id}}
        try:
            if isinstance(payload, dict):
                self._tell_backend(record(payload))
            self.graph.invoke(payload, config)
            snapshot = self.graph.get_state(config)
            state, waits = dict(snapshot.values), [i.value for i in snapshot.interrupts]
            waiting = waits[0] if waits else {}
            if waiting.get("waiting_for") == "APPROVAL":
                state["status"] = "AWAITING_APPROVAL"
            self._save(cycle_id, record(state, finished=not waits), waiting.get("resume_after"))
        except Exception as exc:  # noqa: BLE001 - recorded on the cycle
            log.exception("cycle %s failed", cycle_id)
            try:
                failed = {**self.get(cycle_id), "status": "FAILED", "finished_at": now_iso(), "no_action_reason": f"internal error ({type(exc).__name__})"}
                self._save(cycle_id, failed, None)
            except Exception:  # noqa: BLE001 - e.g. database gone: the poller takes the cycle over later
                log.exception("cycle %s: its failure could not be stored", cycle_id)

    def _save(self, cycle_id: str, rec: dict[str, Any], resume_after: str | None) -> None:
        with db.connect() as conn:
            conn.execute("UPDATE agent_graph.cycle SET status = %s, record = %s, resume_after = %s, answer = NULL, updated_at = now() WHERE id = %s",
                         (rec["status"], Jsonb(rec), resume_after, cycle_id))
        self._tell_backend(rec)

    def _tell_backend(self, rec: dict[str, Any]) -> None:
        try:
            self.tools.store_cycle(rec)
        except ApiError as exc:
            log.warning("cycle %s: the backend did not store it: %s", rec["cycle_id"], exc.detail)

    # ------------------------------------------------------------ poller
    def poll(self) -> int:
        """Continues cycles whose waiting time is over or whose process died. Returns how many."""
        with db.connect() as conn:
            due = conn.execute(f"""
                UPDATE agent_graph.cycle SET updated_at = now(), resume_after = NULL,
                       attempts = attempts + CASE WHEN resume_after IS NULL THEN 1 ELSE 0 END
                 WHERE id IN (SELECT id FROM agent_graph.cycle
                               WHERE resume_after <= now()
                                  OR (resume_after IS NULL AND status = ANY(%s) AND updated_at < now() - interval '{STALE_AFTER}')
                               FOR UPDATE SKIP LOCKED)
                RETURNING id::text AS id, attempts, answer""", (list(BUSY),)).fetchall()
        for row in due:
            if row["attempts"] > MAX_ATTEMPTS:
                self._save(row["id"], {**self.get(row["id"]), "status": "FAILED", "finished_at": now_iso(),
                                       "no_action_reason": "the cycle was interrupted too often"}, None)
                continue
            self._threads.submit(self._continue, row["id"], row["answer"])
        return len(due)

    def _continue(self, cycle_id: str, answer: dict[str, Any] | None = None) -> None:
        """Goes on from the last checkpoint. A cycle that waits for an operator goes on waiting."""
        snapshot = self.graph.get_state({"configurable": {"thread_id": cycle_id}})
        waits = [i.value.get("waiting_for") for i in snapshot.interrupts]
        if not snapshot.values:         # died before its first step
            old = self.get(cycle_id)
            self._save(cycle_id, {**old, "status": "FAILED", "finished_at": now_iso(), "no_action_reason": "the cycle was interrupted before it began"}, None)
        elif "APPROVAL" in waits and answer is None:
            self._save(cycle_id, record({**snapshot.values, "status": "AWAITING_APPROVAL"}, finished=False), None)
        else:
            self._run(cycle_id, Command(resume=answer or True) if waits else None)

    def poll_forever(self, seconds: float = 30.0) -> None:
        while not self._stop.wait(seconds):
            try:
                self.poll()
            except Exception:  # noqa: BLE001 - tried again at the next round
                log.exception("poll failed")


def record(state: dict[str, Any], finished: bool = False) -> dict[str, Any]:
    """The contract's Cycle (with its trigger) from a graph state."""

    request, decided = state["request"], state.get("decided_at")
    ms = None if decided is None else round((datetime.fromisoformat(decided) - datetime.fromisoformat(state["started_at"])).total_seconds() * 1000)
    fell_back = state.get("fallback_reason")
    status = state["status"]
    recommendation = state.get("recommendation")
    return {"cycle_id": state["cycle_id"], "building_id": request["building_id"], "status": "FELL_BACK" if fell_back and status == "COMPLETED" else status,
            "policy": request["policy"], "autonomy_mode": request["autonomy_mode"], "weights": request["weights"], "scope": scope_of(request),
            "trigger": {"type": request["trigger"]["type"], "ref": request["trigger"].get("ref")},
            "started_at": state["started_at"], "finished_at": now_iso() if finished else None, "response_time_ms": ms,
            "simulation_time": state.get("at"), "steps": state.get("steps", []),
            "recommendation": recommendation if recommendation and recommendation.get("id") else None,
            "outcome": state.get("outcome"), "no_action_reason": state.get("no_action_reason"), "fallback_reason": fell_back}

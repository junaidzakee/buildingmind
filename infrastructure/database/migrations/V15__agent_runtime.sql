-- BuildingMind V15: what the agentic-ai service needs at run time.

-- LangGraph's PostgreSQL checkpointer creates its own tables, in the agent's own schema only.
GRANT CREATE ON SCHEMA agent_graph TO bm_r_agent;
-- Experiments run as jobs of the agent's worker.
GRANT INSERT ON ops.job TO bm_r_agent;

-- The moment in the building's data a cycle decided about (replay), and the weights it used.
ALTER TABLE agent.decision_cycle ADD COLUMN simulation_time timestamptz, ADD COLUMN weights jsonb;
CREATE INDEX recommendation_cycle_idx ON agent.recommendation (cycle_id);
CREATE INDEX recommendation_open_idx ON agent.recommendation (expires_at) WHERE status = 'PENDING';

-- The agent's own list of cycles: the answer of GET /v1/cycles/{id}, and what is waiting to be continued.
CREATE TABLE agent_graph.cycle (
  id              uuid PRIMARY KEY,
  building_id     text NOT NULL,
  status          text NOT NULL,
  record          jsonb NOT NULL,
  idempotency_key text UNIQUE,
  answer          jsonb,                            -- the operator's decision, kept until the cycle has used it
  resume_after    timestamptz,                      -- a live action's end: evaluate then
  attempts        integer NOT NULL DEFAULT 1,
  created_at      timestamptz NOT NULL DEFAULT now(),
  updated_at      timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX cycle_one_running_idx ON agent_graph.cycle (building_id) WHERE status = 'RUNNING';

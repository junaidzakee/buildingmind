-- BuildingMind V1: group roles and schemas.
-- Group roles are NOLOGIN; each service's login user is granted its group role
-- (bm_backend is created by the postgres init script; others in later steps).
-- See docs/architecture/ARCHITECTURE.md section 8.

DO $$
DECLARE
  r text;
BEGIN
  FOREACH r IN ARRAY ARRAY[
    'bm_r_backend', 'bm_r_ingestion', 'bm_r_forecasting', 'bm_r_occupancy',
    'bm_r_anomaly', 'bm_r_twin', 'bm_r_optimization', 'bm_r_agent'
  ] LOOP
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r) THEN
      EXECUTE format('CREATE ROLE %I NOLOGIN', r);
    END IF;
  END LOOP;

  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'bm_backend') THEN
    GRANT bm_r_backend TO bm_backend;
  END IF;
END
$$;

CREATE SCHEMA IF NOT EXISTS core;        -- canonical topology and dataset registry (backend)
CREATE SCHEMA IF NOT EXISTS ts;          -- canonical observations (data-ingestion)
CREATE SCHEMA IF NOT EXISTS ctx;         -- tariffs, carbon intensity, holidays (backend)
CREATE SCHEMA IF NOT EXISTS ml;          -- model registry, training runs, forecasts
CREATE SCHEMA IF NOT EXISTS occ;         -- occupancy and comfort (S2)
CREATE SCHEMA IF NOT EXISTS anom;        -- anomaly events (S3)
CREATE SCHEMA IF NOT EXISTS twin;        -- digital twin models and scenarios (S4)
CREATE SCHEMA IF NOT EXISTS opt;         -- optimisation runs
CREATE SCHEMA IF NOT EXISTS agent;       -- decision cycles, recommendations, actions (backend)
CREATE SCHEMA IF NOT EXISTS agent_graph; -- LangGraph checkpoints (agentic-ai)
CREATE SCHEMA IF NOT EXISTS exp;         -- experiments (backend)
CREATE SCHEMA IF NOT EXISTS ops;         -- jobs and outbox (backend)
CREATE SCHEMA IF NOT EXISTS iam;         -- user mirror of Keycloak subjects (backend)
CREATE SCHEMA IF NOT EXISTS audit;       -- append-only audit log (backend)

-- Shared trigger function for updated_at columns.
CREATE OR REPLACE FUNCTION core.touch_updated_at() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  NEW.updated_at := now();
  RETURN NEW;
END
$$;

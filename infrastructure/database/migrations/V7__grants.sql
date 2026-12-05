-- BuildingMind V7: least-privilege grants per group role (ARCHITECTURE section 8).
-- Every role reads the shared canonical schemas core, ts and ctx.
-- Each role writes only its own schema(s). audit is INSERT + SELECT only.

DO $$
DECLARE
  r text;
BEGIN
  FOREACH r IN ARRAY ARRAY[
    'bm_r_backend', 'bm_r_ingestion', 'bm_r_forecasting', 'bm_r_occupancy',
    'bm_r_anomaly', 'bm_r_twin', 'bm_r_optimization', 'bm_r_agent'
  ] LOOP
    EXECUTE format('GRANT USAGE ON SCHEMA core, ts, ctx TO %I', r);
    EXECUTE format('GRANT SELECT ON ALL TABLES IN SCHEMA core, ts, ctx TO %I', r);
    EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA core, ts, ctx GRANT SELECT ON TABLES TO %I', r);
  END LOOP;
END
$$;

-- Helper: give a role full DML on a schema (current and future tables).
CREATE OR REPLACE FUNCTION pg_temp.grant_write(p_role text, p_schema text) RETURNS void
LANGUAGE plpgsql AS $$
BEGIN
  EXECUTE format('GRANT USAGE ON SCHEMA %I TO %I', p_schema, p_role);
  EXECUTE format('GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA %I TO %I', p_schema, p_role);
  EXECUTE format('GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA %I TO %I', p_schema, p_role);
  EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA %I GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO %I', p_schema, p_role);
  EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA %I GRANT USAGE, SELECT ON SEQUENCES TO %I', p_schema, p_role);
END
$$;

CREATE OR REPLACE FUNCTION pg_temp.grant_read(p_role text, p_schema text) RETURNS void
LANGUAGE plpgsql AS $$
BEGIN
  EXECUTE format('GRANT USAGE ON SCHEMA %I TO %I', p_schema, p_role);
  EXECUTE format('GRANT SELECT ON ALL TABLES IN SCHEMA %I TO %I', p_schema, p_role);
  EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA %I GRANT SELECT ON TABLES TO %I', p_schema, p_role);
END
$$;

-- Backend: system of record for operational state.
SELECT pg_temp.grant_write('bm_r_backend', s) FROM unnest(ARRAY['core', 'ctx', 'agent', 'exp', 'ops', 'iam']) AS s;
SELECT pg_temp.grant_read('bm_r_backend', s) FROM unnest(ARRAY['ml', 'occ', 'anom', 'twin', 'opt']) AS s;

-- Data ingestion: writes observations; topology rows for datasets it ingests; claims jobs.
SELECT pg_temp.grant_write('bm_r_ingestion', 'ts');
GRANT INSERT, UPDATE ON core.building, core.building_dataset, core.zone, core.equipment, core.point, core.dataset_capability TO bm_r_ingestion;
GRANT UPDATE (status, time_start, time_end) ON core.dataset TO bm_r_ingestion;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA core TO bm_r_ingestion;
GRANT INSERT ON occ.comfort_survey TO bm_r_ingestion;
GRANT USAGE ON SCHEMA occ TO bm_r_ingestion;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA occ TO bm_r_ingestion;

-- ML modules: own schema; model registry rows in ml.
SELECT pg_temp.grant_write('bm_r_forecasting', 'ml');
SELECT pg_temp.grant_write('bm_r_occupancy', 'occ');
SELECT pg_temp.grant_write('bm_r_anomaly', 'anom');
SELECT pg_temp.grant_write('bm_r_twin', 'twin');
SELECT pg_temp.grant_write('bm_r_optimization', 'opt');
DO $$
DECLARE
  r text;
BEGIN
  FOREACH r IN ARRAY ARRAY['bm_r_occupancy', 'bm_r_anomaly', 'bm_r_twin'] LOOP
    EXECUTE format('GRANT USAGE ON SCHEMA ml TO %I', r);
    EXECUTE format('GRANT SELECT, INSERT, UPDATE ON ml.model, ml.training_run TO %I', r);
  END LOOP;
END
$$;
SELECT pg_temp.grant_read('bm_r_twin', 'occ');
SELECT pg_temp.grant_read('bm_r_optimization', 'twin');
SELECT pg_temp.grant_read('bm_r_agent', s) FROM unnest(ARRAY['agent', 'anom', 'twin', 'opt', 'ml', 'occ']) AS s;
SELECT pg_temp.grant_write('bm_r_agent', 'agent_graph');

-- Job queue: every worker role may claim and update jobs.
DO $$
DECLARE
  r text;
BEGIN
  FOREACH r IN ARRAY ARRAY['bm_r_ingestion', 'bm_r_forecasting', 'bm_r_occupancy', 'bm_r_anomaly', 'bm_r_twin', 'bm_r_optimization', 'bm_r_agent'] LOOP
    EXECUTE format('GRANT USAGE ON SCHEMA ops TO %I', r);
    EXECUTE format('GRANT SELECT, UPDATE ON ops.job TO %I', r);
    EXECUTE format('GRANT INSERT ON ops.outbox TO %I', r);
    EXECUTE format('GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA ops TO %I', r);
  END LOOP;
END
$$;

-- Audit: append-only for everyone.
GRANT USAGE ON SCHEMA audit TO bm_r_backend, bm_r_agent;
GRANT SELECT, INSERT ON audit.audit_log TO bm_r_backend;
GRANT INSERT ON audit.audit_log TO bm_r_agent;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA audit TO bm_r_backend, bm_r_agent;

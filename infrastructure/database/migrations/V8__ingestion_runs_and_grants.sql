-- BuildingMind V8: labelled simulation runs and the remaining data-ingestion grants.

-- Labelled runs (e.g. LBNL fault-detection data): too large for ts.observation, so each
-- run is stored as a Parquet file (canonical point types as columns, SI units, UTC)
-- and registered here.
CREATE TABLE core.dataset_run (
  dataset_id   text NOT NULL REFERENCES core.dataset(id) ON DELETE CASCADE,
  run_id       text NOT NULL,
  label        text NOT NULL,              -- e.g. 'fault_free', 'valve_stuck_cooling'
  severity     text,                       -- e.g. '50', 'minor', '+2C'
  fault_free   boolean NOT NULL,
  file_uri     text NOT NULL,              -- relative to the artefact root
  rows         integer NOT NULL CHECK (rows >= 0),
  time_start   timestamptz,
  time_end     timestamptz,
  columns      text[] NOT NULL,
  PRIMARY KEY (dataset_id, run_id)
);

GRANT SELECT ON core.dataset_run TO bm_r_backend, bm_r_forecasting, bm_r_occupancy, bm_r_anomaly,
  bm_r_twin, bm_r_optimization, bm_r_agent;
GRANT SELECT, INSERT, UPDATE, DELETE ON core.dataset_run TO bm_r_ingestion;

-- Re-ingesting a dataset replaces its capabilities and survey rows and removes points its mapping dropped.
GRANT DELETE ON core.dataset_capability TO bm_r_ingestion;
GRANT DELETE ON core.point TO bm_r_ingestion;
GRANT SELECT, DELETE ON occ.comfort_survey TO bm_r_ingestion;

-- Reference data loaded by ingestion: holidays, carbon intensity, tariffs.
GRANT USAGE ON SCHEMA ctx TO bm_r_ingestion;
GRANT SELECT, INSERT, UPDATE, DELETE ON ctx.holiday, ctx.carbon_intensity, ctx.tariff TO bm_r_ingestion;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA ctx TO bm_r_ingestion;

-- Ingestion reads its job's mapping; its POST /v1/ingestions endpoint queues jobs.
GRANT SELECT ON core.dataset_mapping TO bm_r_ingestion;
GRANT INSERT ON ops.job TO bm_r_ingestion;

-- Service logins created after V1 ran: attach them to their group roles if present.
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'bm_ingestion') THEN
    GRANT bm_r_ingestion TO bm_ingestion;
  END IF;
END
$$;

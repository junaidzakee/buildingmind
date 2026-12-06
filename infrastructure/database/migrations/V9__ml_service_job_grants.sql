-- BuildingMind V9: ML services queue their own training/evaluation jobs and attach logins.

GRANT INSERT ON ops.job TO bm_r_forecasting, bm_r_occupancy, bm_r_anomaly, bm_r_twin, bm_r_optimization;

-- Module services read the dataset registry (splits live in the mapping) and run metadata.
GRANT SELECT ON core.dataset_mapping, core.dataset_run TO bm_r_forecasting, bm_r_occupancy, bm_r_anomaly,
  bm_r_twin, bm_r_optimization;

DO $$
DECLARE
  pair text[];
BEGIN
  FOREACH pair SLICE 1 IN ARRAY ARRAY[
    ['bm_forecasting', 'bm_r_forecasting'], ['bm_occupancy', 'bm_r_occupancy'], ['bm_anomaly', 'bm_r_anomaly'],
    ['bm_twin', 'bm_r_twin'], ['bm_optimization', 'bm_r_optimization'], ['bm_agent', 'bm_r_agent']
  ] LOOP
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = pair[1]) THEN
      EXECUTE format('GRANT %I TO %I', pair[2], pair[1]);
    END IF;
  END LOOP;
END
$$;

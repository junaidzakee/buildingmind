-- S1: one ACTIVE forecasting model per building AND target (V5 allowed one per module and building).
-- A building can then serve, for example, total and HVAC power forecasts at the same time.
-- Every other module keeps exactly the V5 rule.
DROP INDEX ml.model_one_active_idx;
CREATE UNIQUE INDEX model_one_active_idx ON ml.model (module, building_id)
  WHERE status = 'ACTIVE' AND module <> 'forecasting';
CREATE UNIQUE INDEX model_one_active_forecasting_target_idx ON ml.model (building_id, (metrics ->> 'target'))
  WHERE status = 'ACTIVE' AND module = 'forecasting';
-- An ACTIVE forecasting model must name its target, or the index above would not constrain it.
ALTER TABLE ml.model
  ADD CONSTRAINT model_active_forecasting_target_ck
  CHECK (module <> 'forecasting' OR status <> 'ACTIVE' OR metrics ->> 'target' IS NOT NULL);

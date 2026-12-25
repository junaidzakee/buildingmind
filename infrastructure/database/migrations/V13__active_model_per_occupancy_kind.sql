-- S2: one ACTIVE occupancy-comfort model per building AND kind (metrics ->> 'kind'), as V12 did for
-- forecasting targets. A building can then serve an occupancy model and a comfort-forecast model.
-- Every other module keeps exactly its rule from V5 and V12.
DROP INDEX ml.model_one_active_idx;
CREATE UNIQUE INDEX model_one_active_idx ON ml.model (module, building_id)
  WHERE status = 'ACTIVE' AND module NOT IN ('forecasting', 'occupancy-comfort');
CREATE UNIQUE INDEX model_one_active_occupancy_kind_idx ON ml.model (building_id, (metrics ->> 'kind'))
  WHERE status = 'ACTIVE' AND module = 'occupancy-comfort';
-- An ACTIVE S2 model must name its kind, or the index above would not constrain it.
ALTER TABLE ml.model
  ADD CONSTRAINT model_active_occupancy_kind_ck
  CHECK (module <> 'occupancy-comfort' OR status <> 'ACTIVE' OR metrics ->> 'kind' IS NOT NULL);

-- The complete answer of a stored scenario (contracts/openapi/digital-twin.v1.yaml ScenarioResult: zones, comfort,
-- notes, assumptions, provenance), so GET /v1/twin/scenarios/{id} returns exactly what the caller got.
-- Trajectories are not in it; they are files under trajectory_uri. Null only for rows written before this column.
ALTER TABLE twin.scenario_result ADD COLUMN response jsonb;

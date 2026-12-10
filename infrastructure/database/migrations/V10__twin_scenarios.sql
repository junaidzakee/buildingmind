-- S4 digital twin, milestone 3 (stage 1): thermal-controller model pairings, scenario reproducibility
-- and nullable energy. Additive: no existing row of ml.model or twin.twin_model is changed.
--
-- A pairing names one frozen thermal model (twin.twin_model, milestone 1) and one controller/power
-- model fitted against it (ml.model, kind 'control', milestones 2 and 2.1). Scenarios name a pairing
-- explicitly; nothing resolves a pairing from the newest model or from ml.model's ACTIVE flag.

CREATE TABLE twin.model_pairing (
  id                uuid PRIMARY KEY,
  building_id       text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  thermal_model_id  uuid NOT NULL REFERENCES twin.twin_model(id),
  control_model_id  uuid NOT NULL REFERENCES ml.model(id),
  status            text NOT NULL DEFAULT 'DRAFT' CHECK (status IN ('DRAFT', 'ACTIVE', 'RETIRED')),
  protocol          text NOT NULL,              -- controller protocol of the control model: 'm2' or 'm2.1'
  scope             jsonb NOT NULL DEFAULT '{}'::jsonb,    -- supported zones, actions, energy (composed)
  scenario_envelope jsonb NOT NULL DEFAULT '{}'::jsonb,    -- training-split ranges per zone and mode (composed)
  checks            jsonb NOT NULL DEFAULT '{}'::jsonb,    -- last validation report
  composed_at       timestamptz,
  activated_at      timestamptz,
  note              text,
  created_by        text,
  created_at        timestamptz NOT NULL DEFAULT now(),
  UNIQUE (thermal_model_id, control_model_id),
  UNIQUE (id, thermal_model_id),                -- target of the scenario's composite key below
  CHECK (status <> 'ACTIVE' OR (activated_at IS NOT NULL AND composed_at IS NOT NULL))
);
-- At most one ACTIVE pairing per building.
CREATE UNIQUE INDEX model_pairing_one_active_idx ON twin.model_pairing (building_id) WHERE status = 'ACTIVE';

-- Database backstop for the rules twin/pairing.py checks first (with clearer errors):
-- both models belong to the pairing's building, the controller was fitted against this thermal model,
-- the models of a pairing never change, and an ACTIVE pairing has two test-scored, usable models.
CREATE FUNCTION twin.check_model_pairing() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
  t ml.model%ROWTYPE;
  c ml.model%ROWTYPE;
  tw_building text;
BEGIN
  IF TG_OP = 'UPDATE' AND (NEW.building_id, NEW.thermal_model_id, NEW.control_model_id, NEW.protocol)
                          IS DISTINCT FROM (OLD.building_id, OLD.thermal_model_id, OLD.control_model_id, OLD.protocol) THEN
    RAISE EXCEPTION 'the building, models and protocol of pairing % cannot change; create a new pairing', OLD.id
      USING ERRCODE = 'check_violation';
  END IF;
  SELECT building_id INTO tw_building FROM twin.twin_model WHERE id = NEW.thermal_model_id;
  SELECT * INTO t FROM ml.model WHERE id = NEW.thermal_model_id;
  SELECT * INTO c FROM ml.model WHERE id = NEW.control_model_id;
  IF tw_building IS DISTINCT FROM NEW.building_id OR t.building_id IS DISTINCT FROM NEW.building_id
     OR t.module IS DISTINCT FROM 'digital-twin' OR t.metrics ->> 'kind' IS DISTINCT FROM 'thermal' THEN
    RAISE EXCEPTION 'thermal model % is not a digital-twin thermal model of building %', NEW.thermal_model_id, NEW.building_id
      USING ERRCODE = 'check_violation';
  END IF;
  IF c.building_id IS DISTINCT FROM NEW.building_id OR c.module IS DISTINCT FROM 'digital-twin'
     OR c.metrics ->> 'kind' IS DISTINCT FROM 'control' THEN
    RAISE EXCEPTION 'control model % is not a digital-twin control model of building %', NEW.control_model_id, NEW.building_id
      USING ERRCODE = 'check_violation';
  END IF;
  IF c.metrics ->> 'thermal_model_id' IS DISTINCT FROM NEW.thermal_model_id::text THEN
    RAISE EXCEPTION 'control model % was fitted against thermal model %, not %', NEW.control_model_id,
      c.metrics ->> 'thermal_model_id', NEW.thermal_model_id USING ERRCODE = 'check_violation';
  END IF;
  IF NEW.status = 'ACTIVE' THEN
    IF t.status NOT IN ('READY', 'ACTIVE') OR c.status NOT IN ('READY', 'ACTIVE') THEN
      RAISE EXCEPTION 'pairing % cannot be ACTIVE: thermal model is %, control model is %', NEW.id, t.status, c.status
        USING ERRCODE = 'check_violation';
    END IF;
    IF t.metrics ->> 'test_scored_at' IS NULL OR c.metrics ->> 'test_scored_at' IS NULL THEN
      RAISE EXCEPTION 'pairing % cannot be ACTIVE: both models must have been test-scored', NEW.id
        USING ERRCODE = 'check_violation';
    END IF;
  END IF;
  RETURN NEW;
END $$;

CREATE TRIGGER model_pairing_check BEFORE INSERT OR UPDATE ON twin.model_pairing
  FOR EACH ROW EXECUTE FUNCTION twin.check_model_pairing();

-- Backfill: one DRAFT pairing for every existing control model with the thermal model it was fitted
-- against (milestone 2 and 2.1). Ids are derived from the two model ids, so the backfill gives the same
-- ids on every database. Nothing is activated here: activation (test scoring checked, scope and
-- envelope composed) is an explicit step in twin/pairing.py. On a clean database this inserts nothing.
INSERT INTO twin.model_pairing (id, building_id, thermal_model_id, control_model_id, status, protocol, note, created_by)
SELECT md5('model_pairing:' || tw.id::text || ':' || c.id::text)::uuid, c.building_id, tw.id, c.id, 'DRAFT',
       COALESCE(c.metrics ->> 'protocol', 'm2'),
       'backfilled by V10 from the control model''s thermal_model_id', 'V10'
  FROM ml.model c
  JOIN twin.twin_model tw ON tw.id::text = c.metrics ->> 'thermal_model_id' AND tw.building_id = c.building_id
 WHERE c.module = 'digital-twin' AND c.metrics ->> 'kind' = 'control' AND c.status IN ('READY', 'ACTIVE')
 ORDER BY c.created_at;

-- Scenarios: the pairing used, the full request, a deterministic input hash and the engine version.
-- twin_model_id stays (the thermal model); the composite key keeps it equal to the pairing's thermal model.
ALTER TABLE twin.scenario
  ADD COLUMN pairing_id     uuid,
  ADD COLUMN request        jsonb,
  ADD COLUMN inputs_sha256  char(64),
  ADD COLUMN engine_version text,
  ADD CONSTRAINT scenario_pairing_fk FOREIGN KEY (pairing_id, twin_model_id)
    REFERENCES twin.model_pairing (id, thermal_model_id),
  ADD CONSTRAINT scenario_reproducible_ck CHECK (
    pairing_id IS NULL OR (request IS NOT NULL AND inputs_sha256 IS NOT NULL AND engine_version IS NOT NULL));
CREATE INDEX scenario_inputs_idx ON twin.scenario (inputs_sha256);
CREATE INDEX scenario_pairing_idx ON twin.scenario (pairing_id);

-- Results: energy and peak are null where the building has no HVAC energy (energy_basis UNAVAILABLE),
-- as digital-twin.v1 1.1.0 already allows. Rows without energy_basis keep the V5 meaning (both numbers).
ALTER TABLE twin.scenario_result
  ALTER COLUMN energy_kwh DROP NOT NULL,
  ALTER COLUMN peak_kw DROP NOT NULL,
  ADD COLUMN energy_basis text CHECK (energy_basis IN ('HVAC_THERMAL', 'HVAC_ELECTRIC', 'UNAVAILABLE')),
  ADD COLUMN stored_heat  jsonb,
  ADD CONSTRAINT scenario_result_energy_ck CHECK (
    CASE WHEN energy_basis = 'UNAVAILABLE' THEN energy_kwh IS NULL AND peak_kw IS NULL
         ELSE energy_kwh IS NOT NULL AND peak_kw IS NOT NULL END);

-- Module boundary: the twin reaches S2 through its API only. V7 let bm_r_twin read schema occ; no twin
-- code uses it (approved milestone-3 decision 11).
REVOKE SELECT ON ALL TABLES IN SCHEMA occ FROM bm_r_twin;
REVOKE USAGE ON SCHEMA occ FROM bm_r_twin;
ALTER DEFAULT PRIVILEGES IN SCHEMA occ REVOKE SELECT ON TABLES FROM bm_r_twin;

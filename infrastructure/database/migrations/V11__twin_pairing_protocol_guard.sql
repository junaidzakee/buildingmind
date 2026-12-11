-- S4 milestone 3: controller-protocol safeguards for thermal-controller pairings (R3-P7 / R3-P8).
--
-- Only approved controller protocols may be used by an ACTIVE pairing: m2 (milestone 2) and m2.1
-- (milestone 2.1). m2.2 (R2, research doc 13.10, not adopted) and any unknown protocol are refused.
-- A pairing's protocol must also equal the protocol recorded by its control model (missing = m2), so a
-- research model cannot be paired under an approved label.
--
-- The same allow-list is APPROVED_CONTROL_PROTOCOLS in ml-services/digital-twin/twin/pairing.py.
-- Change both together, in a new migration; never edit this file or V10 once applied.
--
-- No row is changed here. The pre-flight check stops the migration (the whole transaction rolls back)
-- if an existing pairing breaks the new rules; such rows must be resolved by a reviewed manual action,
-- never automatically.

DO $$
DECLARE
  mislabelled text;
  unapproved  text;
BEGIN
  SELECT string_agg(p.id::text, ', ' ORDER BY p.id) INTO mislabelled
    FROM twin.model_pairing p JOIN ml.model c ON c.id = p.control_model_id
   WHERE p.protocol IS DISTINCT FROM COALESCE(c.metrics ->> 'protocol', 'm2');
  SELECT string_agg(id::text, ', ' ORDER BY id) INTO unapproved
    FROM twin.model_pairing
   WHERE status = 'ACTIVE' AND protocol NOT IN ('m2', 'm2.1');
  IF mislabelled IS NOT NULL OR unapproved IS NOT NULL THEN
    RAISE EXCEPTION 'V11 pre-flight failed; resolve these pairings manually before migrating. '
                    'Protocol differs from the control model''s: [%]. ACTIVE with an unapproved protocol: [%]',
                    COALESCE(mislabelled, ''), COALESCE(unapproved, '')
      USING ERRCODE = 'check_violation';
  END IF;
END $$;

-- Backstop independent of the trigger: an ACTIVE pairing uses an approved protocol.
ALTER TABLE twin.model_pairing
  ADD CONSTRAINT model_pairing_active_protocol_ck CHECK (status <> 'ACTIVE' OR protocol IN ('m2', 'm2.1'));

-- The V10 function, unchanged except for the two protocol rules marked "V11". The trigger
-- model_pairing_check keeps pointing at it (replaced in place, not dropped).
CREATE OR REPLACE FUNCTION twin.check_model_pairing() RETURNS trigger LANGUAGE plpgsql AS $$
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
  -- V11: the pairing's protocol is the one its control model was trained under (missing = m2).
  IF NEW.protocol IS DISTINCT FROM COALESCE(c.metrics ->> 'protocol', 'm2') THEN
    RAISE EXCEPTION 'pairing % has protocol % but control model % was trained under protocol %', NEW.id,
      NEW.protocol, NEW.control_model_id, COALESCE(c.metrics ->> 'protocol', 'm2') USING ERRCODE = 'check_violation';
  END IF;
  IF NEW.status = 'ACTIVE' THEN
    -- V11: only approved controller protocols may be ACTIVE (also model_pairing_active_protocol_ck).
    IF NEW.protocol NOT IN ('m2', 'm2.1') THEN
      RAISE EXCEPTION 'pairing % cannot be ACTIVE: controller protocol % is not approved (m2, m2.1)', NEW.id, NEW.protocol
        USING ERRCODE = 'check_violation';
    END IF;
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

COMMENT ON CONSTRAINT model_pairing_active_protocol_ck ON twin.model_pairing IS
  'Approved controller protocols for ACTIVE pairings; same list as twin/pairing.py APPROVED_CONTROL_PROTOCOLS and twin.check_model_pairing (V11)';

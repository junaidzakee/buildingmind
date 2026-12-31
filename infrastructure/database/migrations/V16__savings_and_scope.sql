-- Money saved by a recommendation, and what a decision cycle was about (contract agentic-ai 1.4.0).
ALTER TABLE agent.recommendation ADD COLUMN expected_savings jsonb;
ALTER TABLE agent.decision_cycle ADD COLUMN scope text NOT NULL DEFAULT 'HVAC'
  CHECK (scope IN ('HVAC', 'HVAC_SCHEDULE', 'LIGHTING'));

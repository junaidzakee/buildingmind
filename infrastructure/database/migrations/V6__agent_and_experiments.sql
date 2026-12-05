-- BuildingMind V6: agent decisions, actions and experiments (written by the backend).

CREATE TABLE exp.experiment (
  id          uuid PRIMARY KEY,
  name        text NOT NULL,
  building_id text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  design      jsonb NOT NULL,
  status      text NOT NULL DEFAULT 'QUEUED' CHECK (status IN ('QUEUED', 'RUNNING', 'SUCCEEDED', 'FAILED', 'CANCELLED')),
  job_id      uuid REFERENCES ops.job(id),
  result      jsonb,
  created_by  text,
  created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE exp.run (
  id             uuid PRIMARY KEY,
  experiment_id  uuid NOT NULL REFERENCES exp.experiment(id) ON DELETE CASCADE,
  policy         text NOT NULL CHECK (policy IN ('RULE_BASED', 'OPTIMISATION', 'AGENTIC')),
  weights        jsonb NOT NULL,
  environment    text NOT NULL CHECK (environment IN ('DATA_DRIVEN_TWIN', 'BOPTEST'))
);

CREATE TABLE exp.metric (
  run_id  uuid NOT NULL REFERENCES exp.run(id) ON DELETE CASCADE,
  metric  text NOT NULL,
  value   double precision NOT NULL,
  PRIMARY KEY (run_id, metric)
);

CREATE TABLE agent.autonomy_policy (
  building_id                      text PRIMARY KEY REFERENCES core.building(id) ON DELETE CASCADE,
  kill_switch                      boolean NOT NULL DEFAULT false,
  max_concurrent_actions           integer NOT NULL DEFAULT 1 CHECK (max_concurrent_actions >= 0),
  recommendation_ttl_min           integer NOT NULL DEFAULT 30 CHECK (recommendation_ttl_min > 0),
  unnecessary_action_threshold_pct double precision NOT NULL DEFAULT 2.0,
  updated_by                       text,
  updated_at                       timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE agent.zone_policy (
  zone_id              text PRIMARY KEY REFERENCES core.zone(id) ON DELETE CASCADE,
  autonomy_mode        text NOT NULL DEFAULT 'RECOMMEND' CHECK (autonomy_mode IN ('OFF', 'RECOMMEND', 'AUTO_WITHIN_LIMITS')),
  allowed_actions      text[] NOT NULL DEFAULT ARRAY['SET_SETPOINT', 'HVAC_REDUCE', 'NO_ACTION'],
  hard_t_min_degc      double precision NOT NULL DEFAULT 18.0,
  hard_t_max_degc      double precision NOT NULL DEFAULT 28.0,
  max_actions_per_hour integer NOT NULL DEFAULT 2,
  CHECK (hard_t_max_degc > hard_t_min_degc)
);

CREATE TABLE agent.decision_cycle (
  id                 uuid PRIMARY KEY,
  building_id        text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  experiment_run_id  uuid REFERENCES exp.run(id) ON DELETE CASCADE,
  trigger_type       text NOT NULL CHECK (trigger_type IN ('SCHEDULE', 'ANOMALY', 'OPERATOR', 'EXPERIMENT')),
  trigger_ref        text,
  policy             text NOT NULL CHECK (policy IN ('RULE_BASED', 'OPTIMISATION', 'AGENTIC')),
  autonomy_mode      text NOT NULL,
  status             text NOT NULL,
  started_at         timestamptz NOT NULL DEFAULT now(),
  finished_at        timestamptz,
  response_time_ms   integer,
  no_action_reason   text,
  fallback_reason    text
);
CREATE INDEX decision_cycle_building_idx ON agent.decision_cycle (building_id, started_at DESC);

CREATE TABLE agent.decision_step (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  cycle_id    uuid NOT NULL REFERENCES agent.decision_cycle(id) ON DELETE CASCADE,
  seq         integer NOT NULL,
  node        text NOT NULL,
  summary     text NOT NULL,
  duration_ms integer,
  llm         jsonb,
  error       jsonb,
  UNIQUE (cycle_id, seq)
);

CREATE TABLE agent.recommendation (
  id                   uuid PRIMARY KEY,
  cycle_id             uuid NOT NULL REFERENCES agent.decision_cycle(id) ON DELETE CASCADE,
  scenario_id          uuid,
  actions              jsonb NOT NULL,
  expected_saving_pct  double precision NOT NULL,
  expected_comfort     jsonb,
  rationale            text NOT NULL,
  evidence             jsonb NOT NULL DEFAULT '{}'::jsonb,
  status               text NOT NULL DEFAULT 'PENDING'
                       CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED', 'EXPIRED', 'APPLIED', 'BLOCKED', 'REVERTED')),
  expires_at           timestamptz,
  created_at           timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE agent.approval (
  id                 uuid PRIMARY KEY,
  recommendation_id  uuid NOT NULL UNIQUE REFERENCES agent.recommendation(id) ON DELETE CASCADE,
  user_id            text NOT NULL,
  decision           text NOT NULL CHECK (decision IN ('APPROVED', 'REJECTED')),
  note               text,
  decided_at         timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE agent.action (
  id                 uuid PRIMARY KEY,
  recommendation_id  uuid NOT NULL UNIQUE REFERENCES agent.recommendation(id) ON DELETE CASCADE,
  target             text NOT NULL CHECK (target IN ('SIMULATION', 'BOPTEST', 'BMS')),
  applied_at         timestamptz NOT NULL DEFAULT now(),
  revert_at          timestamptz,
  reverted_at        timestamptz
);

CREATE TABLE agent.action_outcome (
  action_id                uuid PRIMARY KEY REFERENCES agent.action(id) ON DELETE CASCADE,
  predicted_saving_pct     double precision,
  realised_saving_pct      double precision NOT NULL,
  comfort_violation_zone_h double precision NOT NULL CHECK (comfort_violation_zone_h >= 0),
  unnecessary              boolean NOT NULL,
  evaluated_with           text NOT NULL CHECK (evaluated_with IN ('DATA_DRIVEN_TWIN', 'BOPTEST', 'MEASURED')),
  evaluated_at             timestamptz NOT NULL DEFAULT now()
);

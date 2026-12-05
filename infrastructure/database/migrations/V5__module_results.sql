-- BuildingMind V5: tables owned by the ML modules (ml, occ, anom, twin, opt).
-- Each module writes only its own schema; see ARCHITECTURE section 8.

CREATE TABLE ml.model (
  id              uuid PRIMARY KEY,
  module          text NOT NULL CHECK (module IN ('forecasting', 'occupancy-comfort', 'anomaly-detection', 'digital-twin')),
  building_id     text REFERENCES core.building(id) ON DELETE CASCADE,
  name            text NOT NULL,
  version         text NOT NULL,
  algorithm       text NOT NULL,
  status          text NOT NULL CHECK (status IN ('TRAINING', 'READY', 'ACTIVE', 'RETIRED', 'FAILED')),
  dataset_id      text REFERENCES core.dataset(id),
  feature_set     text,
  metrics         jsonb NOT NULL DEFAULT '{}'::jsonb,
  artefact_uri    text,
  artefact_sha256 char(64),
  trained_at      timestamptz,
  created_at      timestamptz NOT NULL DEFAULT now(),
  UNIQUE (module, name, version)
);
-- At most one ACTIVE model per module and building.
CREATE UNIQUE INDEX model_one_active_idx ON ml.model (module, building_id) WHERE status = 'ACTIVE';

CREATE TABLE ml.training_run (
  id          uuid PRIMARY KEY,
  model_id    uuid NOT NULL REFERENCES ml.model(id) ON DELETE CASCADE,
  dataset_id  text REFERENCES core.dataset(id),
  job_id      uuid REFERENCES ops.job(id),
  split       text NOT NULL DEFAULT 'default',
  config      jsonb NOT NULL DEFAULT '{}'::jsonb,
  metrics     jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE ml.forecast (
  model_id    uuid NOT NULL REFERENCES ml.model(id) ON DELETE CASCADE,
  building_id text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  zone_id     text REFERENCES core.zone(id) ON DELETE CASCADE,
  target      text NOT NULL,
  issued_at   timestamptz NOT NULL,
  target_ts   timestamptz NOT NULL,
  horizon_min integer NOT NULL CHECK (horizon_min > 0),
  value       double precision NOT NULL,
  lower       double precision,
  upper       double precision
);
CREATE INDEX forecast_lookup_idx ON ml.forecast (building_id, target, issued_at DESC);

CREATE TABLE occ.prediction (
  id            uuid PRIMARY KEY,
  zone_id       text NOT NULL REFERENCES core.zone(id) ON DELETE CASCADE,
  model_id      uuid REFERENCES ml.model(id),
  issued_at     timestamptz NOT NULL,
  target_ts     timestamptz NOT NULL,
  count         double precision,
  presence_prob double precision CHECK (presence_prob IS NULL OR presence_prob BETWEEN 0 AND 1),
  source        text NOT NULL CHECK (source IN ('MEASURED_COUNT', 'MEASURED_PRESENCE', 'PREDICTED', 'SYNTHETIC_SCHEDULE'))
);
CREATE INDEX occ_prediction_zone_idx ON occ.prediction (zone_id, target_ts);

CREATE TABLE occ.comfort_assessment (
  id            uuid PRIMARY KEY,
  zone_id       text NOT NULL REFERENCES core.zone(id) ON DELETE CASCADE,
  ts            timestamptz NOT NULL,
  pmv           double precision NOT NULL,
  ppd           double precision NOT NULL,
  comfort_class text NOT NULL,
  comfort_score double precision NOT NULL,
  assumptions   jsonb NOT NULL DEFAULT '[]'::jsonb
);
CREATE INDEX comfort_zone_idx ON occ.comfort_assessment (zone_id, ts);

-- Non-time-series comfort survey records (ASHRAE Global Thermal Comfort DB II).
CREATE TABLE occ.comfort_survey (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  dataset_id  text NOT NULL REFERENCES core.dataset(id) ON DELETE CASCADE,
  record      jsonb NOT NULL
);

CREATE TABLE anom.event (
  id             uuid PRIMARY KEY,
  building_id    text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  zone_id        text REFERENCES core.zone(id) ON DELETE SET NULL,
  model_id       uuid REFERENCES ml.model(id),
  anomaly_type   text NOT NULL CHECK (anomaly_type IN ('EMPTY_ROOM_LOAD', 'UNEXPECTED_CONSUMPTION', 'HVAC_INEFFICIENCY', 'SENSOR_FAULT', 'OTHER')),
  severity       text NOT NULL CHECK (severity IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
  status         text NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'ACKNOWLEDGED', 'RESOLVED', 'FALSE_POSITIVE')),
  started_at     timestamptz NOT NULL,
  ended_at       timestamptz,
  observed_kw    double precision,
  expected_kw    double precision,
  deviation_pct  double precision,
  wasted_kwh     double precision,
  context        jsonb NOT NULL DEFAULT '{}'::jsonb,
  explanation    jsonb NOT NULL,
  note           text,
  created_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX anom_event_building_idx ON anom.event (building_id, started_at DESC);

CREATE TABLE twin.twin_model (
  id                 uuid PRIMARY KEY,
  building_id        text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  backend            text NOT NULL CHECK (backend IN ('DATA_DRIVEN', 'BOPTEST', 'ENERGYPLUS')),
  version            text NOT NULL,
  validation_metrics jsonb NOT NULL DEFAULT '{}'::jsonb,
  training_envelope  jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at         timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE twin.scenario (
  id             uuid PRIMARY KEY,
  twin_model_id  uuid NOT NULL REFERENCES twin.twin_model(id) ON DELETE CASCADE,
  candidate_id   text,
  start_ts       timestamptz NOT NULL,
  horizon_min    integer NOT NULL CHECK (horizon_min > 0),
  requested_by   text,
  created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE twin.scenario_action (
  id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  scenario_id      uuid NOT NULL REFERENCES twin.scenario(id) ON DELETE CASCADE,
  zone_id          text NOT NULL REFERENCES core.zone(id),
  action_type      text NOT NULL CHECK (action_type IN ('SET_SETPOINT', 'HVAC_REDUCE', 'HVAC_OFF', 'SCHEDULE_SHIFT', 'NO_ACTION')),
  value            double precision,
  start_offset_min integer NOT NULL DEFAULT 0,
  duration_min     integer NOT NULL
);

CREATE TABLE twin.scenario_result (
  scenario_id              uuid PRIMARY KEY REFERENCES twin.scenario(id) ON DELETE CASCADE,
  baseline                 jsonb NOT NULL,
  result                   jsonb NOT NULL,
  energy_kwh               double precision NOT NULL,
  peak_kw                  double precision NOT NULL,
  comfort_violation_zone_h double precision NOT NULL,
  cost                     double precision,
  co2_kg                   double precision,
  in_distribution          boolean NOT NULL,
  trajectory_uri           text
);

CREATE TABLE opt.run (
  id              uuid PRIMARY KEY,
  building_id     text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  solver          text NOT NULL,
  weights         jsonb NOT NULL,
  request         jsonb NOT NULL,
  best            jsonb,
  ranked          jsonb NOT NULL DEFAULT '[]'::jsonb,
  evaluations     integer NOT NULL DEFAULT 0,
  solver_seconds  double precision,
  created_at      timestamptz NOT NULL DEFAULT now()
);

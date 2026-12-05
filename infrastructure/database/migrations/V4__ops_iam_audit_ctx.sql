-- BuildingMind V4: jobs, outbox, users, audit log, context data.

-- Job queue: workers claim with SELECT ... FOR UPDATE SKIP LOCKED.
CREATE TABLE ops.job (
  id            uuid PRIMARY KEY,
  job_type      text NOT NULL,
  status        text NOT NULL DEFAULT 'QUEUED'
                CHECK (status IN ('QUEUED', 'RUNNING', 'SUCCEEDED', 'FAILED', 'CANCELLED')),
  payload       jsonb NOT NULL DEFAULT '{}'::jsonb,
  result        jsonb,
  error         jsonb,
  progress      double precision NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 1),
  attempts      integer NOT NULL DEFAULT 0,
  max_attempts  integer NOT NULL DEFAULT 3,
  locked_by     text,
  heartbeat_at  timestamptz,
  created_by    text,
  created_at    timestamptz NOT NULL DEFAULT now(),
  started_at    timestamptz,
  finished_at   timestamptz
);
CREATE INDEX job_claim_idx ON ops.job (job_type, created_at) WHERE status = 'QUEUED';

-- Transactional outbox for domain events (CloudEvents, contracts/events).
CREATE TABLE ops.outbox (
  id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  event_id      uuid NOT NULL UNIQUE,
  event_type    text NOT NULL,
  source        text NOT NULL,
  subject       text,
  payload       jsonb NOT NULL,
  traceparent   text,
  created_at    timestamptz NOT NULL DEFAULT now(),
  published_at  timestamptz
);
CREATE INDEX outbox_unpublished_idx ON ops.outbox (id) WHERE published_at IS NULL;

-- Notify listeners (outbox relay) without polling.
CREATE OR REPLACE FUNCTION ops.notify_outbox() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_notify('bm_outbox', NEW.id::text);
  RETURN NEW;
END
$$;
CREATE TRIGGER outbox_notify AFTER INSERT ON ops.outbox
  FOR EACH ROW EXECUTE FUNCTION ops.notify_outbox();

-- Mirror of Keycloak subjects, updated on each authenticated request batch.
CREATE TABLE iam.app_user (
  subject       text PRIMARY KEY,
  username      text,
  email         text,
  display_name  text,
  first_seen_at timestamptz NOT NULL DEFAULT now(),
  last_seen_at  timestamptz NOT NULL DEFAULT now()
);

-- Append-only audit log. Runtime roles get INSERT and SELECT only (V7).
CREATE TABLE audit.audit_log (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  user_id     text,
  actor_type  text NOT NULL CHECK (actor_type IN ('USER', 'SERVICE', 'AGENT')),
  action      text NOT NULL,
  detail      jsonb NOT NULL DEFAULT '{}'::jsonb,
  trace_id    text,
  at          timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX audit_at_idx ON audit.audit_log (at DESC);

-- Context data.
CREATE TABLE ctx.tariff (
  id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  building_id    text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  valid_from     date NOT NULL,
  valid_to       date NOT NULL,
  category       text NOT NULL,
  price_per_kwh  double precision NOT NULL,
  currency       text NOT NULL,
  source         text,
  CHECK (valid_to >= valid_from)
);

CREATE TABLE ctx.carbon_intensity (
  zone_code      text NOT NULL,
  ts             timestamptz NOT NULL,
  kg_per_kwh     double precision NOT NULL,
  is_typical_year boolean NOT NULL DEFAULT false,
  source         text NOT NULL,
  PRIMARY KEY (zone_code, ts, source)
);

CREATE TABLE ctx.holiday (
  region  text NOT NULL,
  day     date NOT NULL,
  name    text NOT NULL,
  PRIMARY KEY (region, day)
);

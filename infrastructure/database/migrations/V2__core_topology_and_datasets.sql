-- BuildingMind V2: canonical topology and dataset registry (schema core).
-- Ids of buildings, zones and datasets are readable canonical ids used in the
-- API contracts (e.g. 'b-dfab', 'z-474', 'nest-dfab-prepared').

CREATE TABLE core.dataset (
  id           text PRIMARY KEY CHECK (id ~ '^[a-z0-9][a-z0-9-]*$'),
  name         text NOT NULL,
  source_uri   text,
  licence      text,
  version      text,
  status       text NOT NULL DEFAULT 'REGISTERED'
               CHECK (status IN ('REGISTERED', 'MAPPED', 'INGESTING', 'READY', 'FAILED')),
  time_start   timestamptz,
  time_end     timestamptz,
  last_job_id  uuid,
  created_by   text,
  created_at   timestamptz NOT NULL DEFAULT now(),
  updated_at   timestamptz NOT NULL DEFAULT now(),
  CHECK (time_end IS NULL OR time_start IS NULL OR time_end >= time_start)
);
CREATE TRIGGER dataset_touch BEFORE UPDATE ON core.dataset
  FOR EACH ROW EXECUTE FUNCTION core.touch_updated_at();

CREATE TABLE core.dataset_file (
  id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  dataset_id   text NOT NULL REFERENCES core.dataset(id) ON DELETE CASCADE,
  file_name    text NOT NULL,
  storage_path text NOT NULL,
  size_bytes   bigint NOT NULL CHECK (size_bytes >= 0),
  sha256       char(64) NOT NULL,
  uploaded_at  timestamptz NOT NULL DEFAULT now(),
  UNIQUE (dataset_id, file_name)
);

CREATE TABLE core.dataset_mapping (
  dataset_id   text PRIMARY KEY REFERENCES core.dataset(id) ON DELETE CASCADE,
  adapter      text NOT NULL,
  mapping      jsonb NOT NULL,
  checksum     char(64) NOT NULL,
  valid        boolean NOT NULL,
  validation   jsonb,
  updated_at   timestamptz NOT NULL DEFAULT now()
);
CREATE TRIGGER dataset_mapping_touch BEFORE UPDATE ON core.dataset_mapping
  FOR EACH ROW EXECUTE FUNCTION core.touch_updated_at();

CREATE TABLE core.dataset_capability (
  dataset_id   text NOT NULL REFERENCES core.dataset(id) ON DELETE CASCADE,
  capability   text NOT NULL,
  status       text NOT NULL CHECK (status IN ('MEASURED', 'SYNTHETIC', 'ASSUMED', 'MISSING')),
  note         text,
  PRIMARY KEY (dataset_id, capability)
);

CREATE TABLE core.building (
  id           text PRIMARY KEY CHECK (id ~ '^[a-z0-9][a-z0-9-]*$'),
  name         text NOT NULL,
  timezone     text NOT NULL,
  climate_zone text,
  metadata     jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at   timestamptz NOT NULL DEFAULT now(),
  updated_at   timestamptz NOT NULL DEFAULT now()
);
CREATE TRIGGER building_touch BEFORE UPDATE ON core.building
  FOR EACH ROW EXECUTE FUNCTION core.touch_updated_at();

CREATE TABLE core.building_dataset (
  building_id  text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  dataset_id   text NOT NULL REFERENCES core.dataset(id) ON DELETE CASCADE,
  PRIMARY KEY (building_id, dataset_id)
);

CREATE TABLE core.zone (
  id            text PRIMARY KEY CHECK (id ~ '^[a-z0-9][a-z0-9-]*$'),
  building_id   text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  code          text NOT NULL,
  zone_type     text,
  floor_area_m2 double precision CHECK (floor_area_m2 IS NULL OR floor_area_m2 > 0),
  note          text,
  UNIQUE (building_id, code)
);
CREATE INDEX zone_building_idx ON core.zone (building_id);

CREATE TABLE core.equipment (
  id             text PRIMARY KEY,
  building_id    text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  zone_id        text REFERENCES core.zone(id) ON DELETE SET NULL,
  equipment_type text NOT NULL
);

-- A point is one measured or controlled quantity from one dataset.
-- bigint id keeps ts.observation compact; the API exposes it as a string.
CREATE TABLE core.point (
  id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  building_id   text NOT NULL REFERENCES core.building(id) ON DELETE CASCADE,
  zone_id       text REFERENCES core.zone(id) ON DELETE SET NULL,
  equipment_id  text REFERENCES core.equipment(id) ON DELETE SET NULL,
  dataset_id    text NOT NULL REFERENCES core.dataset(id) ON DELETE CASCADE,
  point_type    text NOT NULL,
  unit          text NOT NULL,
  kind          text NOT NULL CHECK (kind IN ('sensor', 'setpoint', 'command', 'meter')),
  source_column text NOT NULL,
  UNIQUE NULLS NOT DISTINCT (dataset_id, source_column, zone_id)
);
CREATE INDEX point_building_idx ON core.point (building_id, point_type);
CREATE INDEX point_zone_idx ON core.point (zone_id);

-- BuildingMind V3: canonical observations (schema ts), range-partitioned by month.
-- Values are in SI units, timestamps in UTC.
-- quality: 0 measured, 1 gap-filled, 2 synthetic, 3 outlier-flagged, 4 out-of-range.

CREATE TABLE ts.observation (
  point_id  bigint NOT NULL REFERENCES core.point(id) ON DELETE CASCADE,
  ts        timestamptz NOT NULL,
  value     double precision,
  quality   smallint NOT NULL DEFAULT 0 CHECK (quality BETWEEN 0 AND 4),
  PRIMARY KEY (point_id, ts)
) PARTITION BY RANGE (ts);

-- Monthly partitions covering the known datasets (2019-01 .. 2027-12),
-- plus a default partition for anything outside.
DO $$
DECLARE
  m date := date '2019-01-01';
BEGIN
  WHILE m < date '2028-01-01' LOOP
    EXECUTE format(
      'CREATE TABLE ts.%I PARTITION OF ts.observation FOR VALUES FROM (%L) TO (%L)',
      'observation_' || to_char(m, 'YYYY_MM'),
      to_char(m, 'YYYY-MM-DD') || ' 00:00:00+00',
      to_char((m + interval '1 month')::date, 'YYYY-MM-DD') || ' 00:00:00+00'
    );
    m := (m + interval '1 month')::date;
  END LOOP;
END
$$;
CREATE TABLE ts.observation_default PARTITION OF ts.observation DEFAULT;

CREATE INDEX observation_ts_brin ON ts.observation USING brin (ts);

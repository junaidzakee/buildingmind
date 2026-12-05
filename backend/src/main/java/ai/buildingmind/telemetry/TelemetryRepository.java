package ai.buildingmind.telemetry;

import java.time.Instant;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.stereotype.Repository;

@Repository
class TelemetryRepository {

    private final JdbcClient jdbc;

    TelemetryRepository(JdbcClient jdbc) {
        this.jdbc = jdbc;
    }

    Optional<Series> series(long pointId, Instant start, Instant end, int stepMin) {
        record Meta(String pointType, String unit) {
        }
        Optional<Meta> meta = jdbc.sql("SELECT point_type, unit FROM core.point WHERE id = :id")
                .param("id", pointId)
                .query((rs, i) -> new Meta(rs.getString(1), rs.getString(2)))
                .optional();
        if (meta.isEmpty()) {
            return Optional.empty();
        }

        // Buckets are aligned to the step from 2000-01-01T00:00Z, so the same range always
        // yields the same bucket boundaries. Empty buckets are kept with null values.
        List<Instant> timestamps = new ArrayList<>();
        List<Double> values = new ArrayList<>();
        List<Integer> quality = new ArrayList<>();
        jdbc.sql("""
                        WITH buckets AS (
                          SELECT generate_series(
                                   date_bin(make_interval(mins => :step), CAST(:start AS timestamptz), TIMESTAMPTZ '2000-01-01 00:00:00+00'),
                                   CAST(:end AS timestamptz) - interval '1 microsecond',
                                   make_interval(mins => :step)) AS b
                        ),
                        agg AS (
                          SELECT date_bin(make_interval(mins => :step), ts, TIMESTAMPTZ '2000-01-01 00:00:00+00') AS b,
                                 avg(value) AS v, max(quality) AS q
                            FROM ts.observation
                           WHERE point_id = :id AND ts >= CAST(:start AS timestamptz) AND ts < CAST(:end AS timestamptz)
                           GROUP BY 1
                        )
                        SELECT buckets.b, agg.v, agg.q FROM buckets LEFT JOIN agg USING (b) ORDER BY buckets.b
                        """)
                .param("id", pointId)
                .param("step", stepMin)
                .param("start", OffsetDateTime.ofInstant(start, ZoneOffset.UTC))
                .param("end", OffsetDateTime.ofInstant(end, ZoneOffset.UTC))
                .query(rs -> {
                    timestamps.add(rs.getObject(1, OffsetDateTime.class).toInstant());
                    values.add(rs.getObject(2, Double.class));
                    quality.add(rs.getObject(3, Integer.class));
                });
        return Optional.of(new Series(meta.get().pointType(), meta.get().unit(), stepMin, timestamps, values, quality));
    }
}

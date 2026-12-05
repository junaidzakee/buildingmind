package ai.buildingmind.job;

import java.time.OffsetDateTime;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

import tools.jackson.databind.json.JsonMapper;

import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

/**
 * Job queue in ops.job (ARCHITECTURE section 4, "Jobs"). The backend enqueues; Python
 * workers claim jobs of their type with SELECT ... FOR UPDATE SKIP LOCKED and update
 * status, progress, result and error.
 */
@Service
public class JobService {

    private final JdbcClient jdbc;
    private final JsonMapper json;

    JobService(JdbcClient jdbc, JsonMapper json) {
        this.jdbc = jdbc;
        this.json = json;
    }

    /** Enqueues a job in the caller's transaction and returns its id. */
    @Transactional
    public UUID enqueue(String jobType, Map<String, ?> payload, String createdBy) {
        UUID id = UUID.randomUUID();
        jdbc.sql("""
                        INSERT INTO ops.job (id, job_type, payload, created_by)
                        VALUES (:id, :type, CAST(:payload AS jsonb), :by)
                        """)
                .param("id", id)
                .param("type", jobType)
                .param("payload", json.writeValueAsString(payload))
                .param("by", createdBy)
                .update();
        return id;
    }

    @Transactional(readOnly = true)
    public Optional<Job> find(UUID id) {
        return jdbc.sql("""
                        SELECT id, job_type, status, progress, created_at, started_at, finished_at,
                               result::text AS result, error::text AS error
                          FROM ops.job WHERE id = :id
                        """)
                .param("id", id)
                .query((rs, i) -> new Job(
                        rs.getString("id"),
                        rs.getString("job_type"),
                        rs.getString("status"),
                        rs.getDouble("progress"),
                        rs.getObject("created_at", OffsetDateTime.class).toInstant(),
                        instant(rs.getObject("started_at", OffsetDateTime.class)),
                        instant(rs.getObject("finished_at", OffsetDateTime.class)),
                        rs.getString("result") == null ? null : json.readTree(rs.getString("result")),
                        rs.getString("error") == null ? null : json.readTree(rs.getString("error"))))
                .optional();
    }

    /** True if a job of this type is queued or running for the given payload key/value. */
    @Transactional(readOnly = true)
    public boolean hasOpenJob(String jobType, String payloadKey, String payloadValue) {
        return jdbc.sql("""
                        SELECT EXISTS (SELECT 1 FROM ops.job
                                        WHERE job_type = :type AND status IN ('QUEUED', 'RUNNING')
                                          AND payload ->> :key = :value)
                        """)
                .param("type", jobType)
                .param("key", payloadKey)
                .param("value", payloadValue)
                .query(Boolean.class)
                .single();
    }

    private static java.time.Instant instant(OffsetDateTime t) {
        return t == null ? null : t.toInstant();
    }
}

package ai.buildingmind.audit;

import java.util.Map;

import tools.jackson.databind.json.JsonMapper;

import org.slf4j.MDC;
import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import ai.buildingmind.security.CurrentUser;

/** Append-only audit log (audit.audit_log). Writes join the caller's transaction. */
@Service
public class AuditService {

    private final JdbcClient jdbc;
    private final JsonMapper json;

    AuditService(JdbcClient jdbc, JsonMapper json) {
        this.jdbc = jdbc;
        this.json = json;
    }

    /** Records an action by the current user, e.g. record("dataset.registered", Map.of("dataset_id", id)). */
    @Transactional
    public void record(String action, Map<String, ?> detail) {
        String subject = CurrentUser.subjectOrNull();
        jdbc.sql("""
                        INSERT INTO audit.audit_log (user_id, actor_type, action, detail, trace_id)
                        VALUES (:user, :actor, :action, CAST(:detail AS jsonb), :trace)
                        """)
                .param("user", subject)
                .param("actor", subject == null ? "SERVICE" : "USER")
                .param("action", action)
                .param("detail", json.writeValueAsString(detail))
                .param("trace", MDC.get("trace_id"))
                .update();
    }
}

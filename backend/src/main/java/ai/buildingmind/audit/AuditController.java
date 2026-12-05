package ai.buildingmind.audit;

import java.time.Instant;
import java.time.OffsetDateTime;
import java.util.List;
import java.util.Map;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.format.annotation.DateTimeFormat;
import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;
import ai.buildingmind.shared.ApiException;

/** GET /audit (contract operation listAudit), ADMIN only. */
@RestController
class AuditController {

    private final JdbcClient jdbc;
    private final JsonMapper json;

    AuditController(JdbcClient jdbc, JsonMapper json) {
        this.jdbc = jdbc;
        this.json = json;
    }

    record AuditEntry(long id, String userId, String actorType, String action, JsonNode detail, String traceId,
                      Instant at) {
    }

    @GetMapping(Api.V1 + "/audit")
    @PreAuthorize(Roles.ADMIN)
    Map<String, List<AuditEntry>> list(
            @RequestParam(name = "since", required = false)
            @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) OffsetDateTime since,
            @RequestParam(name = "limit", defaultValue = "200") int limit) {
        if (limit < 1 || limit > 1000) {
            throw ApiException.validation("limit must be between 1 and 1000",
                    List.of(new ApiException.FieldError("limit", "1..1000")));
        }
        List<AuditEntry> entries = jdbc.sql("""
                        SELECT id, user_id, actor_type, action, detail::text AS detail, trace_id, at
                          FROM audit.audit_log
                         WHERE CAST(:since AS timestamptz) IS NULL OR at >= CAST(:since AS timestamptz)
                         ORDER BY at DESC, id DESC
                         LIMIT :limit
                        """)
                .param("since", since)
                .param("limit", limit)
                .query((rs, i) -> new AuditEntry(rs.getLong("id"), rs.getString("user_id"),
                        rs.getString("actor_type"), rs.getString("action"), json.readTree(rs.getString("detail")),
                        rs.getString("trace_id"), rs.getObject("at", OffsetDateTime.class).toInstant()))
                .list();
        return Map.of("entries", entries);
    }
}

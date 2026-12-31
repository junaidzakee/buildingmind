package ai.buildingmind.agent;

import java.sql.Array;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;

import com.fasterxml.jackson.annotation.JsonProperty;

import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import tools.jackson.databind.JsonNode;

import ai.buildingmind.audit.AuditService;
import ai.buildingmind.security.CurrentUser;
import ai.buildingmind.shared.ApiException;
import ai.buildingmind.shared.ErrorCode;

/** Autonomy modes and safety limits (contract AgentPolicy). Buildings and zones without a row have V6's defaults. */
@Service
class PolicyService {

    static final String AUTO = "AUTO_WITHIN_LIMITS";
    static final Set<String> MODES = Set.of("OFF", "RECOMMEND", AUTO);
    static final Set<String> ACTIONS = Set.of("SET_SETPOINT", "HVAC_REDUCE", "HVAC_OFF", "SCHEDULE_SHIFT", "NO_ACTION", "LIGHTING_OFF");

    record ZonePolicy(String zoneId, String autonomyMode, List<String> allowedActions,
                      @JsonProperty("hard_t_min_degc") double hardTMinDegc,   // the naming rule would write hard_tmin_degc
                      @JsonProperty("hard_t_max_degc") double hardTMaxDegc, int maxActionsPerHour) {

        ZonePolicy withMode(String mode) {
            return new ZonePolicy(zoneId, mode, allowedActions, hardTMinDegc, hardTMaxDegc, maxActionsPerHour);
        }
    }

    record AgentPolicy(String buildingId, boolean killSwitch, int maxConcurrentActions, int recommendationTtlMin,
                       double unnecessaryActionThresholdPct, List<ZonePolicy> zones) {
    }

    private final JdbcClient jdbc;
    private final AuditService audit;

    PolicyService(JdbcClient jdbc, AuditService audit) {
        this.jdbc = jdbc;
        this.audit = audit;
    }

    @Transactional(readOnly = true)
    public AgentPolicy find(String buildingId) {
        List<ZonePolicy> zones = jdbc.sql("""
                        SELECT z.id, COALESCE(p.autonomy_mode, 'RECOMMEND') AS mode,
                               COALESCE(p.allowed_actions, ARRAY['SET_SETPOINT', 'HVAC_REDUCE', 'NO_ACTION']
                                 || CASE WHEN EXISTS (SELECT 1 FROM core.point t WHERE t.zone_id = z.id AND t.point_type = 'lighting_power')
                                         THEN ARRAY['LIGHTING_OFF'] ELSE ARRAY[]::text[] END) AS allowed,
                               COALESCE(p.hard_t_min_degc, 18) AS t_min, COALESCE(p.hard_t_max_degc, 28) AS t_max,
                               COALESCE(p.max_actions_per_hour, 2) AS per_hour
                          FROM core.zone z LEFT JOIN agent.zone_policy p ON p.zone_id = z.id
                         WHERE z.building_id = :b ORDER BY z.id
                        """)
                .param("b", buildingId)
                .query((rs, i) -> new ZonePolicy(rs.getString("id"), rs.getString("mode"), texts(rs.getArray("allowed")),
                        rs.getDouble("t_min"), rs.getDouble("t_max"), rs.getInt("per_hour")))
                .list();
        return jdbc.sql("""
                        SELECT COALESCE(p.kill_switch, false) AS kill, COALESCE(p.max_concurrent_actions, 1) AS concurrent,
                               COALESCE(p.recommendation_ttl_min, 30) AS ttl,
                               COALESCE(p.unnecessary_action_threshold_pct, 2) AS threshold
                          FROM core.building b LEFT JOIN agent.autonomy_policy p ON p.building_id = b.id WHERE b.id = :b
                        """)
                .param("b", buildingId)
                .query((rs, i) -> new AgentPolicy(buildingId, rs.getBoolean("kill"), rs.getInt("concurrent"),
                        rs.getInt("ttl"), rs.getDouble("threshold"), zones))
                .optional()
                .orElseThrow(() -> ApiException.notFound("Building", buildingId));
    }

    /** Stores the given values; what is left out stays. Everything but a zone's autonomy mode needs the role ADMIN. */
    @Transactional
    public AgentPolicy put(JsonNode body) {
        if (body == null || !body.isObject()) {
            throw ApiException.validation("Request body must be an AgentPolicy object", List.of());
        }
        AgentPolicy old = find(body.path("building_id").asString(""));
        List<ApiException.FieldError> errors = new ArrayList<>();
        List<ZonePolicy> zones = new ArrayList<>(old.zones());
        int position = 0;
        for (JsonNode z : body.path("zones")) {
            String field = "zones[" + position++ + "]";
            String id = z.path("zone_id").asString("");
            int at = old.zones().stream().map(ZonePolicy::zoneId).toList().indexOf(id);
            if (at < 0) {
                errors.add(new ApiException.FieldError(field + ".zone_id", "not a zone of this building"));
                continue;
            }
            zones.set(at, zone(z, old.zones().get(at), field, errors));
        }
        AgentPolicy next = new AgentPolicy(old.buildingId(), flag(body, "kill_switch", old.killSwitch(), errors),
                whole(body, "max_concurrent_actions", old.maxConcurrentActions(), 0, "", errors),
                whole(body, "recommendation_ttl_min", old.recommendationTtlMin(), 1, "", errors),
                number(body, "unnecessary_action_threshold_pct", old.unnecessaryActionThresholdPct(), 0, "", errors), zones);
        if (!errors.isEmpty()) {
            throw ApiException.validation("Invalid policy", errors);
        }
        if (!CurrentUser.get().roles().contains("ADMIN") && !withoutModes(next).equals(withoutModes(old))) {
            throw new ApiException(ErrorCode.FORBIDDEN, "Only an ADMIN may change limits, allowed actions or the kill switch");
        }
        store(next);
        audit.record("agent.policy_changed", Map.of("building_id", next.buildingId(), "from", old, "to", next));
        return next;
    }

    private static AgentPolicy withoutModes(AgentPolicy p) {
        return new AgentPolicy(p.buildingId(), p.killSwitch(), p.maxConcurrentActions(), p.recommendationTtlMin(),
                p.unnecessaryActionThresholdPct(), p.zones().stream().map(z -> z.withMode("")).toList());
    }

    private static ZonePolicy zone(JsonNode z, ZonePolicy old, String field, List<ApiException.FieldError> errors) {
        String mode = z.path("autonomy_mode").asString(old.autonomyMode());
        if (!MODES.contains(mode)) {
            errors.add(new ApiException.FieldError(field + ".autonomy_mode", "one of OFF, RECOMMEND, " + AUTO));
        }
        List<String> allowed = old.allowedActions();
        if (z.has("allowed_actions")) {
            allowed = new ArrayList<>();
            for (JsonNode a : z.path("allowed_actions")) {
                allowed.add(a.asString(""));
            }
            if (!z.path("allowed_actions").isArray() || !ACTIONS.containsAll(allowed)) {
                errors.add(new ApiException.FieldError(field + ".allowed_actions", "a list of action types"));
            }
        }
        double low = number(z, "hard_t_min_degc", old.hardTMinDegc(), 5, field + ".", errors);
        double high = number(z, "hard_t_max_degc", old.hardTMaxDegc(), 5, field + ".", errors);
        if (high <= low || high > 40) {
            errors.add(new ApiException.FieldError(field + ".hard_t_max_degc", "above hard_t_min_degc and at most 40"));
        }
        return new ZonePolicy(old.zoneId(), mode, List.copyOf(allowed), low, high,
                whole(z, "max_actions_per_hour", old.maxActionsPerHour(), 0, field + ".", errors));
    }

    private void store(AgentPolicy p) {
        jdbc.sql("""
                        INSERT INTO agent.autonomy_policy (building_id, kill_switch, max_concurrent_actions, recommendation_ttl_min,
                                                           unnecessary_action_threshold_pct, updated_by)
                        VALUES (:b, :kill, :concurrent, :ttl, :threshold, :by)
                        ON CONFLICT (building_id) DO UPDATE SET kill_switch = EXCLUDED.kill_switch,
                          max_concurrent_actions = EXCLUDED.max_concurrent_actions, recommendation_ttl_min = EXCLUDED.recommendation_ttl_min,
                          unnecessary_action_threshold_pct = EXCLUDED.unnecessary_action_threshold_pct,
                          updated_by = EXCLUDED.updated_by, updated_at = now()
                        """)
                .param("b", p.buildingId()).param("kill", p.killSwitch()).param("concurrent", p.maxConcurrentActions())
                .param("ttl", p.recommendationTtlMin()).param("threshold", p.unnecessaryActionThresholdPct())
                .param("by", CurrentUser.subjectOrNull())
                .update();
        for (ZonePolicy z : p.zones()) {
            jdbc.sql("""
                            INSERT INTO agent.zone_policy (zone_id, autonomy_mode, allowed_actions, hard_t_min_degc, hard_t_max_degc,
                                                           max_actions_per_hour)
                            VALUES (:z, :mode, string_to_array(:allowed, ','), :low, :high, :perHour)
                            ON CONFLICT (zone_id) DO UPDATE SET autonomy_mode = EXCLUDED.autonomy_mode,
                              allowed_actions = EXCLUDED.allowed_actions, hard_t_min_degc = EXCLUDED.hard_t_min_degc,
                              hard_t_max_degc = EXCLUDED.hard_t_max_degc, max_actions_per_hour = EXCLUDED.max_actions_per_hour
                            """)
                    .param("z", z.zoneId()).param("mode", z.autonomyMode()).param("allowed", String.join(",", z.allowedActions()))
                    .param("low", z.hardTMinDegc()).param("high", z.hardTMaxDegc()).param("perHour", z.maxActionsPerHour())
                    .update();
        }
    }

    private static boolean flag(JsonNode body, String field, boolean old, List<ApiException.FieldError> errors) {
        if (body.has(field) && !body.path(field).isBoolean()) {
            errors.add(new ApiException.FieldError(field, "true or false"));
        }
        return body.path(field).asBoolean(old);
    }

    private static double number(JsonNode body, String field, double old, double low, String at, List<ApiException.FieldError> errors) {
        if (!body.has(field)) {
            return old;
        }
        if (!body.path(field).isNumber() || body.path(field).asDouble() < low) {
            errors.add(new ApiException.FieldError(at + field, "a number of at least " + low));
            return old;
        }
        return body.path(field).asDouble();
    }

    private static int whole(JsonNode body, String field, int old, int low, String at, List<ApiException.FieldError> errors) {
        if (!body.has(field)) {
            return old;
        }
        if (!body.path(field).isInt() || body.path(field).asInt() < low) {
            errors.add(new ApiException.FieldError(at + field, "a whole number of at least " + low));
            return old;
        }
        return body.path(field).asInt();
    }

    private static List<String> texts(Array array) throws SQLException {
        return Arrays.asList((String[]) array.getArray());
    }
}

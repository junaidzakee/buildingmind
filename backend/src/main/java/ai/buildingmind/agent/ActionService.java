package ai.buildingmind.agent;

import java.time.Duration;
import java.time.Instant;
import java.time.OffsetDateTime;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.UUID;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.support.TransactionTemplate;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ArrayNode;
import tools.jackson.databind.node.ObjectNode;

import ai.buildingmind.audit.AuditService;
import ai.buildingmind.remote.ServiceClient;
import ai.buildingmind.security.CurrentUser;
import ai.buildingmind.security.ServiceTokens;
import ai.buildingmind.shared.ApiException;

/**
 * Recommendations, the operator's decision, the safety policy and actions. The only place that applies an action: the
 * agent asks, and this service decides from the stored recommendation, never from values in the agent's request.
 */
@Service
class ActionService {

    private static final Logger LOG = LoggerFactory.getLogger(ActionService.class);
    private static final int MAX_DURATION_MIN = 240;
    /** Every action of a recommendation, a schedule's too, ends within a day. */
    private static final int MAX_END_MIN = 24 * 60;
    private static final String SOURCE = "/backend";

    enum Blocked { KILL_SWITCH, AUTONOMY_OFF, NOT_APPROVED, OUT_OF_CATALOGUE, OUT_OF_BOUNDS, RATE_LIMIT, CONCURRENCY_LIMIT, OUT_OF_DISTRIBUTION, EXPIRED }

    record Stored(UUID id, UUID cycleId, String buildingId, String cycleMode, JsonNode actions, String scenarioId, String status,
                  Instant expiresAt, String approvedBy) {
    }

    private final JdbcClient jdbc;
    private final JsonMapper json;
    private final AuditService audit;
    private final PolicyService policies;
    private final CycleStore cycles;
    private final AgentClient s5;
    private final ServiceClient s4;
    private final ActuationPort port;
    private final TransactionTemplate tx;

    ActionService(JdbcClient jdbc, JsonMapper json, AuditService audit, PolicyService policies, CycleStore cycles, AgentClient s5,
                  ActuationPort port, PlatformTransactionManager txManager, ServiceTokens tokens,
                  @Value("${bm.services.digital-twin.url}") String twinUrl,
                  @Value("${bm.services.digital-twin.connect-timeout}") Duration connectTimeout,
                  @Value("${bm.services.digital-twin.read-timeout}") Duration readTimeout) {
        this.jdbc = jdbc;
        this.json = json;
        this.audit = audit;
        this.policies = policies;
        this.cycles = cycles;
        this.s5 = s5;
        this.s4 = new ServiceClient(tokens, json, "digital-twin", "S4", "Digital twin", twinUrl, connectTimeout, readTimeout);
        this.port = port;
        this.tx = new TransactionTemplate(txManager);
    }

    // ------------------------------------------------------------------ recommendations

    /** Stores S5's recommendation as PENDING with the building's time limit. Storing it again changes nothing. */
    @Transactional
    public JsonNode recommend(JsonNode body, String traceparent) {
        List<ApiException.FieldError> errors = new ArrayList<>();
        UUID id = key(body, "id", errors);
        UUID cycle = key(body, "cycle_id", errors);
        if (!body.path("actions").isArray() || body.path("actions").isEmpty()) {
            errors.add(new ApiException.FieldError("actions", "at least one action"));
        }
        if (!body.path("expected_saving_pct").isNumber()) {
            errors.add(new ApiException.FieldError("expected_saving_pct", "a number"));
        }
        String building = cycle == null ? null : jdbc.sql("SELECT building_id FROM agent.decision_cycle WHERE id = :id").param("id", cycle)
                .query(String.class).optional().orElse(null);
        if (cycle != null && building == null) {
            errors.add(new ApiException.FieldError("cycle_id", "no such cycle"));
        }
        if (!errors.isEmpty()) {
            throw ApiException.validation("Invalid recommendation", errors);
        }
        PolicyService.AgentPolicy policy = policies.find(building);
        Instant expires = Instant.now().plus(Duration.ofMinutes(policy.recommendationTtlMin()));
        String scenario = body.path("evidence").path("scenario_id").asString(null);
        int added = jdbc.sql("""
                        INSERT INTO agent.recommendation (id, cycle_id, scenario_id, actions, expected_saving_pct, expected_comfort, rationale,
                                                          evidence, expires_at, expected_savings)
                        VALUES (:id, :cycle, CAST(:scenario AS uuid), CAST(:actions AS jsonb), :saving, CAST(:comfort AS jsonb), :rationale,
                                CAST(:evidence AS jsonb), :expires, CAST(:savings AS jsonb))
                        ON CONFLICT (id) DO NOTHING
                        """)
                .param("id", id).param("cycle", cycle).param("scenario", scenario == null ? null : CycleStore.uuid(scenario).map(UUID::toString).orElse(null))
                .param("actions", body.path("actions").toString()).param("saving", body.path("expected_saving_pct").asDouble())
                .param("comfort", CycleStore.text(body.path("expected_comfort"))).param("savings", CycleStore.text(body.path("expected_savings"))).param("rationale", body.path("rationale").asString(""))
                .param("evidence", body.path("evidence").isObject() ? body.path("evidence").toString() : "{}")
                .param("expires", CycleStore.utc(expires))
                .update();
        if (added == 1) {
            Stored r = load(id, false);
            ObjectNode data = json.createObjectNode().put("recommendation_id", id.toString()).put("cycle_id", cycle.toString()).put("building_id", building);
            ArrayNode zones = data.putArray("zone_ids");
            zones(r.actions()).forEach(zones::add);
            data.put("expected_saving_pct", body.path("expected_saving_pct").asDouble()).put("requires_approval", !mayActAlone(r, policy))
                    .put("expires_at", expires.toString()).put("summary", body.path("rationale").asString(""));
            emit("ai.buildingmind.recommendation.created.v1", building, data, traceparent);
        }
        return cycles.recommendation(id);
    }

    /** An operator's APPROVED or REJECTED. The cycle goes on afterwards; if S5 is away, the sweep tells it later. */
    JsonNode decide(String recommendationId, String decision, String note) {
        if (!Set.of("APPROVED", "REJECTED").contains(decision)) {
            throw ApiException.validation("Invalid decision", List.of(new ApiException.FieldError("decision", "APPROVED or REJECTED")));
        }
        if (note != null && note.length() > 2000) {
            throw ApiException.validation("Invalid decision", List.of(new ApiException.FieldError("note", "at most 2000 characters")));
        }
        UUID id = CycleStore.uuid(recommendationId).orElseThrow(() -> ApiException.notFound("Recommendation", recommendationId));
        String user = CurrentUser.get().subject();
        Stored r = tx.execute(status -> {
            Stored found = load(id, true);
            if (found.status().equals("PENDING") && found.expiresAt().isBefore(Instant.now())) {
                throw ApiException.conflict("The recommendation has expired");
            }
            if (!found.status().equals("PENDING")) {
                throw ApiException.conflict("The recommendation is " + found.status());
            }
            jdbc.sql("INSERT INTO agent.approval (id, recommendation_id, user_id, decision, note) VALUES (:id, :r, :user, :decision, :note)")
                    .param("id", UUID.randomUUID()).param("r", id).param("user", user).param("decision", decision).param("note", note).update();
            setStatus(id, decision);
            audit.record("agent.recommendation_decided", Map.of("recommendation_id", id.toString(), "decision", decision, "building_id", found.buildingId()));
            return found;
        });
        tell(r.cycleId(), id, decision, user, note);
        return cycles.recommendation(id);
    }

    // ------------------------------------------------------------------ actions

    /** Applies the stored recommendation, or blocks it with every reason. Asking again returns the first answer. */
    ObjectNode apply(JsonNode body, String traceparent) {
        String asked = body.path("recommendation_id").asString("");
        UUID id = CycleStore.uuid(asked).orElseThrow(() -> ApiException.notFound("Recommendation", asked));
        Stored first = load(id, false);
        if (!first.cycleId().toString().equals(body.path("cycle_id").asString(""))) {
            throw ApiException.conflict("The recommendation does not belong to this cycle");
        }
        boolean inRange = inTrainingRange(first, traceparent);      // a call to S4: before the transaction
        return tx.execute(status -> {
            jdbc.sql("SELECT 1 FROM core.building WHERE id = :b FOR UPDATE").param("b", first.buildingId()).query(Integer.class).single();  // one action decision per building at a time
            Stored r = load(id, true);
            var done = jdbc.sql("SELECT id, target, applied_at, revert_at FROM agent.action WHERE recommendation_id = :r").param("r", id)
                    .query((rs, i) -> result(rs.getObject("id", UUID.class), rs.getString("target"),
                            rs.getObject("applied_at", OffsetDateTime.class).toInstant(), rs.getObject("revert_at", OffsetDateTime.class).toInstant(), Set.of()))
                    .optional();
            if (done.isPresent()) {
                return done.get();
            }
            if (!Set.of("PENDING", "APPROVED", "EXPIRED").contains(r.status())) {
                throw ApiException.conflict("The recommendation is " + r.status());
            }
            PolicyService.AgentPolicy policy = policies.find(r.buildingId());
            Set<Blocked> reasons = check(r, policy, inRange);
            Map<String, Object> detail = Map.of("recommendation_id", id.toString(), "building_id", r.buildingId(), "actions", r.actions(),
                    "target", port.target(), "blocked_reasons", reasons);
            if (!reasons.isEmpty()) {
                if (!r.status().equals("EXPIRED")) {
                    setStatus(id, "BLOCKED");
                }
                audit.recordAgent("agent.action_blocked", detail);
                return result(null, port.target(), null, null, reasons);
            }
            UUID action = UUID.randomUUID();
            Instant now = Instant.now();
            int minutes = 0;
            for (JsonNode a : r.actions()) {
                minutes = Math.max(minutes, end(a));
            }
            Instant revert = now.plus(Duration.ofMinutes(minutes));
            jdbc.sql("INSERT INTO agent.action (id, recommendation_id, target, applied_at, revert_at) VALUES (:id, :r, :target, :now, :revert)")
                    .param("id", action).param("r", id).param("target", port.target()).param("now", CycleStore.utc(now)).param("revert", CycleStore.utc(revert)).update();
            setStatus(id, "APPLIED");
            audit.recordAgent("agent.action_applied", detail);
            ObjectNode event = json.createObjectNode().put("action_id", action.toString()).put("recommendation_id", id.toString())
                    .put("cycle_id", r.cycleId().toString()).put("building_id", r.buildingId()).put("target", port.target())
                    .put("applied_at", now.toString()).put("revert_at", revert.toString()).put("approved_by", r.approvedBy());
            event.set("actions", r.actions());
            emit("ai.buildingmind.action.applied.v1", r.buildingId(), event, traceparent);
            port.apply(action, r.buildingId(), r.actions(), revert);
            return result(action, port.target(), now, revert, Set.of());
        });
    }

    /** The safety policy (ARCHITECTURE section 6): every rule that forbids this action now. */
    private Set<Blocked> check(Stored r, PolicyService.AgentPolicy policy, boolean inRange) {
        Set<Blocked> out = EnumSet.noneOf(Blocked.class);
        if (policy.killSwitch()) {
            out.add(Blocked.KILL_SWITCH);
        }
        if (r.status().equals("EXPIRED") || r.status().equals("PENDING") && r.expiresAt().isBefore(Instant.now())) {
            out.add(Blocked.EXPIRED);
        } else if (r.status().equals("PENDING") && !mayActAlone(r, policy)) {
            out.add(Blocked.NOT_APPROVED);
        }
        if (!inRange) {
            out.add(Blocked.OUT_OF_DISTRIBUTION);
        }
        if (r.cycleMode().equals("OFF")) {
            out.add(Blocked.AUTONOMY_OFF);
        }
        for (JsonNode a : r.actions()) {
            var zone = policy.zones().stream().filter(z -> z.zoneId().equals(a.path("zone_id").asString(""))).findFirst();
            String type = a.path("action_type").asString("");
            int minutes = a.path("duration_min").asInt(0);
            if (zone.isEmpty() || !zone.get().allowedActions().contains(type) || type.equals("SCHEDULE_SHIFT") || type.equals("NO_ACTION")) {
                out.add(Blocked.OUT_OF_CATALOGUE);
                continue;
            }
            PolicyService.ZonePolicy z = zone.get();
            if (z.autonomyMode().equals("OFF")) {
                out.add(Blocked.AUTONOMY_OFF);
            }
            JsonNode value = a.path("value");
            boolean valid = switch (type) {
                case "HVAC_REDUCE" -> value.isNumber() && value.asDouble() >= 0 && value.asDouble() <= 1;
                case "SET_SETPOINT" -> value.isNumber() && value.asDouble() >= z.hardTMinDegc() && value.asDouble() <= z.hardTMaxDegc();
                default -> true;
            };
            if (!valid || minutes < 15 || minutes > MAX_DURATION_MIN || a.path("start_offset_min").asInt(0) < 0 || end(a) > MAX_END_MIN) {
                out.add(Blocked.OUT_OF_BOUNDS);
            }
            if (actionsLastHour(z.zoneId()) >= z.maxActionsPerHour()) {
                out.add(Blocked.RATE_LIMIT);
            }
        }
        int active = jdbc.sql("""
                        SELECT count(*) FROM agent.action a JOIN agent.recommendation r ON r.id = a.recommendation_id
                          JOIN agent.decision_cycle c ON c.id = r.cycle_id
                         WHERE c.building_id = :b AND a.reverted_at IS NULL AND a.revert_at > now()
                        """).param("b", r.buildingId()).query(Integer.class).single();
        if (active >= policy.maxConcurrentActions()) {
            out.add(Blocked.CONCURRENCY_LIMIT);
        }
        return out;
    }

    private int actionsLastHour(String zone) {
        return jdbc.sql("""
                        SELECT count(*) FROM agent.action a JOIN agent.recommendation r ON r.id = a.recommendation_id
                         WHERE a.applied_at > now() - interval '1 hour'
                           AND r.actions @> jsonb_build_array(jsonb_build_object('zone_id', CAST(:z AS text)))
                        """).param("z", zone).query(Integer.class).single();
    }

    /** No operator is needed when both the cycle and every zone it acts on are in AUTO_WITHIN_LIMITS. */
    private static boolean mayActAlone(Stored r, PolicyService.AgentPolicy policy) {
        Set<String> alone = new TreeSet<>();
        policy.zones().stream().filter(z -> z.autonomyMode().equals(PolicyService.AUTO)).forEach(z -> alone.add(z.zoneId()));
        return r.cycleMode().equals(PolicyService.AUTO) && alone.containsAll(zones(r.actions()));
    }

    /** Asks S4 for the scenario behind the recommendation: it must be of this building, hold the same actions and lie in the training range. */
    private boolean inTrainingRange(Stored r, String traceparent) {
        if (lightingOnly(r.actions())) {
            return true;        // based on measured lighting and occupancy: there is no simulation that could be out of range
        }
        if (r.scenarioId() == null) {
            return false;
        }
        JsonNode s;
        try {
            s = s4.get("/v1/twin/scenarios/{scenario_id}", Map.of("scenario_id", r.scenarioId()), traceparent);
        } catch (ApiException e) {
            if (e.code() == ai.buildingmind.shared.ErrorCode.NOT_FOUND) {
                return false;
            }
            throw e;
        }
        return s.path("in_distribution").asBoolean(false) && s.path("building_id").asString("").equals(r.buildingId())
                && signature(s.path("actions")).equals(signature(r.actions()));
    }

    private static boolean lightingOnly(JsonNode actions) {
        for (JsonNode a : actions) {
            if (!a.path("action_type").asString("").equals("LIGHTING_OFF")) {
                return false;
            }
        }
        return !actions.isEmpty();
    }

    /** Minutes from the start of the recommendation to the end of this action. */
    private static int end(JsonNode action) {
        return action.path("start_offset_min").asInt(0) + action.path("duration_min").asInt(0);
    }

    /** The actions as comparable text: zone, type, value and length, without zones left alone. */
    private static Set<String> signature(JsonNode actions) {
        Set<String> out = new TreeSet<>();
        for (JsonNode a : actions) {
            String type = a.path("action_type").asString("");
            if (!type.equals("NO_ACTION")) {
                out.add(a.path("zone_id").asString("") + "|" + type + "|" + (a.path("value").isNumber() ? a.path("value").asDouble() : "")
                        + "|" + a.path("duration_min").asInt(0) + "|" + a.path("start_offset_min").asInt(0));
            }
        }
        return out;
    }

    // ------------------------------------------------------------------ outcomes

    @Transactional
    public JsonNode evaluated(JsonNode body, String traceparent) {
        String asked = body.path("action_id").asString("");
        String building = CycleStore.uuid(asked).flatMap(id -> jdbc.sql("""
                        SELECT c.building_id FROM agent.action a JOIN agent.recommendation r ON r.id = a.recommendation_id
                          JOIN agent.decision_cycle c ON c.id = r.cycle_id WHERE a.id = :id
                        """).param("id", id).query(String.class).optional()).orElseThrow(() -> ApiException.notFound("Action", asked));
        if (!body.path("realised_saving_pct").isNumber() || !body.path("comfort_violation_zone_h").isNumber() || body.path("comfort_violation_zone_h").asDouble() < 0
                || !body.path("unnecessary").isBoolean()) {
            throw ApiException.validation("Invalid outcome", List.of(new ApiException.FieldError("", "realised_saving_pct, comfort_violation_zone_h and unnecessary are required")));
        }
        String with = body.path("evaluated_with").asString("DATA_DRIVEN_TWIN");
        int added = jdbc.sql("""
                        INSERT INTO agent.action_outcome (action_id, predicted_saving_pct, realised_saving_pct, comfort_violation_zone_h, unnecessary, evaluated_with)
                        VALUES (:id, :predicted, :realised, :comfort, :unnecessary, :with) ON CONFLICT (action_id) DO NOTHING
                        """)
                .param("id", UUID.fromString(asked)).param("predicted", body.path("predicted_saving_pct").isNumber() ? body.path("predicted_saving_pct").asDouble() : null)
                .param("realised", body.path("realised_saving_pct").asDouble()).param("comfort", body.path("comfort_violation_zone_h").asDouble())
                .param("unnecessary", body.path("unnecessary").asBoolean()).param("with", with)
                .update();
        if (added == 1) {
            ObjectNode data = json.createObjectNode().put("action_id", asked).put("building_id", building);
            data.set("predicted_saving_pct", body.path("predicted_saving_pct").isNumber() ? body.path("predicted_saving_pct") : json.nullNode());
            data.put("realised_saving_pct", body.path("realised_saving_pct").asDouble()).put("comfort_violation_zone_h", body.path("comfort_violation_zone_h").asDouble())
                    .put("unnecessary", body.path("unnecessary").asBoolean()).put("evaluated_with", with);
            emit("ai.buildingmind.outcome.evaluated.v1", building, data, traceparent);
        }
        return body;
    }

    // ------------------------------------------------------------------ sweep

    /** Expires unanswered recommendations, ends actions whose time is over, and repeats decisions S5 has not heard. */
    @Scheduled(fixedDelayString = "${bm.agent.sweep-interval}", initialDelayString = "${bm.agent.sweep-interval}")
    void sweep() {
        jdbc.sql("UPDATE agent.recommendation SET status = 'EXPIRED' WHERE status = 'PENDING' AND expires_at < now()").update();
        List<UUID> over = jdbc.sql("SELECT id FROM agent.action WHERE reverted_at IS NULL AND revert_at <= now()").query(UUID.class).list();
        for (UUID id : over) {
            tx.executeWithoutResult(status -> {
                int ended = jdbc.sql("UPDATE agent.action SET reverted_at = now() WHERE id = :id AND reverted_at IS NULL").param("id", id).update();
                if (ended == 1) {
                    jdbc.sql("UPDATE agent.recommendation SET status = 'REVERTED' WHERE id = (SELECT recommendation_id FROM agent.action WHERE id = :id)").param("id", id).update();
                    port.revert(id);
                }
            });
        }
        if (!s5.enabled()) {
            return;
        }
        record Unheard(UUID cycle, UUID recommendation, String decision, String user, String note) {
        }
        List<Unheard> unheard = jdbc.sql("""
                        SELECT c.id AS cycle, r.id AS recommendation, r.status, COALESCE(a.user_id, 'system') AS by_user, a.note
                          FROM agent.recommendation r JOIN agent.decision_cycle c ON c.id = r.cycle_id
                          LEFT JOIN agent.approval a ON a.recommendation_id = r.id
                         WHERE c.status = 'AWAITING_APPROVAL' AND r.status IN ('APPROVED', 'REJECTED', 'EXPIRED')
                           AND r.created_at > now() - interval '1 day'
                        """)
                .query((rs, i) -> new Unheard(rs.getObject("cycle", UUID.class), rs.getObject("recommendation", UUID.class), rs.getString("status"),
                        rs.getString("by_user"), rs.getString("note")))
                .list();
        unheard.forEach(u -> tell(u.cycle(), u.recommendation(), u.decision(), u.user(), u.note()));
    }

    private void tell(UUID cycle, UUID recommendation, String decision, String user, String note) {
        try {
            s5.resume(cycle, recommendation, decision, user, note);
        } catch (ApiException e) {
            LOG.warn("Cycle {} was not told that its recommendation is {}: {}", cycle, decision, e.getMessage());
        }
    }

    // ------------------------------------------------------------------ helpers

    private Stored load(UUID id, boolean lock) {
        return jdbc.sql("""
                        SELECT r.id, r.cycle_id, c.building_id, c.autonomy_mode, r.actions::text AS actions, r.scenario_id::text AS scenario, r.status,
                               r.expires_at, (SELECT a.user_id FROM agent.approval a WHERE a.recommendation_id = r.id) AS approved_by
                          FROM agent.recommendation r JOIN agent.decision_cycle c ON c.id = r.cycle_id WHERE r.id = :id
                        """ + (lock ? " FOR UPDATE OF r" : ""))
                .param("id", id)
                .query((rs, i) -> new Stored(rs.getObject("id", UUID.class), rs.getObject("cycle_id", UUID.class), rs.getString("building_id"),
                        rs.getString("autonomy_mode"), json.readTree(rs.getString("actions")), rs.getString("scenario"), rs.getString("status"),
                        rs.getObject("expires_at", OffsetDateTime.class).toInstant(), rs.getString("approved_by")))
                .optional()
                .orElseThrow(() -> ApiException.notFound("Recommendation", id.toString()));
    }

    private void setStatus(UUID id, String status) {
        jdbc.sql("UPDATE agent.recommendation SET status = :s WHERE id = :id").param("s", status).param("id", id).update();
    }

    private static Set<String> zones(JsonNode actions) {
        Set<String> out = new TreeSet<>();
        actions.forEach(a -> out.add(a.path("zone_id").asString("")));
        return out;
    }

    private ObjectNode result(UUID action, String target, Instant applied, Instant revert, Set<Blocked> reasons) {
        ObjectNode out = json.createObjectNode().put("action_id", action == null ? null : action.toString())
                .put("status", reasons.isEmpty() ? "APPLIED" : "BLOCKED").put("target", target)
                .put("applied_at", applied == null ? null : applied.toString()).put("revert_at", revert == null ? null : revert.toString());
        ArrayNode list = out.putArray("blocked_reasons");
        reasons.forEach(b -> list.add(b.name()));
        return out;
    }

    private void emit(String type, String building, JsonNode data, String traceparent) {
        jdbc.sql("""
                        INSERT INTO ops.outbox (event_id, event_type, source, subject, payload, traceparent)
                        VALUES (:id, :type, :source, :subject, CAST(:data AS jsonb), :trace)
                        """)
                .param("id", UUID.randomUUID()).param("type", type).param("source", SOURCE).param("subject", building)
                .param("data", data.toString()).param("trace", traceparent)
                .update();
    }

    private static UUID key(JsonNode body, String field, List<ApiException.FieldError> errors) {
        var id = CycleStore.uuid(body.path(field).asString(""));
        if (id.isEmpty()) {
            errors.add(new ApiException.FieldError(field, "a UUID"));
        }
        return id.orElse(null);
    }
}

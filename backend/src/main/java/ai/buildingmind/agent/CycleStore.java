package ai.buildingmind.agent;

import java.time.OffsetDateTime;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import ai.buildingmind.shared.ApiException;

/** agent.decision_cycle, decision_step, recommendation and action_outcome: S5 reports, the backend stores and shows. */
@Service
class CycleStore {

    /** PostgreSQL timestamptz as the contracts' Timestamp. */
    private static String iso(String column) {
        return "to_char(" + column + " AT TIME ZONE 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS.MS\"Z\"')";
    }

    static final String RECOMMENDATION = """
            jsonb_build_object('id', r.id, 'cycle_id', r.cycle_id, 'actions', r.actions, 'expected_saving_pct', r.expected_saving_pct,
              'expected_savings', r.expected_savings,
              'expected_comfort', COALESCE(r.expected_comfort, '{}'::jsonb), 'rationale', r.rationale, 'evidence', r.evidence,
              'status', r.status, 'expires_at', %s)
            """.formatted(iso("r.expires_at"));

    private static final String CYCLE = """
            SELECT jsonb_build_object('cycle_id', c.id, 'building_id', c.building_id, 'status', c.status, 'policy', c.policy,
                     'autonomy_mode', c.autonomy_mode, 'scope', c.scope, 'weights', c.weights, 'started_at', %s, 'finished_at', %s,
                     'response_time_ms', c.response_time_ms, 'simulation_time', %s, 'no_action_reason', c.no_action_reason,
                     'fallback_reason', c.fallback_reason,
                     'steps', COALESCE((SELECT jsonb_agg(jsonb_build_object('node', s.node, 'summary', s.summary, 'duration_ms', s.duration_ms,
                                                                            'llm', s.llm, 'error', s.error) ORDER BY s.seq)
                                          FROM agent.decision_step s WHERE s.cycle_id = c.id), '[]'::jsonb),
                     'recommendation', (SELECT %s FROM agent.recommendation r WHERE r.cycle_id = c.id ORDER BY r.created_at DESC LIMIT 1),
                     'outcome', (SELECT jsonb_build_object('action_id', o.action_id, 'predicted_saving_pct', o.predicted_saving_pct,
                                          'realised_saving_pct', o.realised_saving_pct, 'comfort_violation_zone_h', o.comfort_violation_zone_h,
                                          'unnecessary', o.unnecessary, 'evaluated_with', o.evaluated_with, 'evaluated_at', %s)
                                   FROM agent.action_outcome o JOIN agent.action a ON a.id = o.action_id
                                   JOIN agent.recommendation r ON r.id = a.recommendation_id WHERE r.cycle_id = c.id LIMIT 1))::text
              FROM agent.decision_cycle c
            """.formatted(iso("c.started_at"), iso("c.finished_at"), iso("c.simulation_time"), RECOMMENDATION, iso("o.evaluated_at"));

    private final JdbcClient jdbc;
    private final JsonMapper json;

    CycleStore(JdbcClient jdbc, JsonMapper json) {
        this.jdbc = jdbc;
        this.json = json;
    }

    List<JsonNode> list(String buildingId, String status, int limit) {
        return jdbc.sql(CYCLE + """
                         WHERE c.building_id = :b AND (CAST(:status AS text) IS NULL OR c.status = :status)
                         ORDER BY c.started_at DESC LIMIT :limit
                        """)
                .param("b", buildingId).param("status", status).param("limit", limit)
                .query(String.class).list().stream().map(json::readTree).toList();
    }

    JsonNode get(String id) {
        return uuid(id).flatMap(key -> jdbc.sql(CYCLE + " WHERE c.id = :id").param("id", key).query(String.class).optional())
                .map(json::readTree)
                .orElseThrow(() -> ApiException.notFound("Cycle", id));
    }

    List<JsonNode> recommendations(String buildingId, String status) {
        return jdbc.sql("SELECT (" + RECOMMENDATION + """
                        )::text FROM agent.recommendation r JOIN agent.decision_cycle c ON c.id = r.cycle_id
                         WHERE c.building_id = :b AND (CAST(:status AS text) IS NULL OR r.status = :status)
                         ORDER BY r.created_at DESC LIMIT 200
                        """)
                .param("b", buildingId).param("status", status)
                .query(String.class).list().stream().map(json::readTree).toList();
    }

    JsonNode recommendation(UUID id) {
        return json.readTree(jdbc.sql("SELECT (" + RECOMMENDATION + ")::text FROM agent.recommendation r WHERE r.id = :id")
                .param("id", id).query(String.class).single());
    }

    /** The cycle as S5 reports it now; its steps replace the ones stored before. */
    @Transactional
    public void put(String id, JsonNode cycle) {
        UUID key = uuid(id).orElseThrow(() -> ApiException.validation("Invalid cycle", List.of(new ApiException.FieldError("cycle_id", "not a UUID"))));
        String building = cycle.path("building_id").asString("");
        if (!jdbc.sql("SELECT EXISTS (SELECT 1 FROM core.building WHERE id = :b)").param("b", building).query(Boolean.class).single()) {
            throw ApiException.notFound("Building", building);
        }
        int written = jdbc.sql("""
                        INSERT INTO agent.decision_cycle AS old (id, building_id, trigger_type, trigger_ref, policy, autonomy_mode, status, started_at,
                                                          finished_at, response_time_ms, no_action_reason, fallback_reason, simulation_time, weights, scope)
                        VALUES (:id, :b, :trigger, :ref, :policy, :mode, :status, COALESCE(CAST(:started AS timestamptz), now()),
                                CAST(:finished AS timestamptz), :ms, :reason, :fallback, CAST(:at AS timestamptz), CAST(:weights AS jsonb), :scope)
                        ON CONFLICT (id) DO UPDATE SET status = EXCLUDED.status, finished_at = EXCLUDED.finished_at,
                          response_time_ms = EXCLUDED.response_time_ms, no_action_reason = EXCLUDED.no_action_reason,
                          fallback_reason = EXCLUDED.fallback_reason, simulation_time = EXCLUDED.simulation_time
                         WHERE old.building_id = EXCLUDED.building_id
                        """)
                .param("id", key).param("b", building)
                .param("trigger", cycle.path("trigger").path("type").asString("")).param("ref", cycle.path("trigger").path("ref").asString(null))
                .param("policy", cycle.path("policy").asString("")).param("mode", cycle.path("autonomy_mode").asString(""))
                .param("status", cycle.path("status").asString("")).param("started", cycle.path("started_at").asString(null))
                .param("finished", cycle.path("finished_at").asString(null))
                .param("ms", cycle.path("response_time_ms").isNumber() ? cycle.path("response_time_ms").asInt() : null)
                .param("reason", cycle.path("no_action_reason").asString(null)).param("fallback", cycle.path("fallback_reason").asString(null))
                .param("at", cycle.path("simulation_time").asString(null)).param("weights", text(cycle.path("weights")))
                .param("scope", cycle.path("scope").asString("HVAC"))
                .update();
        if (written == 0) {
            throw ApiException.conflict("The cycle belongs to another building");
        }
        jdbc.sql("DELETE FROM agent.decision_step WHERE cycle_id = :id").param("id", key).update();
        int seq = 0;
        for (JsonNode s : cycle.path("steps")) {
            jdbc.sql("""
                            INSERT INTO agent.decision_step (cycle_id, seq, node, summary, duration_ms, llm, error)
                            VALUES (:id, :seq, :node, :summary, :ms, CAST(:llm AS jsonb), CAST(:error AS jsonb))
                            """)
                    .param("id", key).param("seq", ++seq).param("node", s.path("node").asString("")).param("summary", s.path("summary").asString(""))
                    .param("ms", s.path("duration_ms").isNumber() ? s.path("duration_ms").asInt() : null)
                    .param("llm", text(s.path("llm"))).param("error", text(s.path("error")))
                    .update();
        }
    }

    /** How earlier actions turned out, per zone and action type (contract OutcomeStatistic). A day's schedule is not comparable with one action, so it is left out. */
    List<Map<String, Object>> statistics(String buildingId) {
        return jdbc.sql("""
                        SELECT x.action ->> 'zone_id' AS zone_id, x.action ->> 'action_type' AS action_type, count(*) AS actions,
                               round(avg(o.predicted_saving_pct)::numeric, 2) AS mean_predicted_saving_pct,
                               round(avg(o.realised_saving_pct)::numeric, 2) AS mean_realised_saving_pct,
                               count(*) FILTER (WHERE o.unnecessary) AS unnecessary
                          FROM agent.action_outcome o JOIN agent.action a ON a.id = o.action_id
                          JOIN agent.recommendation r ON r.id = a.recommendation_id JOIN agent.decision_cycle c ON c.id = r.cycle_id
                         CROSS JOIN LATERAL jsonb_array_elements(r.actions) AS x(action)
                         WHERE c.building_id = :b AND c.scope <> 'HVAC_SCHEDULE' GROUP BY 1, 2 ORDER BY 1, 2
                        """)
                .param("b", buildingId).query().listOfRows();
    }

    static Optional<UUID> uuid(String id) {
        try {
            return Optional.of(UUID.fromString(id));
        } catch (IllegalArgumentException e) {
            return Optional.empty();
        }
    }

    static String text(JsonNode node) {
        return node == null || node.isMissingNode() || node.isNull() ? null : node.toString();
    }

    static OffsetDateTime utc(java.time.Instant t) {
        return t.atOffset(java.time.ZoneOffset.UTC);
    }
}

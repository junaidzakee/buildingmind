package ai.buildingmind;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.CopyOnWriteArrayList;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.MediaType;
import org.springframework.security.core.authority.SimpleGrantedAuthority;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.util.ReflectionTestUtils;
import org.springframework.test.web.servlet.ResultActions;
import org.springframework.test.web.servlet.request.MockHttpServletRequestBuilder;
import org.springframework.test.web.servlet.request.RequestPostProcessor;

import com.networknt.schema.InputFormat;
import com.networknt.schema.JsonSchemaFactory;
import com.networknt.schema.SpecVersion;
import com.sun.net.httpserver.HttpServer;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.security.test.web.servlet.request.SecurityMockMvcRequestPostProcessors.jwt;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.put;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/** Cycles, recommendations, approval, the safety policy, actions, outcomes and experiments, with stand-ins for S4, S5 and Keycloak. */
class AgentTest extends IntegrationTestBase {

    private record Call(String path, String body) {
    }

    private static final HttpServer SERVER;
    private static final List<Call> S5 = new CopyOnWriteArrayList<>();
    private static final String CYCLE = "11111111-1111-4111-8111-111111111111";
    private static final String REC = "22222222-2222-4222-8222-222222222222";
    private static final String SCENARIO = "33333333-3333-4333-8333-333333333333";
    private static volatile int s5Status;
    private static volatile String s5Body;
    private static volatile String scenario;

    static {
        try {
            SERVER = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        SERVER.createContext("/", ex -> {
            String path = ex.getRequestURI().toString();
            String in = new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            int status = 200;
            String out;
            if (path.equals("/token")) {
                out = "{\"access_token\":\"t\",\"token_type\":\"Bearer\",\"expires_in\":300}";
            } else if (path.startsWith("/v1/twin/scenarios/")) {
                status = scenario == null ? 404 : 200;
                out = scenario == null ? "{\"code\":\"NOT_FOUND\",\"detail\":\"none\"}" : scenario;
            } else {
                S5.add(new Call(path, in));
                status = s5Status;
                out = s5Body;
            }
            byte[] bytes = out.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().set("Content-Type", status < 400 ? "application/json" : "application/problem+json");
            ex.sendResponseHeaders(status, bytes.length);
            ex.getResponseBody().write(bytes);
            ex.close();
        });
        SERVER.start();
    }

    @DynamicPropertySource
    static void services(DynamicPropertyRegistry registry) {
        String url = "http://127.0.0.1:" + SERVER.getAddress().getPort();
        registry.add("bm.services.agentic-ai.url", () -> url);
        registry.add("bm.services.digital-twin.url", () -> url);
        registry.add("spring.security.oauth2.client.provider.keycloak.token-uri", () -> url + "/token");
        registry.add("bm.agent.sweep-interval", () -> "1h");      // the tests call the sweep themselves
    }

    @AfterAll
    static void stop() {
        SERVER.stop(0);
    }

    @Autowired
    private JsonMapper json;

    @Autowired
    private org.springframework.context.ApplicationContext context;

    @BeforeEach
    void setUp() {
        S5.clear();
        s5Status = 202;
        s5Body = "{\"cycle_id\":\"" + CYCLE + "\",\"status\":\"RUNNING\"}";
        scenario = scenario(0.5, true, "b-x");
        db.update("INSERT INTO core.building (id, name, timezone) VALUES ('b-x', 'X', 'UTC'), ('b-y', 'Y', 'UTC')");
        db.update("INSERT INTO core.zone (id, building_id, code) VALUES ('z-1', 'b-x', '1'), ('z-2', 'b-x', '2')");
    }

    // ------------------------------------------------------------------ who may call what

    @Test
    void theInternalRoutesNeedTheAgentsScopeAndThePublicOnesARole() throws Exception {
        mvc.perform(get("/internal/agent/policy?building_id=b-x")).andExpect(status().isUnauthorized()).andExpect(jsonPath("$.code").value("UNAUTHORIZED"));
        mvc.perform(get("/internal/agent/policy?building_id=b-x").with(admin())).andExpect(status().isForbidden()).andExpect(jsonPath("$.code").value("FORBIDDEN"));
        mvc.perform(get("/internal/agent/policy?building_id=b-x").with(agent())).andExpect(status().isOk())
                .andExpect(jsonPath("$.zones[0].autonomy_mode").value("RECOMMEND")).andExpect(jsonPath("$.max_concurrent_actions").value(1));
        mvc.perform(get("/api/v1/agent/policy?building_id=b-x").with(agent())).andExpect(status().isForbidden());
        for (var r : List.of(send(post("/api/v1/agent/cycles"), "{\"building_id\":\"b-x\"}"), send(put("/api/v1/agent/policy"), "{\"building_id\":\"b-x\"}"),
                send(post("/api/v1/agent/recommendations/" + REC + "/decision"), "{\"decision\":\"APPROVED\"}"))) {
            mvc.perform(r.with(researcher())).andExpect(status().isForbidden());
        }
        mvc.perform(send(post("/api/v1/experiments"), "{}").with(viewer())).andExpect(status().isForbidden());
    }

    // ------------------------------------------------------------------ starting a cycle

    @Test
    void anOperatorStartsACycleWithDefaultsOrOwnValues() throws Exception {
        mvc.perform(send(post("/api/v1/agent/cycles"), "{\"building_id\":\"b-x\"}").with(operator())).andExpect(status().isAccepted())
                .andExpect(jsonPath("$.cycle_id").value(CYCLE));
        assertThat(json.readTree(S5.getFirst().body())).isEqualTo(json.readTree("""
                {"building_id":"b-x","trigger":{"type":"OPERATOR","ref":null},"autonomy_mode":"RECOMMEND","policy":"AGENTIC",
                 "weights":{"alpha":0.6,"beta":0.3,"gamma":0.1},"simulation_time":null}"""));
        mode("z-1", "AUTO_WITHIN_LIMITS");
        mvc.perform(send(post("/api/v1/agent/cycles"), """
                {"building_id":"b-x","policy":"RULE_BASED","weights":{"alpha":1,"beta":0,"gamma":0},"simulation_time":"2020-08-17T10:00:00Z"}""")
                .with(operator())).andExpect(status().isAccepted());
        JsonNode sent = json.readTree(S5.get(1).body());
        assertThat(sent.path("policy").asString()).isEqualTo("RULE_BASED");
        assertThat(sent.path("autonomy_mode").asString()).isEqualTo("AUTO_WITHIN_LIMITS");
        assertThat(sent.path("simulation_time").asString()).isEqualTo("2020-08-17T10:00:00Z");
        assertThat(audited("agent.cycle_started")).isEqualTo(2);

        mvc.perform(send(post("/api/v1/agent/cycles"), "{\"building_id\":\"b-none\"}").with(operator())).andExpect(status().isNotFound());
        db.update("INSERT INTO agent.autonomy_policy (building_id, kill_switch) VALUES ('b-x', true)");
        mvc.perform(send(post("/api/v1/agent/cycles"), "{\"building_id\":\"b-x\"}").with(operator())).andExpect(status().isConflict());
        assertThat(S5).hasSize(2);
    }

    @Test
    void aMissingClaudeKeyIsPassedOnAsItIs() throws Exception {
        s5Status = 409;
        s5Body = "{\"code\":\"MODEL_NOT_READY\",\"detail\":\"no key\"}";
        mvc.perform(send(post("/api/v1/agent/cycles"), "{\"building_id\":\"b-x\"}").with(operator())).andExpect(status().isConflict())
                .andExpect(jsonPath("$.code").value("MODEL_NOT_READY"));
    }

    // ------------------------------------------------------------------ the whole way

    @Test
    void aRecommendationIsApprovedAppliedAndEvaluated() throws Exception {
        cycle("RECOMMEND", "RUNNING");
        recommend(0.5).andExpect(status().isCreated()).andExpect(jsonPath("$.status").value("PENDING"));
        recommend(0.5).andExpect(status().isCreated());                                  // the same one again
        cycle("RECOMMEND", "AWAITING_APPROVAL");
        assertThat(event("recommendation.created").path("requires_approval").asBoolean()).isTrue();
        act().andExpect(status().isOk()).andExpect(jsonPath("$.status").value("BLOCKED")).andExpect(jsonPath("$.blocked_reasons[0]").value("NOT_APPROVED"));
        db.update("UPDATE agent.recommendation SET status = 'PENDING'");

        decide("APPROVED").andExpect(status().isOk()).andExpect(jsonPath("$.status").value("APPROVED"));
        assertThat(S5.getLast().path()).isEqualTo("/v1/cycles/" + CYCLE + "/resume");
        assertThat(json.readTree(S5.getLast().body())).isEqualTo(json.readTree("{\"recommendation_id\":\"" + REC
                + "\",\"decision\":\"APPROVED\",\"operator\":\"operator\",\"note\":\"fine\"}"));
        decide("REJECTED").andExpect(status().isConflict());

        String first = act().andExpect(status().isOk()).andExpect(jsonPath("$.status").value("APPLIED")).andExpect(jsonPath("$.target").value("SIMULATION"))
                .andExpect(jsonPath("$.blocked_reasons").isEmpty()).andReturn().getResponse().getContentAsString();
        String id = json.readTree(first).path("action_id").asString();
        assertThat(json.readTree(act().andReturn().getResponse().getContentAsString()).path("action_id").asString()).isEqualTo(id);
        assertThat(db.queryForObject("SELECT count(*) FROM agent.action", Integer.class)).isEqualTo(1);
        assertThat(event("action.applied").path("approved_by").asString()).isEqualTo("operator");
        assertThat(audited("agent.action_applied")).isEqualTo(1);
        assertThat(db.queryForObject("SELECT DISTINCT actor_type FROM audit.audit_log WHERE action LIKE 'agent.action%'", String.class)).isEqualTo("AGENT");

        String outcome = "{\"action_id\":\"" + id + "\",\"predicted_saving_pct\":10.0,\"realised_saving_pct\":9.0,\"comfort_violation_zone_h\":0,"
                + "\"unnecessary\":false,\"evaluated_with\":\"DATA_DRIVEN_TWIN\"}";
        for (int i = 0; i < 2; i++) {
            mvc.perform(send(post("/internal/agent/outcomes"), outcome).with(agent())).andExpect(status().isCreated());
        }
        event("outcome.evaluated");
        mvc.perform(get("/internal/agent/outcomes?building_id=b-x").with(agent())).andExpect(status().isOk())
                .andExpect(jsonPath("$.statistics[0].zone_id").value("z-1")).andExpect(jsonPath("$.statistics[0].actions").value(1))
                .andExpect(jsonPath("$.statistics[0].mean_realised_saving_pct").value(9.0));
        mvc.perform(get("/api/v1/agent/cycles/" + CYCLE).with(viewer())).andExpect(status().isOk())
                .andExpect(jsonPath("$.steps[0].node").value("observe")).andExpect(jsonPath("$.recommendation.id").value(REC))
                .andExpect(jsonPath("$.recommendation.status").value("APPLIED")).andExpect(jsonPath("$.outcome.realised_saving_pct").value(9.0));
        mvc.perform(get("/api/v1/agent/cycles?building_id=b-x&status=AWAITING_APPROVAL").with(viewer())).andExpect(jsonPath("$.cycles.length()").value(1));
        mvc.perform(get("/api/v1/agent/recommendations?building_id=b-x").with(viewer())).andExpect(jsonPath("$.recommendations.length()").value(1));

        db.update("UPDATE agent.action SET revert_at = now() - interval '1 minute'");
        sweep();
        assertThat(state()).isEqualTo("REVERTED");
        assertThat(db.queryForObject("SELECT reverted_at IS NOT NULL FROM agent.action", Boolean.class)).isTrue();
    }

    @Test
    void anUnansweredRecommendationExpiresAndTheAgentIsTold() throws Exception {
        cycle("RECOMMEND", "RUNNING");
        recommend(0.5);
        cycle("RECOMMEND", "AWAITING_APPROVAL");
        db.update("UPDATE agent.recommendation SET expires_at = now() - interval '1 minute'");
        decide("APPROVED").andExpect(status().isConflict());
        assertThat(S5).isEmpty();
        sweep();
        assertThat(state()).isEqualTo("EXPIRED");
        assertThat(json.readTree(S5.getLast().body()).path("decision").asString()).isEqualTo("EXPIRED");
        act().andExpect(jsonPath("$.blocked_reasons[0]").value("EXPIRED"));
    }

    @Test
    void anApprovalTheAgentDidNotHearIsRepeated() throws Exception {
        cycle("RECOMMEND", "AWAITING_APPROVAL");
        recommend(0.5);
        s5Status = 503;
        decide("APPROVED").andExpect(status().isOk());
        s5Status = 202;
        sweep();
        assertThat(S5).hasSize(2);
        assertThat(json.readTree(S5.getLast().body()).path("decision").asString()).isEqualTo("APPROVED");
    }

    // ------------------------------------------------------------------ the safety policy

    @ParameterizedTest
    @CsvSource({"KILL_SWITCH", "AUTONOMY_OFF", "OUT_OF_CATALOGUE", "OUT_OF_BOUNDS", "RATE_LIMIT", "CONCURRENCY_LIMIT", "OUT_OF_DISTRIBUTION", "OTHER_BUILDING", "OTHER_ACTIONS", "NO_SCENARIO"})
    void eachRuleBlocksAnApprovedAction(String rule) throws Exception {
        cycle("RECOMMEND", "AWAITING_APPROVAL");
        double value = rule.equals("OUT_OF_BOUNDS") ? 1.5 : 0.5;
        scenario = scenario(value, true, "b-x");
        recommend(value);
        decide("APPROVED").andExpect(status().isOk());
        switch (rule) {
            case "KILL_SWITCH" -> db.update("INSERT INTO agent.autonomy_policy (building_id, kill_switch) VALUES ('b-x', true)");
            case "AUTONOMY_OFF" -> mode("z-1", "OFF");
            case "OUT_OF_CATALOGUE" -> db.update("INSERT INTO agent.zone_policy (zone_id, allowed_actions) VALUES ('z-1', '{NO_ACTION}')");
            case "RATE_LIMIT" -> {
                earlierAction("now()");
                earlierAction("now()");
            }
            case "CONCURRENCY_LIMIT" -> earlierAction("NULL");
            case "OUT_OF_DISTRIBUTION" -> scenario = scenario(value, false, "b-x");
            case "OTHER_BUILDING" -> scenario = scenario(value, true, "b-y");
            case "OTHER_ACTIONS" -> scenario = scenario(0.8, true, "b-x");
            case "NO_SCENARIO" -> scenario = null;
            default -> { }
        }
        String expected = rule.startsWith("OTHER") || rule.equals("NO_SCENARIO") ? "OUT_OF_DISTRIBUTION" : rule;
        String answer = act().andExpect(status().isOk()).andExpect(jsonPath("$.status").value("BLOCKED")).andExpect(jsonPath("$.action_id").isEmpty())
                .andReturn().getResponse().getContentAsString();
        assertThat(json.readTree(answer).path("blocked_reasons").toString()).isEqualTo("[\"" + expected + "\"]");
        assertThat(state()).isEqualTo("BLOCKED");
        assertThat(audited("agent.action_blocked")).isEqualTo(1);
        assertThat(db.queryForObject("SELECT count(*) FROM ops.outbox WHERE event_type LIKE '%action.applied%'", Integer.class)).isZero();
    }

    @Test
    void withoutAnOperatorOnlyWhereCycleAndZoneMayActAlone() throws Exception {
        cycle("AUTO_WITHIN_LIMITS", "RUNNING");
        recommend(0.5);
        act().andExpect(jsonPath("$.blocked_reasons[0]").value("NOT_APPROVED"));       // the zone is in RECOMMEND
        db.update("UPDATE agent.recommendation SET status = 'PENDING'");
        mode("z-1", "AUTO_WITHIN_LIMITS");
        act().andExpect(jsonPath("$.status").value("APPLIED"));
        assertThat(event("action.applied").path("approved_by").isNull()).isTrue();
    }

    @Test
    void lightsGoOffWithoutASimulationButOnlyWhereTheyAreMeasured() throws Exception {
        String lights = "[{\"zone_id\":\"z-1\",\"action_type\":\"LIGHTING_OFF\",\"duration_min\":60}]";
        scenario = null;
        cycle("RECOMMEND", "RUNNING");
        recommend(lights, "null");
        decide("APPROVED");
        act().andExpect(jsonPath("$.blocked_reasons[0]").value("OUT_OF_CATALOGUE"));
        db.update("INSERT INTO core.dataset (id, name, status) VALUES ('lit', 'lit', 'READY')");
        db.update("INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column) "
                + "VALUES ('b-x', 'z-1', 'lit', 'lighting_power', 'kW', 'meter', 'light')");
        db.update("UPDATE agent.recommendation SET status = 'APPROVED'");
        act().andExpect(jsonPath("$.status").value("APPLIED"));
        assertThat(event("action.applied").path("actions").get(0).path("action_type").asString()).isEqualTo("LIGHTING_OFF");
    }

    @Test
    void aScheduleRunsUntilItsLastBlockEndsAndNotLongerThanADay() throws Exception {
        for (int offset : new int[] {1260, 720}) {
            String day = "[{\"zone_id\":\"z-1\",\"action_type\":\"HVAC_REDUCE\",\"value\":0.5,\"start_offset_min\":0,\"duration_min\":240},"
                    + "{\"zone_id\":\"z-1\",\"action_type\":\"HVAC_REDUCE\",\"value\":0.75,\"start_offset_min\":" + offset + ",\"duration_min\":240}]";
            scenario = "{\"scenario_id\":\"" + SCENARIO + "\",\"building_id\":\"b-x\",\"in_distribution\":true,\"actions\":" + day + "}";
            db.update("DELETE FROM agent.recommendation");
            cycle("RECOMMEND", "RUNNING");
            recommend(day, "{\"energy_kwh\":3.0,\"cost\":0.2,\"currency\":\"CHF\"}");
            decide("APPROVED");
            if (offset == 1260) {           // ends after 25 hours
                act().andExpect(jsonPath("$.blocked_reasons[0]").value("OUT_OF_BOUNDS"));
            } else {
                act().andExpect(jsonPath("$.status").value("APPLIED"));
            }
        }
        assertThat(db.queryForObject("SELECT extract(epoch FROM revert_at - applied_at)::int / 60 FROM agent.action", Integer.class)).isEqualTo(960);
        mvc.perform(get("/api/v1/agent/cycles/" + CYCLE).with(viewer())).andExpect(jsonPath("$.recommendation.expected_savings.cost").value(0.2))
                .andExpect(jsonPath("$.scope").value("HVAC"));
    }

    @Test
    void anActionNeedsItsOwnCycleAndAKnownRecommendation() throws Exception {
        act().andExpect(status().isNotFound());
        recommend(0.5).andExpect(status().isBadRequest());      // no such cycle
        cycle("RECOMMEND", "RUNNING");
        recommend(0.5);
        mvc.perform(send(post("/internal/agent/actions"), "{\"recommendation_id\":\"" + REC + "\",\"cycle_id\":\"" + SCENARIO + "\"}").with(agent()))
                .andExpect(status().isConflict());
        decide("REJECTED").andExpect(status().isOk());
        act().andExpect(status().isConflict());
        mvc.perform(send(post("/internal/agent/outcomes"), "{\"action_id\":\"" + REC + "\"}").with(agent())).andExpect(status().isNotFound());
    }

    // ------------------------------------------------------------------ the policy

    @Test
    void anOperatorSetsModesAndOnlyAnAdminLimits() throws Exception {
        mvc.perform(send(put("/api/v1/agent/policy"), "{\"building_id\":\"b-x\",\"zones\":[{\"zone_id\":\"z-1\",\"autonomy_mode\":\"AUTO_WITHIN_LIMITS\"}]}")
                .with(operator())).andExpect(status().isOk()).andExpect(jsonPath("$.zones[0].autonomy_mode").value("AUTO_WITHIN_LIMITS"))
                .andExpect(jsonPath("$.zones[1].autonomy_mode").value("RECOMMEND"));
        for (String limit : List.of("\"kill_switch\":true", "\"max_concurrent_actions\":5", "\"zones\":[{\"zone_id\":\"z-1\",\"hard_t_max_degc\":30}]")) {
            mvc.perform(send(put("/api/v1/agent/policy"), "{\"building_id\":\"b-x\"," + limit + "}").with(operator())).andExpect(status().isForbidden());
            mvc.perform(send(put("/api/v1/agent/policy"), "{\"building_id\":\"b-x\"," + limit + "}").with(admin())).andExpect(status().isOk());
        }
        mvc.perform(get("/api/v1/agent/policy?building_id=b-x").with(viewer())).andExpect(jsonPath("$.kill_switch").value(true))
                .andExpect(jsonPath("$.max_concurrent_actions").value(5)).andExpect(jsonPath("$.zones[0].hard_t_max_degc").value(30.0))
                .andExpect(jsonPath("$.zones[0].autonomy_mode").value("AUTO_WITHIN_LIMITS"));
        for (String wrong : List.of("\"kill_switch\":\"no\"", "\"max_concurrent_actions\":-1", "\"zones\":[{\"zone_id\":\"z-9\"}]",
                "\"zones\":[{\"zone_id\":\"z-1\",\"autonomy_mode\":\"FREE\"}]", "\"zones\":[{\"zone_id\":\"z-1\",\"hard_t_min_degc\":35}]",
                "\"zones\":[{\"zone_id\":\"z-1\",\"allowed_actions\":[\"OPEN_WINDOW\"]}]")) {
            mvc.perform(send(put("/api/v1/agent/policy"), "{\"building_id\":\"b-x\"," + wrong + "}").with(admin())).andExpect(status().isBadRequest());
        }
        assertThat(audited("agent.policy_changed")).isEqualTo(4);
    }

    // ------------------------------------------------------------------ experiments

    @Test
    void anExperimentTakesOverItsJobsResultOnce() throws Exception {
        String job = "44444444-4444-4444-8444-444444444444";
        db.update("INSERT INTO ops.job (id, job_type, status, payload) VALUES (?::uuid, 'agent.experiment', 'RUNNING', '{}')", job);
        s5Body = "{\"job_id\":\"" + job + "\",\"status\":\"QUEUED\"}";
        String body = """
                {"name":"Week","building_id":"b-x","period":{"start":"2020-08-17T00:00:00Z","end":"2020-08-24T00:00:00Z"},
                 "environment":"DATA_DRIVEN_TWIN","policies":["RULE_BASED"],"weight_sets":[{"alpha":0.6,"beta":0.3,"gamma":0.1}]}""";
        String made = mvc.perform(send(post("/api/v1/experiments"), body).header("Idempotency-Key", "k").with(researcher())).andExpect(status().isAccepted())
                .andExpect(jsonPath("$.status").value("RUNNING")).andExpect(jsonPath("$.policies[0]").value("RULE_BASED")).andReturn().getResponse().getContentAsString();
        String id = json.readTree(made).path("id").asString();
        assertThat(json.readTree(S5.getFirst().body()).path("experiment_id").asString()).isEqualTo(id);
        assertThat(json.readTree(S5.getFirst().body()).has("name")).isFalse();
        mvc.perform(send(post("/api/v1/experiments"), body).header("Idempotency-Key", "k").with(researcher())).andExpect(jsonPath("$.id").value(id));
        assertThat(S5).hasSize(1);

        db.update("UPDATE ops.job SET status = 'SUCCEEDED', result = ?::jsonb", """
                {"experiment_id":"%s","environment":"DATA_DRIVEN_TWIN","metrics":[{"policy":"RULE_BASED","weights":{"alpha":0.6,"beta":0.3,"gamma":0.1},
                 "energy_kwh":12.5,"response_time_ms_p95":null}]}""".formatted(id));
        for (int i = 0; i < 2; i++) {
            mvc.perform(get("/api/v1/experiments/" + id).with(viewer())).andExpect(jsonPath("$.status").value("SUCCEEDED"))
                    .andExpect(jsonPath("$.result.metrics[0].energy_kwh").value(12.5));
        }
        mvc.perform(get("/api/v1/experiments").with(viewer())).andExpect(jsonPath("$.experiments.length()").value(1));
        assertThat(db.queryForObject("SELECT value FROM exp.metric WHERE metric = 'energy_kwh'", Double.class)).isEqualTo(12.5);
        assertThat(db.queryForObject("SELECT count(*) FROM exp.metric", Integer.class)).isEqualTo(1);
        mvc.perform(get("/api/v1/experiments/nothing").with(viewer())).andExpect(status().isNotFound());
    }

    // ------------------------------------------------------------------ helpers

    /** The agent's service token as the internal chain reads it: scopes only. */
    private static RequestPostProcessor agent() {
        return jwt().jwt(j -> j.subject("service-account-bm-agentic-ai")).authorities(new SimpleGrantedAuthority("SCOPE_agent:recommend"));
    }

    private static MockHttpServletRequestBuilder send(MockHttpServletRequestBuilder request, String body) {
        return request.contentType(MediaType.APPLICATION_JSON).content(body);
    }

    private static String actions(double value) {
        return "[{\"zone_id\":\"z-1\",\"action_type\":\"HVAC_REDUCE\",\"value\":" + value + ",\"start_offset_min\":0,\"duration_min\":60}]";
    }

    private static String scenario(double value, boolean inRange, String building) {
        return "{\"scenario_id\":\"" + SCENARIO + "\",\"building_id\":\"" + building + "\",\"in_distribution\":" + inRange + ",\"actions\":" + actions(value) + "}";
    }

    private void cycle(String mode, String state) throws Exception {
        mvc.perform(send(put("/internal/agent/cycles/" + CYCLE), """
                {"cycle_id":"%s","building_id":"b-x","trigger":{"type":"OPERATOR","ref":null},"policy":"AGENTIC","autonomy_mode":"%s","status":"%s",
                 "weights":{"alpha":0.6,"beta":0.3,"gamma":0.1},"simulation_time":"2020-08-17T10:00:00Z","started_at":"2026-12-30T10:00:00Z",
                 "steps":[{"node":"observe","summary":"state read","duration_ms":12,"llm":null,"error":null}]}""".formatted(CYCLE, mode, state)).with(agent()))
                .andExpect(status().isNoContent());
    }

    private ResultActions recommend(double value) throws Exception {
        return mvc.perform(send(post("/internal/agent/recommendations"), """
                {"id":"%s","cycle_id":"%s","actions":%s,"expected_saving_pct":10.0,"expected_comfort":{"pmv_max":0.4},"rationale":"The rooms are empty",
                 "evidence":{"scenario_id":"%s"}}""".formatted(REC, CYCLE, actions(value), SCENARIO)).with(agent()));
    }

    private ResultActions recommend(String actions, String savings) throws Exception {
        return mvc.perform(send(post("/internal/agent/recommendations"), """
                {"id":"%s","cycle_id":"%s","actions":%s,"expected_saving_pct":10.0,"expected_savings":%s,"rationale":"x",
                 "evidence":{"scenario_id":%s}}""".formatted(REC, CYCLE, actions, savings, scenario == null ? "null" : "\"" + SCENARIO + "\"")).with(agent()))
                .andExpect(status().isCreated());
    }

    private ResultActions decide(String decision) throws Exception {
        return mvc.perform(send(post("/api/v1/agent/recommendations/" + REC + "/decision"), "{\"decision\":\"" + decision + "\",\"note\":\"fine\"}").with(operator()));
    }

    private ResultActions act() throws Exception {
        return mvc.perform(send(post("/internal/agent/actions"), "{\"recommendation_id\":\"" + REC + "\",\"cycle_id\":\"" + CYCLE + "\"}").with(agent()));
    }

    private void sweep() {
        ReflectionTestUtils.invokeMethod(context.getBean("actionService"), "sweep");
    }

    private void mode(String zone, String mode) {
        db.update("INSERT INTO agent.zone_policy (zone_id, autonomy_mode) VALUES (?, ?)", zone, mode);
    }

    /** An action of the same zone applied a moment ago; it still runs when reverted is NULL. */
    private void earlierAction(String reverted) {
        UUID r = UUID.randomUUID();
        db.update("INSERT INTO agent.recommendation (id, cycle_id, actions, expected_saving_pct, rationale, evidence, expires_at, status) "
                + "VALUES (?, ?::uuid, ?::jsonb, 5, '', '{}', now(), 'APPLIED')", r, CYCLE, actions(0.5));
        db.update("INSERT INTO agent.action (id, recommendation_id, target, applied_at, revert_at, reverted_at) VALUES (gen_random_uuid(), ?, 'SIMULATION', now(), "
                + "now() + interval '1 hour', " + reverted + ")", r);
    }

    private String state() {
        return db.queryForObject("SELECT status FROM agent.recommendation WHERE id = ?::uuid", String.class, REC);
    }

    private int audited(String action) {
        return db.queryForObject("SELECT count(*) FROM audit.audit_log WHERE action = ?", Integer.class, action);
    }

    /** The data of the only event of this type, checked against its contract. */
    private JsonNode event(String name) throws IOException {
        String data = db.queryForObject("SELECT payload::text FROM ops.outbox WHERE event_type = ?", String.class, "ai.buildingmind." + name + ".v1");
        String schema = Files.readString(Path.of("../contracts/events", name + ".v1.schema.json"));
        assertThat(JsonSchemaFactory.getInstance(SpecVersion.VersionFlag.V202012).getSchema(schema).validate(data, InputFormat.JSON)).isEmpty();
        return json.readTree(data);
    }
}

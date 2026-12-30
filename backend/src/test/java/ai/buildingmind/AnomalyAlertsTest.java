package ai.buildingmind;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.BooleanSupplier;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.MediaType;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.web.servlet.MvcResult;

import com.networknt.schema.JsonSchemaFactory;
import com.networknt.schema.InputFormat;
import com.networknt.schema.SpecVersion;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.patch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/**
 * Anomaly alerts from the outbox to the browser and to S5, and the S3 facade, against stubs of Keycloak's token
 * endpoint, S3 and S5. Token handling and error mapping are ServiceClient's: OccupancyComfortFacadeTest.
 */
class AnomalyAlertsTest extends IntegrationTestBase {

    record Call(String method, String uri, String authorization, String idempotencyKey, String body) {
    }

    static final HttpServer STUB;
    static final List<Call> S3 = new CopyOnWriteArrayList<>();
    static final List<Call> S5 = new CopyOnWriteArrayList<>();
    static volatile int s3Status;
    static volatile String s3Body;
    static volatile int s5Failures;

    static {
        try {
            STUB = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        STUB.createContext("/token", ex -> send(ex, 200, "{\"access_token\":\"tok-"
                + (new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8).contains("agent") ? "s5" : "s3")
                + "\",\"token_type\":\"Bearer\",\"expires_in\":300}"));
        STUB.createContext("/v1/anomalies", ex -> {
            S3.add(call(ex));
            send(ex, s3Status, s3Body);
        });
        STUB.createContext("/v1/cycles", ex -> {
            S5.add(call(ex));
            boolean fail = s5Failures-- > 0;
            send(ex, fail ? 503 : 202, fail ? "{}" : "{\"cycle_id\":\"c-1\",\"status\":\"RUNNING\"}");
        });
        STUB.setExecutor(java.util.concurrent.Executors.newCachedThreadPool());
        STUB.start();
    }

    @DynamicPropertySource
    static void services(DynamicPropertyRegistry registry) {
        String base = "http://127.0.0.1:" + STUB.getAddress().getPort();
        registry.add("spring.security.oauth2.client.provider.keycloak.token-uri", () -> base + "/token");
        registry.add("spring.security.oauth2.client.registration.anomaly-detection.client-secret", () -> "s3cret");
        registry.add("spring.security.oauth2.client.registration.agentic-ai.client-secret", () -> "s3cret");
        registry.add("bm.services.anomaly-detection.url", () -> base);
        registry.add("bm.services.agentic-ai.url", () -> base);
        registry.add("bm.events.relay-enabled", () -> "true");
        registry.add("bm.events.ticket-ttl", () -> "2s");
        registry.add("bm.events.heartbeat", () -> "200ms");
        registry.add("bm.agent.retry-delay", () -> "50ms");
    }

    @Autowired
    JsonMapper json;

    @BeforeEach
    void reset() {
        S3.clear();
        S5.clear();
        s3Status = 200;
        s3Body = "{\"events\":[]}";
        s5Failures = 0;
    }

    // ------------------------------------------------------------------ facade

    static final String DETECT = "{\"building_id\":\"b-dfab\",\"window\":{\"start\":\"2022-07-15T00:00:00Z\",\"end\":\"2022-07-16T00:00:00Z\"}}";

    @Test
    void detectionPassesThroughAndALongWindowAnswersWithTheBackendsJob() throws Exception {
        mvc.perform(post("/api/v1/anomalies/detect").with(researcher()).contentType(MediaType.APPLICATION_JSON).content(DETECT))
                .andExpect(status().isOk()).andExpect(jsonPath("$.events").isArray());
        assertThat(json.readTree(S3.getFirst().body())).isEqualTo(json.readTree(DETECT));
        assertThat(S3.getFirst().authorization()).isEqualTo("Bearer tok-s3");
        s3Status = 202;
        s3Body = "{\"job_id\":\"j-7\",\"status\":\"QUEUED\"}";
        mvc.perform(post("/api/v1/anomalies/detect").with(researcher()).contentType(MediaType.APPLICATION_JSON).content(DETECT))
                .andExpect(status().isAccepted()).andExpect(header().string("Location", "/api/v1/jobs/j-7"))
                .andExpect(jsonPath("$.job_id").value("j-7"));
        mvc.perform(post("/api/v1/anomalies/detect").with(viewer()).contentType(MediaType.APPLICATION_JSON).content(DETECT))
                .andExpect(status().isForbidden());
    }

    @Test
    void theListSendsOnlyTheFiltersThatWereGiven() throws Exception {
        mvc.perform(get("/api/v1/anomalies").param("building_id", "b-dfab").with(viewer())).andExpect(status().isOk());
        mvc.perform(get("/api/v1/anomalies").param("building_id", "b-dfab").param("status", "OPEN").param("limit", "5")
                .param("since", "2022-07-15T00:00:00+00:00").param("zone_id", "z&limit=500").with(viewer())).andExpect(status().isOk());
        assertThat(S3.get(0).uri()).isEqualTo("/v1/anomalies?building_id=b-dfab");
        assertThat(S3.get(1).uri()).isEqualTo("/v1/anomalies?building_id=b-dfab&status=OPEN"
                + "&since=2022-07-15T00%3A00%3A00%2B00%3A00&zone_id=z%26limit%3D500&limit=5");
        mvc.perform(get("/api/v1/anomalies").with(viewer())).andExpect(status().isBadRequest());
        mvc.perform(get("/api/v1/anomalies").param("building_id", "b-dfab")).andExpect(status().isUnauthorized());
    }

    @Test
    void onlyAnOperatorChangesTheStatusAndItIsAudited() throws Exception {
        s3Body = "{\"id\":\"a-1\",\"status\":\"ACKNOWLEDGED\"}";
        String change = "{\"status\":\"ACKNOWLEDGED\",\"note\":\"seen\"}";
        mvc.perform(patch("/api/v1/anomalies/a-1").with(researcher()).contentType(MediaType.APPLICATION_JSON).content(change))
                .andExpect(status().isForbidden());
        assertThat(S3).isEmpty();
        mvc.perform(patch("/api/v1/anomalies/a-1").with(operator()).contentType(MediaType.APPLICATION_JSON).content(change))
                .andExpect(status().isOk()).andExpect(jsonPath("$.status").value("ACKNOWLEDGED"));
        assertThat(S3.getFirst().method() + " " + S3.getFirst().uri()).isEqualTo("PATCH /v1/anomalies/a-1");
        assertThat(db.queryForObject("SELECT detail ->> 'status' FROM audit.audit_log WHERE action = 'anomaly.status_changed' "
                + "AND user_id = 'operator'", String.class)).isEqualTo("ACKNOWLEDGED");
        mvc.perform(get("/api/v1/anomalies/a-1").with(viewer())).andExpect(status().isOk()).andExpect(jsonPath("$.id").value("a-1"));
        s3Status = 409;
        s3Body = "{\"status\":409,\"code\":\"CONFLICT\",\"detail\":\"Anomaly 'a-1' is RESOLVED\"}";
        mvc.perform(patch("/api/v1/anomalies/a-1").with(operator()).contentType(MediaType.APPLICATION_JSON).content(change))
                .andExpect(status().isConflict()).andExpect(jsonPath("$.detail").value("Anomaly 'a-1' is RESOLVED"));
        assertThat(db.queryForObject("SELECT count(*) FROM audit.audit_log WHERE action = 'anomaly.status_changed'", Integer.class))
                .isEqualTo(1);
    }

    // ------------------------------------------------------------------ stream

    @Test
    void anAlertReachesEveryStreamOfItsBuildingAsAValidCloudEvent() throws Exception {
        MvcResult all = open("");
        MvcResult dfab = open("&building_id=b-dfab");
        MvcResult umar = open("&building_id=b-umar");
        String id = emit("b-dfab", null, "LOW");
        await(() -> body(all).contains(id) && body(dfab).contains(id));
        assertThat(body(all)).contains("id:" + id);
        String data = body(all).lines().filter(l -> l.startsWith("data:")).findFirst().orElseThrow().substring(5);
        assertValid("cloudevent.schema.json", data);
        JsonNode event = json.readTree(data);
        assertThat(event.path("dataschema").asString("")).isEqualTo("anomaly.detected.v1.schema.json");
        assertValid(event.path("dataschema").asString(""), event.path("data").toString());
        await(() -> unpublished() == 0);
        await(() -> body(umar).contains("keep-alive"));
        assertThat(body(umar)).doesNotContain(id);
        assertThat(S5).isEmpty();   // LOW starts no cycle
    }

    @Test
    void aTicketWorksOnceAndExpires() throws Exception {
        String ticket = ticket();
        mvc.perform(get("/api/v1/events/stream?ticket=" + ticket)).andExpect(request().asyncStarted());
        mvc.perform(get("/api/v1/events/stream?ticket=" + ticket)).andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.code").value("UNAUTHORIZED"));
        mvc.perform(get("/api/v1/events/stream?ticket=guess")).andExpect(status().isUnauthorized());
        mvc.perform(get("/api/v1/events/stream")).andExpect(status().isBadRequest());
        mvc.perform(post("/api/v1/events/ticket")).andExpect(status().isUnauthorized());
        String late = ticket();
        Thread.sleep(2100);
        mvc.perform(get("/api/v1/events/stream?ticket=" + late)).andExpect(status().isUnauthorized());
    }

    @Test
    void manyWaitingEventsAreAllDeliveredInOrder() throws Exception {
        MvcResult stream = open("");
        db.execute("""
                INSERT INTO ops.outbox (event_id, event_type, source, payload)
                SELECT gen_random_uuid(), 'ai.buildingmind.job.updated.v1', '/backend', jsonb_build_object('n', n)
                  FROM generate_series(1, 230) n
                """);
        await(() -> unpublished() == 0 && body(stream).contains("\"n\":230}"));
        List<Integer> seen = body(stream).lines().filter(l -> l.startsWith("data:"))
                .map(l -> json.readTree(l.substring(5)).path("data").path("n").asInt()).toList();
        assertThat(seen).hasSize(230).isSorted();
    }

    // ------------------------------------------------------------------ S5

    @ParameterizedTest
    @ValueSource(strings = {"HIGH", "CRITICAL"})
    void aSevereAnomalyStartsOneCycle(String severity) throws Exception {
        s5Failures = 2;   // two failures are retried
        String id = emit("b-dfab", null, severity);
        await(() -> S5.size() == 3 && unpublished() == 0);
        Thread.sleep(150);
        assertThat(S5).hasSize(3).allSatisfy(c -> {
            assertThat(c.idempotencyKey()).isEqualTo(id);
            assertThat(c.authorization()).isEqualTo("Bearer tok-s5");
        });
        JsonNode cycle = json.readTree(S5.getLast().body());
        assertThat(cycle).isEqualTo(json.readTree("""
                {"building_id":"b-dfab","trigger":{"type":"ANOMALY","ref":"a-%s"},"policy":"AGENTIC","autonomy_mode":"RECOMMEND",
                 "weights":{"alpha":0.6,"beta":0.3,"gamma":0.1},"simulation_time":null,"experiment_run_id":null}
                """.formatted(id)));
    }

    @ParameterizedTest
    @CsvSource({"true,RECOMMEND", "false,OFF"})
    void theKillSwitchAndAnOffZoneStartNoCycle(boolean killSwitch, String mode) throws Exception {
        db.update("INSERT INTO core.building (id, name, timezone) VALUES ('b-x', 'X', 'UTC')");
        db.update("INSERT INTO core.zone (id, building_id, code) VALUES ('z-x', 'b-x', 'X')");
        db.update("INSERT INTO agent.autonomy_policy (building_id, kill_switch) VALUES ('b-x', ?)", killSwitch);
        db.update("INSERT INTO agent.zone_policy (zone_id, autonomy_mode) VALUES ('z-x', ?)", mode);
        emit("b-x", "z-x", "HIGH");
        String other = emit("b-dfab", null, "HIGH");   // sent after it, by the same single sender
        await(() -> S5.size() == 1);
        assertThat(S5.getFirst().idempotencyKey()).isEqualTo(other);
    }

    // ------------------------------------------------------------------ helpers

    /** As S3's bm_common.outbox.emit writes it. */
    private String emit(String building, String zone, String severity) {
        String id = UUID.randomUUID().toString();
        var data = json.createObjectNode().put("anomaly_id", "a-" + id).put("building_id", building).put("zone_id", zone)
                .put("anomaly_type", "EMPTY_ROOM_LOAD").put("severity", severity).put("started_at", "2022-07-15T02:00:00Z")
                .put("deviation_pct", 41.7).put("wasted_kwh", 3.4).put("summary", "Energy use stayed high");
        db.update("INSERT INTO ops.outbox (event_id, event_type, source, subject, payload, traceparent) VALUES (?::uuid, "
                + "'ai.buildingmind.anomaly.detected.v1', '/anomaly-detection', ?, ?::jsonb, ?)", id, zone == null ? building : zone,
                data.toString(), "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01");
        return id;
    }

    private String ticket() throws Exception {
        String body = mvc.perform(post("/api/v1/events/ticket").with(viewer())).andExpect(status().isCreated())
                .andExpect(jsonPath("$.expires_at").isString()).andReturn().getResponse().getContentAsString();
        return json.readTree(body).path("ticket").asString("");
    }

    private MvcResult open(String filter) throws Exception {
        MvcResult stream = mvc.perform(get("/api/v1/events/stream?ticket=" + ticket() + filter))
                .andExpect(request().asyncStarted()).andReturn();
        await(() -> body(stream).contains("connected"));
        return stream;
    }

    private static String body(MvcResult stream) {
        return new String(stream.getResponse().getContentAsByteArray(), StandardCharsets.UTF_8);
    }

    private int unpublished() {
        return db.queryForObject("SELECT count(*) FROM ops.outbox WHERE published_at IS NULL", Integer.class);
    }

    private static void await(BooleanSupplier condition) throws InterruptedException {
        long end = System.nanoTime() + Duration.ofSeconds(8).toNanos();
        while (!condition.getAsBoolean()) {
            assertThat(System.nanoTime()).as("condition not met within 8 s").isLessThan(end);
            Thread.sleep(20);
        }
    }

    private static void assertValid(String schema, String document) throws IOException {
        String text = Files.readString(Path.of("../contracts/events", schema));
        assertThat(JsonSchemaFactory.getInstance(SpecVersion.VersionFlag.V202012).getSchema(text)
                .validate(document, InputFormat.JSON)).isEmpty();
    }

    private static Call call(HttpExchange ex) throws IOException {
        return new Call(ex.getRequestMethod(), ex.getRequestURI().toString(), ex.getRequestHeaders().getFirst("Authorization"),
                ex.getRequestHeaders().getFirst("Idempotency-Key"),
                new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
    }

    private static void send(HttpExchange ex, int status, String body) throws IOException {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", status < 400 ? "application/json" : "application/problem+json");
        ex.sendResponseHeaders(status, bytes.length);
        ex.getResponseBody().write(bytes);
        ex.close();
    }
}

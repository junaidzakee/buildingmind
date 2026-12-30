package ai.buildingmind;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.MediaType;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.web.servlet.request.MockHttpServletRequestBuilder;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import tools.jackson.databind.json.JsonMapper;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/**
 * The four S4 routes against stubs of Keycloak's token endpoint and of S4. Token renewal, timeouts and crafted
 * path values are the shared ServiceClient's and are tested in OccupancyComfortFacadeTest.
 */
class TwinFacadeTest extends IntegrationTestBase {

    static final HttpServer STUB;
    static final List<String> SCOPES = new CopyOnWriteArrayList<>();
    static final List<Map<String, String>> S4_REQUESTS = new CopyOnWriteArrayList<>();
    static volatile int s4Status = 200;
    static volatile String s4Body = "";

    static {
        try {
            STUB = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        STUB.createContext("/token", ex -> {
            SCOPES.add(java.net.URLDecoder.decode(read(ex), StandardCharsets.UTF_8));
            send(ex, 200, "{\"access_token\":\"twin-token\",\"token_type\":\"Bearer\",\"expires_in\":300}");
        });
        STUB.createContext("/v1/", ex -> {
            S4_REQUESTS.add(Map.of("authorization", String.valueOf(ex.getRequestHeaders().getFirst("Authorization")),
                    "method", ex.getRequestMethod(), "uri", ex.getRequestURI().toString(), "body", read(ex)));
            send(ex, s4Status, s4Body);
        });
        STUB.start();
    }

    @DynamicPropertySource
    static void services(DynamicPropertyRegistry registry) {
        String base = "http://127.0.0.1:" + STUB.getAddress().getPort();
        registry.add("spring.security.oauth2.client.provider.keycloak.token-uri", () -> base + "/token");
        registry.add("spring.security.oauth2.client.registration.digital-twin.client-secret", () -> "s3cret");
        registry.add("bm.services.digital-twin.url", () -> base);
    }

    @Autowired
    JsonMapper json;

    @BeforeEach
    void resetStub() {
        S4_REQUESTS.clear();
        s4Status = 200;
        s4Body = "{\"scenario_id\":\"s-1\",\"delta\":{\"energy_kwh\":-0.5313,\"energy_pct\":null}}";
    }

    static final String SCENARIO = """
            {"building_id":"b-dfab","start":"2020-07-15T08:00:00Z","horizon_min":120,
             "actions":[{"zone_id":"z-dfab-474","action_type":"SET_SETPOINT","value":24.0,"duration_min":60}]}
            """;
    static final String BATCH = """
            {"building_id":"b-dfab","start":"2020-07-15T08:00:00Z","horizon_min":120,
             "candidates":[{"candidate_id":"c1","actions":[]}]}
            """;

    record Route(String name, String method, String uri, String body, boolean researcherOnly,
                 java.util.function.Supplier<MockHttpServletRequestBuilder> request) {
        @Override
        public String toString() {
            return name;
        }
    }

    static Route post_(String name, String path, String uri, String body) {
        return new Route(name, "POST", uri, body, true, () -> post(path).contentType(MediaType.APPLICATION_JSON).content(body));
    }

    static List<Route> routes() {
        return List.of(
                new Route("state now", "GET", "/v1/twin/state?building_id=b-dfab", "", false,
                        () -> get("/api/v1/twin/state").param("building_id", "b-dfab")),
                new Route("state then", "GET", "/v1/twin/state?building_id=b-dfab&at=2020-07-15T08%3A00%3A00Z", "", false,
                        () -> get("/api/v1/twin/state").param("building_id", "b-dfab").param("at", "2020-07-15T08:00:00Z")),
                new Route("stored scenario", "GET", "/v1/twin/scenarios/s-1", "", false, () -> get("/api/v1/twin/scenarios/s-1")),
                post_("scenario", "/api/v1/twin/scenarios", "/v1/twin/scenarios", SCENARIO),
                post_("batch", "/api/v1/twin/scenarios/batch", "/v1/twin/scenarios:batch", BATCH));
    }

    @ParameterizedTest
    @MethodSource("routes")
    void theAnswerIsPassedThroughWithTheBackendsOwnToken(Route route) throws Exception {
        mvc.perform(route.request().get().with(researcher())).andExpect(status().isOk())
                .andExpect(jsonPath("$.delta.energy_kwh").value(-0.5313))
                .andExpect(jsonPath("$.delta.energy_pct").value(org.hamcrest.Matchers.nullValue()));
        assertThat(S4_REQUESTS).singleElement().satisfies(r -> {
            assertThat(r).containsEntry("method", route.method()).containsEntry("uri", route.uri())
                    .containsEntry("authorization", "Bearer twin-token");
            if (!route.body().isEmpty()) {
                assertThat(json.readTree(r.get("body"))).isEqualTo(json.readTree(route.body()));
            }
        });
        assertThat(SCOPES).isNotEmpty().allSatisfy(s -> assertThat(s).contains("twin:read").contains("twin:simulate"));
    }

    @ParameterizedTest
    @MethodSource("routes")
    void aViewerMayLookButNotSimulateAndAStrangerNeither(Route route) throws Exception {
        mvc.perform(route.request().get().with(viewer())).andExpect(status().is(route.researcherOnly() ? 403 : 200));
        assertThat(S4_REQUESTS).hasSize(route.researcherOnly() ? 0 : 1);
        S4_REQUESTS.clear();
        mvc.perform(route.request().get()).andExpect(status().isUnauthorized());
        assertThat(S4_REQUESTS).isEmpty();
    }

    @ParameterizedTest
    @MethodSource("routes")
    void refusalsKeepTheirReasonAndFailuresAre503(Route route) throws Exception {
        s4Status = 409;
        s4Body = "{\"status\":409,\"code\":\"MODEL_NOT_READY\",\"detail\":\"Building 'b-robod' has no active digital twin\"}";
        mvc.perform(route.request().get().with(researcher())).andExpect(status().isConflict())
                .andExpect(jsonPath("$.code").value("MODEL_NOT_READY"))
                .andExpect(jsonPath("$.detail").value("Building 'b-robod' has no active digital twin"));
        s4Status = 422;
        s4Body = "{\"status\":422,\"code\":\"CAPABILITY_MISSING\",\"detail\":\"no\",\"errors\":[{\"field\":\"actions\",\"message\":\"SET_SETPOINT is not supported\"}]}";
        mvc.perform(route.request().get().with(researcher())).andExpect(status().is(422))
                .andExpect(jsonPath("$.errors[0].message").value("SET_SETPOINT is not supported"));
        s4Status = 503;
        s4Body = "{\"status\":503,\"code\":\"DEPENDENCY_UNAVAILABLE\",\"detail\":\"inner\"}";
        mvc.perform(route.request().get().with(researcher())).andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.detail").value("Digital twin service failed (HTTP 503)"));
    }

    @Test
    void aLargeBatchPointsToItsJob() throws Exception {
        s4Status = 202;
        s4Body = "{\"job_id\":\"3f0c2a52-0f0e-4c39-9d53-6f5c1f1f0a11\",\"status\":\"QUEUED\"}";
        mvc.perform(post("/api/v1/twin/scenarios/batch").with(researcher()).contentType(MediaType.APPLICATION_JSON).content(BATCH))
                .andExpect(status().isAccepted())
                .andExpect(header().string("Location", "/api/v1/jobs/3f0c2a52-0f0e-4c39-9d53-6f5c1f1f0a11"));
    }

    @Test
    void whatIsNotAnObjectIsRefusedHere() throws Exception {
        for (String path : List.of("/api/v1/twin/scenarios", "/api/v1/twin/scenarios/batch")) {
            mvc.perform(post(path).with(researcher()).contentType(MediaType.APPLICATION_JSON).content("[1]"))
                    .andExpect(status().isBadRequest()).andExpect(jsonPath("$.code").value("VALIDATION_FAILED"));
        }
        assertThat(S4_REQUESTS).isEmpty();
    }

    private static String read(HttpExchange ex) throws IOException {
        return new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
    }

    private static void send(HttpExchange ex, int status, String body) throws IOException {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", status < 300 ? "application/json" : "application/problem+json");
        ex.sendResponseHeaders(status, bytes.length);
        ex.getResponseBody().write(bytes);
        ex.close();
    }
}

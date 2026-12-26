package ai.buildingmind;

import java.io.IOException;
import java.io.InputStream;
import java.net.InetSocketAddress;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.stream.Collectors;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.MediaType;
import org.springframework.security.oauth2.client.OAuth2AuthorizedClientService;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.web.servlet.request.MockHttpServletRequestBuilder;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import tools.jackson.databind.json.JsonMapper;

import ai.buildingmind.remote.ServiceClient;
import ai.buildingmind.security.ServiceTokens;
import ai.buildingmind.shared.ApiException;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/**
 * The three S2 routes against stubs of Keycloak's token endpoint and of S2, as ForecastFacadeTest for S1. That the
 * real S2 application answers these requests is tested in ml-services/occupancy-comfort/tests/test_backend_routes.py.
 */
class OccupancyComfortFacadeTest extends IntegrationTestBase {

    static final HttpServer STUB;
    static final List<Map<String, String>> TOKEN_REQUESTS = new CopyOnWriteArrayList<>();
    static final List<Map<String, String>> S2_REQUESTS = new CopyOnWriteArrayList<>();
    static volatile int tokenCounter;
    static volatile int tokenStatus = 200;
    static volatile int s2Status = 200;
    static volatile String s2Body = "";
    static volatile String rejectedToken;
    static volatile int rejectedStatus = 401;
    static volatile long tokenDelayMs;
    static volatile long serviceDelayMs;

    static {
        try {
            STUB = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        STUB.createContext("/token", OccupancyComfortFacadeTest::token);
        STUB.createContext("/v1/", OccupancyComfortFacadeTest::service);
        STUB.setExecutor(java.util.concurrent.Executors.newCachedThreadPool());   // a stalled handler blocks no other test
        STUB.start();
    }

    static String base() {
        return "http://127.0.0.1:" + STUB.getAddress().getPort();
    }

    @DynamicPropertySource
    static void services(DynamicPropertyRegistry registry) {
        registry.add("spring.security.oauth2.client.provider.keycloak.token-uri", () -> base() + "/token");
        registry.add("spring.security.oauth2.client.registration.occupancy-comfort.client-secret", () -> "s3cret");
        registry.add("bm.services.occupancy-comfort.url", OccupancyComfortFacadeTest::base);
        registry.add("bm.services.occupancy-comfort.read-timeout", () -> "1s");
        registry.add("bm.services.token.read-timeout", () -> "1s");
    }

    @Autowired
    OAuth2AuthorizedClientService authorizedClients;
    @Autowired
    ServiceTokens tokens;
    @Autowired
    JsonMapper json;

    @BeforeEach
    void resetStubs() {
        TOKEN_REQUESTS.clear();
        S2_REQUESTS.clear();
        tokenStatus = 200;
        s2Status = 200;
        s2Body = "{\"from\":\"s2\",\"nested\":{\"presence_prob\":0.9665,\"count\":null}}";
        rejectedToken = null;
        rejectedStatus = 401;
        tokenDelayMs = 0;
        serviceDelayMs = 0;
        authorizedClients.removeAuthorizedClient("occupancy-comfort", "bm-backend-service-account");
    }

    static final String REQUEST = """
            {"building_id":"b-robod","zone_ids":["z-robod-room1"],"issue_time":"2021-09-29T04:00:00Z","horizons_min":[60]}
            """;

    /** One S2 route: a new request to the backend, and what must reach S2. */
    record Route(String name, String method, String uri, java.util.function.Supplier<MockHttpServletRequestBuilder> request) {
        @Override
        public String toString() {
            return name;
        }
    }

    static List<Route> routes() {
        return List.of(
                new Route("occupancy", "POST", "/v1/occupancy/predict", () -> post("/api/v1/occupancy/predict")
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST)),
                new Route("comfort forecast", "POST", "/v1/comfort/forecast", () -> post("/api/v1/comfort/forecast")
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST)),
                new Route("zone score", "GET", "/v1/comfort/zones/z-robod-room1/score?start=2021-09-29T00%3A00%3A00Z&end=2021-09-30T00%3A00%3A00Z",
                        () -> get("/api/v1/comfort/zones/z-robod-room1/score").param("start", "2021-09-29T00:00:00Z").param("end", "2021-09-30T00:00:00Z")));
    }

    @ParameterizedTest
    @MethodSource("routes")
    void theAnswerIsPassedThroughWithTheBackendsOwnCachedToken(Route route) throws Exception {
        for (int i = 0; i < 2; i++) {
            mvc.perform(route.request().get().with(viewer())).andExpect(status().isOk())
                    .andExpect(jsonPath("$.from").value("s2"))
                    .andExpect(jsonPath("$.nested.presence_prob").value(0.9665))
                    .andExpect(jsonPath("$.nested.count").value(org.hamcrest.Matchers.nullValue()));
        }
        assertThat(TOKEN_REQUESTS).hasSize(1);
        assertThat(TOKEN_REQUESTS.getFirst()).containsEntry("grant_type", "client_credentials").containsEntry("client", "bm-backend:s3cret");
        assertThat(TOKEN_REQUESTS.getFirst().get("scope").split(" ")).containsExactlyInAnyOrder("occupancy:read", "comfort:evaluate");
        assertThat(S2_REQUESTS).hasSize(2).allSatisfy(r -> {
            assertThat(r).containsEntry("method", route.method()).containsEntry("uri", route.uri())
                    .containsEntry("authorization", "Bearer tok-" + tokenCounter);   // not the user's JWT
            assertThat(r.get("traceparent")).matches("00-[0-9a-f]{32}-[0-9a-f]{16}-01");
            if (route.method().equals("POST")) {
                assertThat(json.readTree(r.get("body"))).isEqualTo(json.readTree(REQUEST));
            }
        });
    }

    @ParameterizedTest
    @ValueSource(ints = {401, 403})
    void aRefusedTokenIsDroppedAndRenewed(int refusal) throws Exception {
        rejectedToken = "Bearer tok-" + (tokenCounter + 1);
        rejectedStatus = refusal;
        mvc.perform(routes().getFirst().request().get().with(viewer())).andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.code").value("DEPENDENCY_UNAVAILABLE"))
                .andExpect(jsonPath("$.detail").value("Occupancy and comfort refused the backend's service token"));
        mvc.perform(routes().getFirst().request().get().with(viewer())).andExpect(status().isOk());
        assertThat(TOKEN_REQUESTS).hasSize(2);
        assertThat(S2_REQUESTS.getLast().get("authorization")).isNotEqualTo(rejectedToken);
    }

    @ParameterizedTest
    @MethodSource("routes")
    void requestProblemsFromS2KeepCodeDetailFieldsAndMissing(Route route) throws Exception {
        for (var problem : List.of(
                Map.of("status", 400, "code", "VALIDATION_FAILED", "detail", "Invalid request", "errors", List.of(Map.of("field", "horizons_min", "message", "unsupported horizon 7"))),
                Map.of("status", 404, "code", "NOT_FOUND", "detail", "Zone 'z-nowhere' not found"),
                Map.of("status", 409, "code", "MODEL_NOT_READY", "detail", "No active occupancy model for building 'b-robod'"),
                Map.of("status", 422, "code", "CAPABILITY_MISSING", "detail", "no zone temperature", "missing", List.of("zone_air_temperature")))) {
            s2Status = (int) problem.get("status");
            s2Body = json.writeValueAsString(problem);
            var answer = mvc.perform(route.request().get().with(viewer())).andExpect(status().is(s2Status))
                    .andExpect(jsonPath("$.code").value(problem.get("code"))).andExpect(jsonPath("$.detail").value(problem.get("detail")));
            if (s2Status == 400) {
                answer.andExpect(jsonPath("$.errors[0].field").value("horizons_min")).andExpect(jsonPath("$.errors[0].message").value("unsupported horizon 7"));
            }
            if (s2Status == 422) {
                answer.andExpect(jsonPath("$.missing[0]").value("zone_air_temperature"));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("routes")
    void aFailingSlowOrSenselessS2Is503(Route route) throws Exception {
        s2Status = 500;
        s2Body = "{\"status\":500,\"code\":\"INTERNAL\",\"detail\":\"boom: secret internals\"}";
        mvc.perform(route.request().get().with(viewer())).andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.code").value("DEPENDENCY_UNAVAILABLE"))
                .andExpect(jsonPath("$.detail").value("Occupancy and comfort service failed (HTTP 500)"));
        s2Status = 200;
        s2Body = "<html>not json";
        mvc.perform(route.request().get().with(viewer())).andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.detail").value("Occupancy and comfort service returned an unusable response"));
        s2Body = "{}";
        serviceDelayMs = 3000;   // read timeout is 1 s in this test
        long start = System.nanoTime();
        mvc.perform(route.request().get().with(viewer())).andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.detail").value("Occupancy and comfort service is unreachable"));
        assertThat(java.time.Duration.ofNanos(System.nanoTime() - start)).isLessThan(java.time.Duration.ofMillis(2500));
    }

    @Test
    void withoutATokenOrAServiceItIs503() throws Exception {
        tokenStatus = 401;   // wrong client secret
        mvc.perform(routes().getFirst().request().get().with(viewer())).andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.detail").value("Occupancy and comfort is unavailable: the backend could not obtain its service token"));
        tokenStatus = 200;
        tokenDelayMs = 3000;
        mvc.perform(routes().getFirst().request().get().with(viewer())).andExpect(status().isServiceUnavailable());
        assertThat(S2_REQUESTS).isEmpty();   // S2 was not called without a token
        tokenDelayMs = 0;
        assertThatThrownBy(() -> client("http://127.0.0.1:1").get("/v1/x", Map.of(), null)).isInstanceOf(ApiException.class)
                .hasMessage("Test service is unreachable");
    }

    @ParameterizedTest
    @MethodSource("routes")
    void aUserMustBeLoggedIn(Route route) throws Exception {
        mvc.perform(route.request().get()).andExpect(status().isUnauthorized());
        assertThat(TOKEN_REQUESTS).isEmpty();
        assertThat(S2_REQUESTS).isEmpty();
    }

    @Test
    void whatIsNotARequestIsRefusedHere() throws Exception {
        for (String path : List.of("/api/v1/occupancy/predict", "/api/v1/comfort/forecast")) {
            mvc.perform(post(path).with(viewer()).contentType(MediaType.APPLICATION_JSON).content("[1]"))
                    .andExpect(status().isBadRequest()).andExpect(jsonPath("$.code").value("VALIDATION_FAILED"));
        }
        mvc.perform(get("/api/v1/comfort/zones/z/score").with(viewer()).param("start", "2021-09-29T00:00:00Z"))
                .andExpect(status().isBadRequest()).andExpect(jsonPath("$.code").value("VALIDATION_FAILED"));
        assertThat(S2_REQUESTS).isEmpty();
    }

    /** Whatever the user sends as zone or time, S2 sees one path segment and two parameters. */
    @ParameterizedTest
    @ValueSource(strings = {"z?start=1&end=2", "z#x", "z&end=2", "../../models", "a/b", "z/score?x=", "a/../../v1/models", "%2e%2e%2f", "z{start}", "zö +"})
    void aCraftedValueDoesNotEscapeItsPlace(String value) throws Exception {
        client(base()).get("/v1/comfort/zones/{zone_id}/score?start={start}&end={end}", Map.of("zone_id", value, "start", value, "end", value), null);
        String uri = S2_REQUESTS.getLast().get("uri");
        assertThat(uri).matches("/v1/comfort/zones/[^/?#&]+/score\\?start=[^/?#&+]+&end=[^/?#&+]+");
        String segment = uri.substring("/v1/comfort/zones/".length(), uri.indexOf("/score?"));
        assertThat(URLDecoder.decode(segment, StandardCharsets.UTF_8)).isEqualTo(value);
        S2_REQUESTS.clear();
        // through the front door: either refused before S2, or the same single segment
        mvc.perform(get("/api/v1/comfort/zones/{z}/score", value).with(viewer()).param("start", value).param("end", value));
        assertThat(S2_REQUESTS).allSatisfy(r -> assertThat(r.get("uri")).matches("/v1/comfort/zones/[^/?#&]+/score\\?start=[^/?#&+]+&end=[^/?#&+]+"));
    }

    @ParameterizedTest
    @ValueSource(strings = {"..", ".", " "})
    void dotsCannotBeEncodedAndAreRefused(String value) {
        assertThatThrownBy(() -> client(base()).get("/v1/comfort/zones/{zone_id}/score", Map.of("zone_id", value), null))
                .isInstanceOf(ApiException.class).hasMessage("Invalid zone_id");
        assertThat(S2_REQUESTS).isEmpty();
    }

    private ServiceClient client(String url) {
        return new ServiceClient(tokens, json, "occupancy-comfort", "S2", "Test", url, java.time.Duration.ofSeconds(1), java.time.Duration.ofSeconds(1));
    }

    // ------------------------------------------------------------------ stubs

    private static void token(HttpExchange ex) throws IOException {
        Map<String, String> form = parseForm(read(ex.getRequestBody()));
        String basic = ex.getRequestHeaders().getFirst("Authorization");
        String client = basic == null ? "" : new String(Base64.getDecoder().decode(basic.substring(6)),
                StandardCharsets.UTF_8);
        form.put("client", URLDecoder.decode(client, StandardCharsets.UTF_8));
        TOKEN_REQUESTS.add(form);
        sleep(tokenDelayMs);
        if (tokenStatus != 200) {
            send(ex, tokenStatus, "application/json", "{\"error\":\"unauthorized_client\"}");
            return;
        }
        int n = ++tokenCounter;
        send(ex, 200, "application/json", "{\"access_token\":\"tok-" + n + "\",\"token_type\":\"Bearer\","
                + "\"expires_in\":300,\"scope\":\"" + form.getOrDefault("scope", "") + "\"}");
    }

    private static void service(HttpExchange ex) throws IOException {
        String auth = ex.getRequestHeaders().getFirst("Authorization");
        S2_REQUESTS.add(Map.of("authorization", String.valueOf(auth), "body", read(ex.getRequestBody()),
                "method", ex.getRequestMethod(), "uri", ex.getRequestURI().toString(),
                "traceparent", String.valueOf(ex.getRequestHeaders().getFirst("traceparent"))));
        if (auth != null && auth.equals(rejectedToken) && rejectedStatus == 403) {
            send(ex, 403, "application/problem+json", "{\"status\":403,\"code\":\"FORBIDDEN\",\"detail\":\"Token lacks scope(s): comfort:evaluate\"}");
            return;
        }
        if (auth == null || !auth.startsWith("Bearer tok-") || auth.equals(rejectedToken)) {
            send(ex, 401, "application/problem+json", "{\"status\":401,\"code\":\"UNAUTHORIZED\",\"detail\":\"bad token\"}");
            return;
        }
        sleep(serviceDelayMs);
        send(ex, s2Status, s2Status == 200 ? "application/json" : "application/problem+json", s2Body);
    }

    private static void sleep(long ms) {
        try {
            Thread.sleep(ms);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private static String read(InputStream in) throws IOException {
        return new String(in.readAllBytes(), StandardCharsets.UTF_8);
    }

    private static Map<String, String> parseForm(String body) {
        return java.util.Arrays.stream(body.split("&")).filter(s -> !s.isEmpty())
                .map(kv -> kv.split("=", 2))
                .collect(Collectors.toMap(kv -> URLDecoder.decode(kv[0], StandardCharsets.UTF_8),
                        kv -> kv.length > 1 ? URLDecoder.decode(kv[1], StandardCharsets.UTF_8) : "",
                        (a, b) -> b, java.util.HashMap::new));
    }

    private static void send(HttpExchange ex, int status, String type, String body) throws IOException {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", type);
        ex.sendResponseHeaders(status, bytes.length);
        ex.getResponseBody().write(bytes);
        ex.close();
    }
}

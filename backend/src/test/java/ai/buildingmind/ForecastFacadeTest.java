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
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.MediaType;
import org.springframework.security.oauth2.client.OAuth2AuthorizedClientService;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/**
 * POST /forecasts against stubs of Keycloak's token endpoint and of S1: the backend calls S1 with
 * its own client-credentials token (never the user's), caches it, renews it after a 401, and maps
 * S1 and Keycloak failures to the contract's errors.
 */
class ForecastFacadeTest extends IntegrationTestBase {

    static final HttpServer STUB;
    static final List<Map<String, String>> TOKEN_REQUESTS = new CopyOnWriteArrayList<>();
    static final List<Map<String, String>> S1_REQUESTS = new CopyOnWriteArrayList<>();
    static volatile int tokenCounter;
    static volatile int tokenStatus = 200;
    static volatile int s1Status = 200;
    static volatile String s1Body = "";
    static volatile String rejectedToken;
    static volatile int rejectedStatus = 401;
    static volatile long tokenDelayMs;

    static {
        try {
            STUB = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        STUB.createContext("/token", ForecastFacadeTest::token);
        STUB.createContext("/v1/forecasts", ForecastFacadeTest::forecasts);
        STUB.setExecutor(java.util.concurrent.Executors.newCachedThreadPool());   // a stalled handler blocks no other test
        STUB.start();
    }

    @DynamicPropertySource
    static void services(DynamicPropertyRegistry registry) {
        String base = "http://127.0.0.1:" + STUB.getAddress().getPort();
        registry.add("spring.security.oauth2.client.provider.keycloak.token-uri", () -> base + "/token");
        registry.add("spring.security.oauth2.client.registration.forecasting.client-secret", () -> "s3cret");
        registry.add("bm.services.forecasting.url", () -> base);
        registry.add("bm.services.token.read-timeout", () -> "1s");
    }

    @Autowired
    OAuth2AuthorizedClientService authorizedClients;

    @BeforeEach
    void resetStubs() {
        TOKEN_REQUESTS.clear();
        S1_REQUESTS.clear();
        tokenStatus = 200;
        s1Status = 200;
        s1Body = "{\"building_id\":\"b-solace\",\"forecasts\":[]}";
        rejectedToken = null;
        rejectedStatus = 401;
        tokenDelayMs = 0;
        authorizedClients.removeAuthorizedClient("forecasting", "bm-backend-service-account");
    }

    static final String REQUEST = """
            {"building_id":"b-solace","target":"electric_power_gross","horizons_min":[15]}
            """;

    @Test
    void forecastIsFetchedWithTheBackendsOwnCachedToken() throws Exception {
        for (int i = 0; i < 2; i++) {
            mvc.perform(post("/api/v1/forecasts").with(viewer())
                            .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                    .andExpect(status().isOk())
                    .andExpect(jsonPath("$.building_id").value("b-solace"));
        }
        assertThat(TOKEN_REQUESTS).hasSize(1);
        Map<String, String> token = TOKEN_REQUESTS.getFirst();
        assertThat(token).containsEntry("grant_type", "client_credentials")
                .containsEntry("scope", "forecast:read")
                .containsEntry("client", "bm-backend:s3cret");
        assertThat(S1_REQUESTS).hasSize(2).allSatisfy(r -> {
            assertThat(r.get("authorization")).isEqualTo("Bearer tok-" + tokenCounter);   // not the user's JWT
            assertThat(r.get("body")).contains("\"building_id\":\"b-solace\"");
            assertThat(r.get("traceparent")).matches("00-[0-9a-f]{32}-[0-9a-f]{16}-01");
        });
    }

    @Test
    void aRefusedTokenIsDroppedAndRenewed() throws Exception {
        rejectedToken = "Bearer tok-" + (tokenCounter + 1);   // S1 answers 401 to the next token (keys rotated)
        mvc.perform(post("/api/v1/forecasts").with(viewer())
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.code").value("DEPENDENCY_UNAVAILABLE"))
                .andExpect(jsonPath("$.detail").value("Forecasting refused the backend's service token"));
        mvc.perform(post("/api/v1/forecasts").with(viewer())
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isOk());
        assertThat(TOKEN_REQUESTS).hasSize(2);
        assertThat(S1_REQUESTS.getFirst().get("authorization")).isEqualTo(rejectedToken);
        assertThat(S1_REQUESTS.getLast().get("authorization")).isEqualTo("Bearer tok-" + tokenCounter)
                .isNotEqualTo(rejectedToken);
    }

    @Test
    void aTokenWithoutTheScopeIsDroppedAndRenewed() throws Exception {
        rejectedToken = "Bearer tok-" + (tokenCounter + 1);   // S1 answers 403 (scope added in Keycloak later)
        rejectedStatus = 403;
        mvc.perform(post("/api/v1/forecasts").with(viewer())
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.code").value("DEPENDENCY_UNAVAILABLE"));
        mvc.perform(post("/api/v1/forecasts").with(viewer())
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isOk());
        assertThat(TOKEN_REQUESTS).hasSize(2);
        assertThat(S1_REQUESTS.getLast().get("authorization")).isNotEqualTo(rejectedToken);
    }

    @Test
    void aStalledTokenEndpointTimesOut() throws Exception {
        tokenDelayMs = 3000;   // read timeout is 1 s in this test
        long start = System.nanoTime();
        mvc.perform(post("/api/v1/forecasts").with(viewer())
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.code").value("DEPENDENCY_UNAVAILABLE"));
        assertThat(java.time.Duration.ofNanos(System.nanoTime() - start)).isLessThan(java.time.Duration.ofMillis(2500));
        assertThat(S1_REQUESTS).isEmpty();
    }

    @Test
    void requestProblemsFromS1KeepTheirCodeAndDetail() throws Exception {
        s1Status = 404;
        s1Body = "{\"type\":\"about:blank\",\"title\":\"Not Found\",\"status\":404,\"code\":\"NOT_FOUND\","
                + "\"detail\":\"Building 'b-nowhere' not found\"}";
        mvc.perform(post("/api/v1/forecasts").with(viewer())
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isNotFound())
                .andExpect(jsonPath("$.code").value("NOT_FOUND"))
                .andExpect(jsonPath("$.detail").value("Building 'b-nowhere' not found"));

        s1Status = 400;
        s1Body = "{\"status\":400,\"code\":\"VALIDATION_FAILED\",\"detail\":\"Invalid request\","
                + "\"errors\":[{\"field\":\"horizons_min\",\"message\":\"unsupported horizon 7\"}]}";
        mvc.perform(post("/api/v1/forecasts").with(viewer())
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.code").value("VALIDATION_FAILED"))
                .andExpect(jsonPath("$.errors[0].field").value("horizons_min"));

        s1Status = 409;
        s1Body = "{\"status\":409,\"code\":\"MODEL_NOT_READY\",\"detail\":\"No model\"}";
        mvc.perform(post("/api/v1/forecasts").with(viewer())
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isConflict())
                .andExpect(jsonPath("$.code").value("MODEL_NOT_READY"));

        s1Status = 422;
        s1Body = "{\"status\":422,\"code\":\"CAPABILITY_MISSING\",\"detail\":\"Needs weather\","
                + "\"missing\":[\"weather\",\"occupancy\"]}";
        mvc.perform(post("/api/v1/forecasts").with(viewer())
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isUnprocessableContent())
                .andExpect(jsonPath("$.code").value("CAPABILITY_MISSING"))
                .andExpect(jsonPath("$.missing[0]").value("weather"))
                .andExpect(jsonPath("$.missing[1]").value("occupancy"));
    }

    @Test
    void s1AndKeycloakFailuresAre503() throws Exception {
        s1Status = 500;
        s1Body = "{\"status\":500,\"code\":\"INTERNAL\",\"detail\":\"boom\"}";
        mvc.perform(post("/api/v1/forecasts").with(viewer())
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.code").value("DEPENDENCY_UNAVAILABLE"));

        s1Status = 200;
        tokenStatus = 401;   // wrong client secret
        authorizedClients.removeAuthorizedClient("forecasting", "bm-backend-service-account");
        mvc.perform(post("/api/v1/forecasts").with(viewer())
                        .contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.code").value("DEPENDENCY_UNAVAILABLE"))
                .andExpect(jsonPath("$.detail").value(
                        "Forecasting is unavailable: the backend could not obtain its service token"));
        assertThat(S1_REQUESTS).hasSize(1);   // S1 was not called without a token
    }

    @Test
    void onlyAuthenticatedUsersAndObjectsAreForwarded() throws Exception {
        mvc.perform(post("/api/v1/forecasts").contentType(MediaType.APPLICATION_JSON).content(REQUEST))
                .andExpect(status().isUnauthorized());
        mvc.perform(post("/api/v1/forecasts").with(viewer()).contentType(MediaType.APPLICATION_JSON).content("[1]"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.code").value("VALIDATION_FAILED"));
        assertThat(TOKEN_REQUESTS).isEmpty();
        assertThat(S1_REQUESTS).isEmpty();
    }

    // ------------------------------------------------------------------ stubs

    private static void token(HttpExchange ex) throws IOException {
        Map<String, String> form = parseForm(read(ex.getRequestBody()));
        String basic = ex.getRequestHeaders().getFirst("Authorization");
        String client = basic == null ? "" : new String(Base64.getDecoder().decode(basic.substring(6)),
                StandardCharsets.UTF_8);
        form.put("client", URLDecoder.decode(client, StandardCharsets.UTF_8));
        TOKEN_REQUESTS.add(form);
        if (tokenDelayMs > 0) {
            try {
                Thread.sleep(tokenDelayMs);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        if (tokenStatus != 200) {
            send(ex, tokenStatus, "application/json", "{\"error\":\"unauthorized_client\"}");
            return;
        }
        int n = ++tokenCounter;
        send(ex, 200, "application/json", "{\"access_token\":\"tok-" + n + "\",\"token_type\":\"Bearer\","
                + "\"expires_in\":300,\"scope\":\"" + form.getOrDefault("scope", "") + "\"}");
    }

    private static void forecasts(HttpExchange ex) throws IOException {
        String auth = ex.getRequestHeaders().getFirst("Authorization");
        S1_REQUESTS.add(Map.of("authorization", String.valueOf(auth), "body", read(ex.getRequestBody()),
                "traceparent", String.valueOf(ex.getRequestHeaders().getFirst("traceparent"))));
        if (auth != null && auth.equals(rejectedToken) && rejectedStatus == 403) {
            send(ex, 403, "application/problem+json", "{\"status\":403,\"code\":\"FORBIDDEN\",\"detail\":\"Token lacks scope(s): forecast:read\"}");
            return;
        }
        if (auth == null || !auth.startsWith("Bearer tok-") || auth.equals(rejectedToken)) {
            send(ex, 401, "application/problem+json", "{\"status\":401,\"code\":\"UNAUTHORIZED\",\"detail\":\"bad token\"}");
            return;
        }
        send(ex, s1Status, s1Status == 200 ? "application/json" : "application/problem+json", s1Body);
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

package ai.buildingmind;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/** GET /models against stubs of the services: one module, all modules, an unknown module and a failing service. */
class ModelListTest extends IntegrationTestBase {

    static final HttpServer STUB;
    static volatile boolean twinFails;

    static {
        try {
            STUB = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        STUB.createContext("/token", x -> answer(x, 200,
                "{\"access_token\":\"tok\",\"token_type\":\"Bearer\",\"expires_in\":300}"));
        for (String m : new String[] {"forecasting", "occupancy-comfort", "anomaly-detection", "digital-twin"}) {
            STUB.createContext("/" + m + "/v1/models", x -> answer(x, twinFails && m.equals("digital-twin") ? 500 : 200,
                    "{\"models\":[{\"model_id\":\"" + m + "-1\",\"module\":\"" + m
                            + "\",\"algorithm\":\"lstm\",\"version\":\"v1\",\"status\":\"ACTIVE\",\"metrics\":{\"test_h15_mae\":0.016}}]}"));
        }
        STUB.start();
    }

    private static void answer(HttpExchange x, int status, String body) throws IOException {
        x.getRequestBody().readAllBytes();
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        x.getResponseHeaders().set("Content-Type", "application/json");
        x.sendResponseHeaders(status, bytes.length);
        x.getResponseBody().write(bytes);
        x.close();
    }

    @DynamicPropertySource
    static void services(DynamicPropertyRegistry registry) {
        String base = "http://127.0.0.1:" + STUB.getAddress().getPort();
        registry.add("spring.security.oauth2.client.provider.keycloak.token-uri", () -> base + "/token");
        for (String m : new String[] {"forecasting", "occupancy-comfort", "anomaly-detection", "digital-twin"}) {
            registry.add("spring.security.oauth2.client.registration." + m + ".client-secret", () -> "s3cret");
            registry.add("bm.services." + m + ".url", () -> base + "/" + m);
        }
    }

    @BeforeEach
    void reset() {
        twinFails = false;
    }

    @Test
    void oneModuleIsPassedThroughUnchanged() throws Exception {
        mvc.perform(get("/api/v1/models").param("module", "forecasting").with(viewer()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.models.length()").value(1))
                .andExpect(jsonPath("$.models[0].model_id").value("forecasting-1"))
                .andExpect(jsonPath("$.models[0].metrics.test_h15_mae").value(0.016));
    }

    @Test
    void withoutAModuleAllServicesAreListed() throws Exception {
        mvc.perform(get("/api/v1/models").with(viewer()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.models.length()").value(4));
    }

    @Test
    void anUnknownModuleIsRefused() throws Exception {
        mvc.perform(get("/api/v1/models").param("module", "weather").with(viewer()))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.code").value("VALIDATION_FAILED"))
                .andExpect(jsonPath("$.errors[0].field").value("module"));
    }

    @Test
    void aFailingServiceIsReportedAsUnavailable() throws Exception {
        twinFails = true;
        mvc.perform(get("/api/v1/models").param("module", "digital-twin").with(viewer()))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.code").value("DEPENDENCY_UNAVAILABLE"));
        mvc.perform(get("/api/v1/models").param("module", "forecasting").with(viewer())).andExpect(status().isOk());
    }

    @Test
    void loginIsRequired() throws Exception {
        mvc.perform(get("/api/v1/models")).andExpect(status().isUnauthorized());
    }
}

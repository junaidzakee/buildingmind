package ai.buildingmind.agent;

import java.time.Duration;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import jakarta.annotation.PreDestroy;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.event.EventListener;
import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.stereotype.Component;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ObjectNode;

import ai.buildingmind.event.DomainEvent;
import ai.buildingmind.remote.ServiceClient;
import ai.buildingmind.security.ServiceTokens;
import ai.buildingmind.shared.ApiException;
import ai.buildingmind.shared.ErrorCode;

/**
 * Starts a decision cycle on S5 (contracts/openapi/agentic-ai.v1.yaml, POST /v1/cycles) for each anomaly of
 * severity HIGH or CRITICAL. Off while bm.services.agentic-ai.url is empty. The building's kill switch and a
 * zone in autonomy mode OFF are respected. Requests go out one at a time and never hold up the relay. After
 * three failed attempts the cycle is dropped: the anomaly stays OPEN and S5 reads open anomalies in every cycle.
 */
@Component
class AnomalyCycleTrigger {

    private static final Logger LOG = LoggerFactory.getLogger(AnomalyCycleTrigger.class);
    private static final String ANOMALY = "ai.buildingmind.anomaly.detected.v1";
    private static final Set<String> SEVERE = Set.of("HIGH", "CRITICAL");
    private static final int ATTEMPTS = 3;

    private final ServiceClient s5;
    private final JdbcClient jdbc;
    private final JsonMapper json;
    private final Duration retryDelay;
    private final double alpha;
    private final double beta;
    private final double gamma;
    private final ExecutorService sender =
            Executors.newSingleThreadExecutor(Thread.ofPlatform().name("cycle-trigger").daemon().factory());

    AnomalyCycleTrigger(ServiceTokens tokens, JsonMapper json, JdbcClient jdbc,
                        @Value("${bm.services.agentic-ai.url}") String baseUrl,
                        @Value("${bm.services.agentic-ai.connect-timeout}") Duration connectTimeout,
                        @Value("${bm.services.agentic-ai.read-timeout}") Duration readTimeout,
                        @Value("${bm.agent.retry-delay}") Duration retryDelay,
                        @Value("${bm.agent.weights.alpha}") double alpha,
                        @Value("${bm.agent.weights.beta}") double beta,
                        @Value("${bm.agent.weights.gamma}") double gamma) {
        this.s5 = baseUrl.isBlank() ? null
                : new ServiceClient(tokens, json, "agentic-ai", "S5", "Agentic AI", baseUrl, connectTimeout, readTimeout);
        this.jdbc = jdbc;
        this.json = json;
        this.retryDelay = retryDelay;
        this.alpha = alpha;
        this.beta = beta;
        this.gamma = gamma;
    }

    @EventListener
    void on(DomainEvent event) {
        if (s5 != null && event.type().equals(ANOMALY) && SEVERE.contains(event.data().path("severity").asString(""))) {
            sender.execute(() -> start(event));
        }
    }

    @PreDestroy
    void close() {
        sender.shutdownNow();
    }

    private void start(DomainEvent event) {
        String anomaly = event.data().path("anomaly_id").asString("");
        try {
            String building = event.data().path("building_id").asString("");
            String mode = autonomyMode(building, event.data().path("zone_id").asString(null));
            if (mode.equals("OFF")) {
                LOG.info("No cycle for anomaly {}: autonomy is off", anomaly);
                return;
            }
            JsonNode request = request(building, anomaly, mode);
            for (int attempt = 1; ; attempt++) {
                try {
                    var answer = s5.postAccepting("/v1/cycles", request, event.id(), event.traceparent());
                    LOG.info("Cycle {} started for anomaly {}", answer.body().path("cycle_id").asString(""), anomaly);
                    return;
                } catch (ApiException e) {
                    if (e.code() != ErrorCode.DEPENDENCY_UNAVAILABLE || attempt == ATTEMPTS) {
                        LOG.warn("No cycle for anomaly {}: {} {}", anomaly, e.code(), e.getMessage());
                        return;
                    }
                }
                Thread.sleep(retryDelay);
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (RuntimeException e) {
            LOG.error("No cycle for anomaly {}", anomaly, e);
        }
    }

    /** OFF under the kill switch, else the zone's mode; RECOMMEND where no policy is set (V6 defaults). */
    private String autonomyMode(String buildingId, String zoneId) {
        return jdbc.sql("""
                        SELECT CASE WHEN COALESCE((SELECT kill_switch FROM agent.autonomy_policy WHERE building_id = :building), false)
                                    THEN 'OFF'
                                    ELSE COALESCE((SELECT autonomy_mode FROM agent.zone_policy WHERE zone_id = :zone), 'RECOMMEND') END
                        """)
                .param("building", buildingId)
                .param("zone", zoneId)
                .query(String.class)
                .single();
    }

    private JsonNode request(String buildingId, String anomalyId, String mode) {
        ObjectNode body = json.createObjectNode();
        body.put("building_id", buildingId);
        body.putObject("trigger").put("type", "ANOMALY").put("ref", anomalyId);
        body.put("policy", "AGENTIC").put("autonomy_mode", mode);
        body.putObject("weights").put("alpha", alpha).put("beta", beta).put("gamma", gamma);
        body.putNull("simulation_time").putNull("experiment_run_id");
        return body;
    }
}

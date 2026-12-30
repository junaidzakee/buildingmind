package ai.buildingmind.twin;

import java.time.Duration;
import java.util.Map;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import ai.buildingmind.remote.ServiceClient;
import ai.buildingmind.security.ServiceTokens;

/**
 * S4 (contracts/openapi/digital-twin.v1.yaml), registration `digital-twin`, scopes twin:read and twin:simulate.
 */
@Component
class TwinClient {

    private final ServiceClient s4;

    TwinClient(ServiceTokens tokens, JsonMapper json,
               @Value("${bm.services.digital-twin.url}") String baseUrl,
               @Value("${bm.services.digital-twin.connect-timeout}") Duration connectTimeout,
               @Value("${bm.services.digital-twin.read-timeout}") Duration readTimeout) {
        this.s4 = new ServiceClient(tokens, json, "digital-twin", "S4", "Digital twin", baseUrl,
                connectTimeout, readTimeout);
    }

    /** GET /v1/twin/state; without a time (null) the building's latest state. */
    JsonNode state(String buildingId, String at, String traceparent) {
        return at == null
                ? s4.get("/v1/twin/state?building_id={building_id}", Map.of("building_id", buildingId), traceparent)
                : s4.get("/v1/twin/state?building_id={building_id}&at={at}", Map.of("building_id", buildingId, "at", at),
                        traceparent);
    }

    JsonNode run(JsonNode request, String traceparent) {
        return s4.post("/v1/twin/scenarios", request, traceparent);
    }

    /** POST /v1/twin/scenarios:batch: 200 with the results, or 202 with a job for more than 200 candidates. */
    ServiceClient.Answer runBatch(JsonNode request, String traceparent) {
        return s4.postAccepting("/v1/twin/scenarios:batch", request, null, traceparent);
    }

    JsonNode scenario(String id, String traceparent) {
        return s4.get("/v1/twin/scenarios/{scenario_id}", Map.of("scenario_id", id), traceparent);
    }
}

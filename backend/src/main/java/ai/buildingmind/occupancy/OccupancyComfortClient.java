package ai.buildingmind.occupancy;

import java.time.Duration;
import java.util.Map;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import ai.buildingmind.remote.ServiceClient;
import ai.buildingmind.security.ServiceTokens;

/**
 * S2 (contracts/openapi/occupancy-comfort.v1.yaml), registration `occupancy-comfort`, scopes
 * occupancy:read and comfort:evaluate.
 */
@Component
class OccupancyComfortClient {

    private final ServiceClient s2;

    OccupancyComfortClient(ServiceTokens tokens, JsonMapper json,
                           @Value("${bm.services.occupancy-comfort.url}") String baseUrl,
                           @Value("${bm.services.occupancy-comfort.connect-timeout}") Duration connectTimeout,
                           @Value("${bm.services.occupancy-comfort.read-timeout}") Duration readTimeout) {
        this.s2 = new ServiceClient(tokens, json, "occupancy-comfort", "S2", "Occupancy and comfort", baseUrl,
                connectTimeout, readTimeout);
    }

    /** POST /v1/occupancy/predict. */
    JsonNode predictOccupancy(JsonNode request, String traceparent) {
        return s2.post("/v1/occupancy/predict", request, traceparent);
    }

    /** POST /v1/comfort/forecast. */
    JsonNode forecastComfort(JsonNode request, String traceparent) {
        return s2.post("/v1/comfort/forecast", request, traceparent);
    }

    /** GET /v1/comfort/zones/{zone_id}/score. */
    JsonNode zoneScore(String zoneId, String start, String end, String traceparent) {
        return s2.get("/v1/comfort/zones/{zone_id}/score?start={start}&end={end}",
                Map.of("zone_id", zoneId, "start", start, "end", end), traceparent);
    }
}

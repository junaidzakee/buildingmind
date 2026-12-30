package ai.buildingmind.anomaly;

import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Collectors;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import ai.buildingmind.remote.ServiceClient;
import ai.buildingmind.security.ServiceTokens;

/**
 * S3 (contracts/openapi/anomaly-detection.v1.yaml), registration `anomaly-detection`, scopes anomaly:read
 * and anomaly:write.
 */
@Component
class AnomalyClient {

    private final ServiceClient s3;

    AnomalyClient(ServiceTokens tokens, JsonMapper json,
                  @Value("${bm.services.anomaly-detection.url}") String baseUrl,
                  @Value("${bm.services.anomaly-detection.connect-timeout}") Duration connectTimeout,
                  @Value("${bm.services.anomaly-detection.read-timeout}") Duration readTimeout) {
        this.s3 = new ServiceClient(tokens, json, "anomaly-detection", "S3", "Anomaly detection", baseUrl,
                connectTimeout, readTimeout);
    }

    /** POST /v1/anomalies/detect: 200 with the events, or 202 with a job for a window over 7 days. */
    ServiceClient.Answer detect(JsonNode request, String traceparent) {
        return s3.postAccepting("/v1/anomalies/detect", request, null, traceparent);
    }

    /** GET /v1/anomalies with the filters that are given (null values are left out). */
    JsonNode list(Map<String, String> filters, String traceparent) {
        Map<String, String> given = new LinkedHashMap<>();
        filters.forEach((k, v) -> {
            if (v != null) {
                given.put(k, v);
            }
        });
        String query = given.keySet().stream().map(k -> k + "={" + k + "}").collect(Collectors.joining("&"));
        return s3.get("/v1/anomalies?" + query, given, traceparent);
    }

    JsonNode get(String id, String traceparent) {
        return s3.get("/v1/anomalies/{anomaly_id}", Map.of("anomaly_id", id), traceparent);
    }

    JsonNode setStatus(String id, JsonNode change, String traceparent) {
        return s3.patch("/v1/anomalies/{anomaly_id}", Map.of("anomaly_id", id), change, traceparent);
    }
}

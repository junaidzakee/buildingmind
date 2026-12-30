package ai.buildingmind.agent;

import java.time.Duration;
import java.util.UUID;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ObjectNode;

import ai.buildingmind.remote.ServiceClient;
import ai.buildingmind.security.ServiceTokens;
import ai.buildingmind.shared.ApiException;
import ai.buildingmind.shared.ErrorCode;

/** S5 (contracts/openapi/agentic-ai.v1.yaml), registration `agentic-ai`, scope agent:run. Off while its url is empty. */
@Component
class AgentClient {

    private final ServiceClient s5;
    private final JsonMapper json;

    AgentClient(ServiceTokens tokens, JsonMapper json,
                @Value("${bm.services.agentic-ai.url}") String baseUrl,
                @Value("${bm.services.agentic-ai.connect-timeout}") Duration connectTimeout,
                @Value("${bm.services.agentic-ai.read-timeout}") Duration readTimeout) {
        this.s5 = baseUrl.isBlank() ? null
                : new ServiceClient(tokens, json, "agentic-ai", "S5", "Agentic AI", baseUrl, connectTimeout, readTimeout);
        this.json = json;
    }

    boolean enabled() {
        return s5 != null;
    }

    /** POST /v1/cycles; the answer holds cycle_id and status. */
    JsonNode start(JsonNode request, String idempotencyKey, String traceparent) {
        return client().postAccepting("/v1/cycles", request, idempotencyKey, traceparent).body();
    }

    /** POST /v1/cycles/{id}/resume with the operator's decision, or EXPIRED. */
    void resume(UUID cycleId, UUID recommendationId, String decision, String operator, String note) {
        ObjectNode body = json.createObjectNode().put("recommendation_id", recommendationId.toString())
                .put("decision", decision).put("operator", operator);
        if (note != null) {
            body.put("note", note);
        }
        client().postAccepting("/v1/cycles/" + cycleId + "/resume", body, null, null);
    }

    private ServiceClient client() {
        if (s5 == null) {
            throw new ApiException(ErrorCode.DEPENDENCY_UNAVAILABLE, "The agentic AI service is not configured (BM_AGENT_URL)");
        }
        return s5;
    }
}

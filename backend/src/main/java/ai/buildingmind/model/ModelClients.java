package ai.buildingmind.model;

import java.time.Duration;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.springframework.core.env.Environment;
import org.springframework.stereotype.Component;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ArrayNode;
import tools.jackson.databind.node.ObjectNode;

import ai.buildingmind.remote.ServiceClient;
import ai.buildingmind.security.ServiceTokens;
import ai.buildingmind.shared.ApiException;

/** GET /v1/models of the four services with trained models (contract enum ModelModule). */
@Component
class ModelClients {

    private static final Map<String, String> NAMES = new LinkedHashMap<>();

    static {
        NAMES.put("forecasting", "Forecasting");
        NAMES.put("occupancy-comfort", "Occupancy and comfort");
        NAMES.put("anomaly-detection", "Anomaly detection");
        NAMES.put("digital-twin", "Digital twin");
    }

    private final JsonMapper json;
    private final Map<String, ServiceClient> clients = new LinkedHashMap<>();

    ModelClients(ServiceTokens tokens, JsonMapper json, Environment env) {
        this.json = json;
        NAMES.forEach((module, name) -> {
            String prefix = "bm.services." + module + ".";
            clients.put(module, new ServiceClient(tokens, json, module, module, name,
                    env.getRequiredProperty(prefix + "url"),
                    env.getRequiredProperty(prefix + "connect-timeout", Duration.class),
                    env.getRequiredProperty(prefix + "read-timeout", Duration.class)));
        });
    }

    /** One module's models, or all of them when module is null. A service that is down fails the whole answer. */
    JsonNode models(String module, String traceparent) {
        if (module != null && !clients.containsKey(module)) {
            throw ApiException.validation("Unknown module '" + module + "'",
                    List.of(new ApiException.FieldError("module", "one of " + String.join(", ", clients.keySet()))));
        }
        Collection<ServiceClient> asked = module == null ? clients.values() : List.of(clients.get(module));
        ObjectNode answer = json.createObjectNode();
        ArrayNode models = answer.putArray("models");
        for (ServiceClient client : asked) {
            client.get("/v1/models", Map.of(), traceparent).path("models").forEach(models::add);
        }
        return answer;
    }
}

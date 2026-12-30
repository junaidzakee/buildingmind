package ai.buildingmind.agent;

import java.util.List;
import java.util.Map;

import jakarta.servlet.http.HttpServletRequest;

import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;

import tools.jackson.databind.JsonNode;

import ai.buildingmind.remote.Traceparent;
import ai.buildingmind.shared.ApiException;

/** contracts/openapi/backend-internal.v1.yaml, for S5's service token only (security.InternalApiSecurity). */
@RestController
@RequestMapping(path = "/internal/agent", produces = MediaType.APPLICATION_JSON_VALUE)
class InternalAgentController {

    private final PolicyService policies;
    private final CycleStore cycles;
    private final ActionService actions;

    InternalAgentController(PolicyService policies, CycleStore cycles, ActionService actions) {
        this.policies = policies;
        this.cycles = cycles;
        this.actions = actions;
    }

    @GetMapping("/policy")
    PolicyService.AgentPolicy policy(@RequestParam("building_id") String buildingId) {
        return policies.find(buildingId);
    }

    @PutMapping("/cycles/{cycle_id}")
    @ResponseStatus(HttpStatus.NO_CONTENT)
    void cycle(@PathVariable("cycle_id") String id, @RequestBody JsonNode body) {
        cycles.put(id, object(body));
    }

    @PostMapping("/recommendations")
    @ResponseStatus(HttpStatus.CREATED)
    JsonNode recommendation(@RequestBody JsonNode body, HttpServletRequest http) {
        return actions.recommend(object(body), Traceparent.of(http));
    }

    @PostMapping("/actions")
    JsonNode action(@RequestBody JsonNode body, HttpServletRequest http) {
        return actions.apply(object(body), Traceparent.of(http));
    }

    @GetMapping("/outcomes")
    Map<String, Object> outcomes(@RequestParam("building_id") String buildingId) {
        return Map.of("statistics", cycles.statistics(buildingId));
    }

    @PostMapping("/outcomes")
    @ResponseStatus(HttpStatus.CREATED)
    JsonNode outcome(@RequestBody JsonNode body, HttpServletRequest http) {
        return actions.evaluated(object(body), Traceparent.of(http));
    }

    private static JsonNode object(JsonNode body) {
        if (body == null || !body.isObject()) {
            throw ApiException.validation("Request body must be a JSON object", List.of());
        }
        return body;
    }
}

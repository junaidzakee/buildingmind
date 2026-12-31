package ai.buildingmind.agent;

import java.util.List;
import java.util.Map;

import jakarta.servlet.http.HttpServletRequest;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ObjectNode;

import ai.buildingmind.audit.AuditService;
import ai.buildingmind.remote.Traceparent;
import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;
import ai.buildingmind.shared.ApiException;

/** Decision cycles, recommendations, the operator's decision and the autonomy policy (contract tag agent). */
@RestController
@RequestMapping(path = Api.V1 + "/agent", produces = MediaType.APPLICATION_JSON_VALUE)
class AgentController {

    private static final Logger LOG = LoggerFactory.getLogger(AgentController.class);

    private final AgentClient s5;
    private final PolicyService policies;
    private final CycleStore cycles;
    private final ActionService actions;
    private final AuditService audit;
    private final JsonMapper json;
    private final JdbcClient jdbc;
    private final double alpha;
    private final double beta;
    private final double gamma;

    AgentController(AgentClient s5, PolicyService policies, CycleStore cycles, ActionService actions, AuditService audit, JsonMapper json,
                    JdbcClient jdbc, @Value("${bm.agent.weights.alpha}") double alpha, @Value("${bm.agent.weights.beta}") double beta,
                    @Value("${bm.agent.weights.gamma}") double gamma) {
        this.s5 = s5;
        this.policies = policies;
        this.cycles = cycles;
        this.actions = actions;
        this.audit = audit;
        this.json = json;
        this.jdbc = jdbc;
        this.alpha = alpha;
        this.beta = beta;
        this.gamma = gamma;
    }

    @PostMapping("/cycles")
    @ResponseStatus(HttpStatus.ACCEPTED)
    @PreAuthorize(Roles.OPERATOR)
    Map<String, String> trigger(@RequestBody JsonNode body, @RequestHeader(name = "Idempotency-Key", required = false) String key, HttpServletRequest http) {
        if (!body.isObject()) {
            throw ApiException.validation("Request body must be a JSON object", List.of());
        }
        String building = body.path("building_id").asString("");
        ObjectNode request = request(policies.find(building), "OPERATOR", body);
        String id = s5.start(request, key, Traceparent.of(http)).path("cycle_id").asString("");
        audit.record("agent.cycle_started", Map.of("cycle_id", id, "building_id", building, "policy", request.path("policy").asString("")));
        return Map.of("cycle_id", id);
    }

    /** Off unless bm.agent.schedule is set: one cycle for every building that has an autonomy policy. */
    @Scheduled(cron = "${bm.agent.schedule}", zone = "UTC")
    void scheduled() {
        for (String building : jdbc.sql("SELECT building_id FROM agent.autonomy_policy WHERE NOT kill_switch ORDER BY 1").query(String.class).list()) {
            try {
                s5.start(request(policies.find(building), "SCHEDULE", json.createObjectNode()), null, null);
            } catch (ApiException e) {
                LOG.warn("No scheduled cycle for {}: {}", building, e.getMessage());
            }
        }
    }

    /** S5 checks policy, weights and time. The cycle may act alone only where a zone may; S5 and the action service both check each zone. */
    private ObjectNode request(PolicyService.AgentPolicy policy, String trigger, JsonNode body) {
        if (policy.killSwitch()) {
            throw ApiException.conflict("The kill switch of building '" + policy.buildingId() + "' is on");
        }
        boolean auto = policy.zones().stream().anyMatch(z -> z.autonomyMode().equals(PolicyService.AUTO));
        ObjectNode request = json.createObjectNode().put("building_id", policy.buildingId());
        request.putObject("trigger").put("type", trigger).putNull("ref");
        request.put("autonomy_mode", auto ? PolicyService.AUTO : "RECOMMEND");
        if (body.hasNonNull("policy")) {
            request.set("policy", body.path("policy"));
        } else {
            request.put("policy", "AGENTIC");
        }
        if (body.hasNonNull("scope")) {
            request.set("scope", body.path("scope"));
        }
        if (body.hasNonNull("weights")) {
            request.set("weights", body.path("weights"));
        } else {
            request.putObject("weights").put("alpha", alpha).put("beta", beta).put("gamma", gamma);
        }
        request.set("simulation_time", body.hasNonNull("simulation_time") ? body.path("simulation_time") : json.nullNode());
        return request;
    }

    @GetMapping("/cycles")
    @PreAuthorize(Roles.VIEWER)
    Map<String, Object> cycles(@RequestParam("building_id") String buildingId, @RequestParam(name = "status", required = false) String status,
                               @RequestParam(name = "limit", defaultValue = "50") int limit) {
        if (limit < 1 || limit > 200) {
            throw ApiException.validation("Invalid limit", List.of(new ApiException.FieldError("limit", "1 to 200")));
        }
        return Map.of("cycles", cycles.list(buildingId, status, limit));
    }

    @GetMapping("/cycles/{cycle_id}")
    @PreAuthorize(Roles.VIEWER)
    JsonNode cycle(@PathVariable("cycle_id") String id) {
        return cycles.get(id);
    }

    @GetMapping("/recommendations")
    @PreAuthorize(Roles.VIEWER)
    Map<String, Object> recommendations(@RequestParam("building_id") String buildingId, @RequestParam(name = "status", required = false) String status) {
        return Map.of("recommendations", cycles.recommendations(buildingId, status));
    }

    @PostMapping("/recommendations/{recommendation_id}/decision")
    @PreAuthorize(Roles.OPERATOR)
    JsonNode decide(@PathVariable("recommendation_id") String id, @RequestBody JsonNode body) {
        return actions.decide(id, body.path("decision").asString(""), body.path("note").asString(null));
    }

    @GetMapping("/policy")
    @PreAuthorize(Roles.VIEWER)
    PolicyService.AgentPolicy policy(@RequestParam("building_id") String buildingId) {
        return policies.find(buildingId);
    }

    @PutMapping("/policy")
    @PreAuthorize(Roles.OPERATOR)
    PolicyService.AgentPolicy policy(@RequestBody JsonNode body) {
        return policies.put(body);
    }
}

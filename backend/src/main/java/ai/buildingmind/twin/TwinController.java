package ai.buildingmind.twin;

import java.net.URI;
import java.util.List;
import java.util.Map;

import jakarta.servlet.http.HttpServletRequest;

import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import tools.jackson.databind.JsonNode;

import ai.buildingmind.audit.AuditService;
import ai.buildingmind.remote.Traceparent;
import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;
import ai.buildingmind.shared.ApiException;

/**
 * Facade over S4 (contract operations requestBuildingState, requestScenario, requestScenarioBatch,
 * getStoredScenario), called with the backend's service token, never the user's. S4 checks the values. A
 * scenario only simulates: nothing here or in S4 changes a setpoint.
 */
@RestController
@RequestMapping(path = Api.V1 + "/twin", produces = MediaType.APPLICATION_JSON_VALUE)
class TwinController {

    private final TwinClient s4;
    private final AuditService audit;

    TwinController(TwinClient s4, AuditService audit) {
        this.s4 = s4;
        this.audit = audit;
    }

    @GetMapping("/state")
    @PreAuthorize(Roles.VIEWER)
    JsonNode state(@RequestParam("building_id") String buildingId,
                   @RequestParam(name = "at", required = false) String at, HttpServletRequest http) {
        return s4.state(buildingId, at, Traceparent.of(http));
    }

    @PostMapping("/scenarios")
    @PreAuthorize(Roles.RESEARCHER)
    JsonNode run(@RequestBody JsonNode request, HttpServletRequest http) {
        JsonNode result = s4.run(object(request, "a ScenarioRequest"), Traceparent.of(http));
        audit.record("twin.scenario_run", Map.of("scenario_id", result.path("scenario_id").asString(""),
                "building_id", request.path("building_id").asString("")));
        return result;
    }

    @PostMapping("/scenarios/batch")
    @PreAuthorize(Roles.RESEARCHER)
    ResponseEntity<JsonNode> runBatch(@RequestBody JsonNode request, HttpServletRequest http) {
        var answer = s4.runBatch(object(request, "a ScenarioBatchRequest"), Traceparent.of(http));
        audit.record("twin.scenario_batch_run", Map.of("building_id", request.path("building_id").asString(""),
                "candidates", request.path("candidates").size()));
        if (answer.status() == 202) {   // the job is in the shared queue, so GET /jobs/{id} finds it
            return ResponseEntity.accepted()
                    .location(URI.create(Api.V1 + "/jobs/" + answer.body().path("job_id").asString("")))
                    .body(answer.body());
        }
        return ResponseEntity.ok(answer.body());
    }

    @GetMapping("/scenarios/{scenario_id}")
    @PreAuthorize(Roles.VIEWER)
    JsonNode scenario(@PathVariable("scenario_id") String id, HttpServletRequest http) {
        return s4.scenario(id, Traceparent.of(http));
    }

    private static JsonNode object(JsonNode request, String what) {
        if (request == null || !request.isObject()) {
            throw ApiException.validation("Request body must be " + what + " object", List.of());
        }
        return request;
    }
}

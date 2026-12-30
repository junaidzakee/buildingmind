package ai.buildingmind.anomaly;

import java.net.URI;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import jakarta.servlet.http.HttpServletRequest;

import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PatchMapping;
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
 * Facade over S3 (contract operations requestAnomalyDetection, listBuildingAnomalies, getBuildingAnomaly,
 * setAnomalyStatus), called with the backend's service token, never the user's. S3 checks the values.
 */
@RestController
@RequestMapping(path = Api.V1 + "/anomalies", produces = MediaType.APPLICATION_JSON_VALUE)
class AnomalyController {

    private final AnomalyClient s3;
    private final AuditService audit;

    AnomalyController(AnomalyClient s3, AuditService audit) {
        this.s3 = s3;
        this.audit = audit;
    }

    @PostMapping("/detect")
    @PreAuthorize(Roles.RESEARCHER)
    ResponseEntity<JsonNode> detect(@RequestBody JsonNode request, HttpServletRequest http) {
        var answer = s3.detect(object(request, "a DetectRequest"), Traceparent.of(http));
        if (answer.status() == 202) {   // the job is in the shared queue, so GET /jobs/{id} finds it
            return ResponseEntity.accepted()
                    .location(URI.create(Api.V1 + "/jobs/" + answer.body().path("job_id").asString("")))
                    .body(answer.body());
        }
        return ResponseEntity.ok(answer.body());
    }

    @GetMapping
    @PreAuthorize(Roles.VIEWER)
    JsonNode list(@RequestParam("building_id") String buildingId,
                  @RequestParam(name = "status", required = false) String status,
                  @RequestParam(name = "since", required = false) String since,
                  @RequestParam(name = "zone_id", required = false) String zoneId,
                  @RequestParam(name = "limit", required = false) String limit, HttpServletRequest http) {
        Map<String, String> filters = new LinkedHashMap<>();
        filters.put("building_id", buildingId);
        filters.put("status", status);
        filters.put("since", since);
        filters.put("zone_id", zoneId);
        filters.put("limit", limit);
        return s3.list(filters, Traceparent.of(http));
    }

    @GetMapping("/{anomaly_id}")
    @PreAuthorize(Roles.VIEWER)
    JsonNode get(@PathVariable("anomaly_id") String id, HttpServletRequest http) {
        return s3.get(id, Traceparent.of(http));
    }

    @PatchMapping("/{anomaly_id}")
    @PreAuthorize(Roles.OPERATOR)
    JsonNode setStatus(@PathVariable("anomaly_id") String id, @RequestBody JsonNode change, HttpServletRequest http) {
        JsonNode event = s3.setStatus(id, object(change, "a status change"), Traceparent.of(http));
        audit.record("anomaly.status_changed",
                Map.of("anomaly_id", id, "status", event.path("status").asString("")));
        return event;
    }

    private static JsonNode object(JsonNode request, String what) {
        if (request == null || !request.isObject()) {
            throw ApiException.validation("Request body must be " + what + " object", List.of());
        }
        return request;
    }
}

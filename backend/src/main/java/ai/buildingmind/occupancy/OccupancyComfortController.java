package ai.buildingmind.occupancy;

import java.util.List;

import jakarta.servlet.http.HttpServletRequest;

import org.springframework.http.MediaType;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import tools.jackson.databind.JsonNode;

import ai.buildingmind.remote.Traceparent;
import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;
import ai.buildingmind.shared.ApiException;

/**
 * Facade over S2 (contract operations requestOccupancy, requestComfortForecast, requestZoneComfort),
 * called with the backend's service token, never the user's.
 */
@RestController
class OccupancyComfortController {

    private final OccupancyComfortClient s2;

    OccupancyComfortController(OccupancyComfortClient s2) {
        this.s2 = s2;
    }

    @PostMapping(path = Api.V1 + "/occupancy/predict", produces = MediaType.APPLICATION_JSON_VALUE)
    @PreAuthorize(Roles.VIEWER)
    JsonNode predictOccupancy(@RequestBody JsonNode request, HttpServletRequest http) {
        return s2.predictOccupancy(object(request, "an OccupancyRequest"), Traceparent.of(http));
    }

    @PostMapping(path = Api.V1 + "/comfort/forecast", produces = MediaType.APPLICATION_JSON_VALUE)
    @PreAuthorize(Roles.VIEWER)
    JsonNode forecastComfort(@RequestBody JsonNode request, HttpServletRequest http) {
        return s2.forecastComfort(object(request, "a ComfortForecastRequest"), Traceparent.of(http));
    }

    /** start and end stay text: S2 checks them and names the field that is wrong. */
    @GetMapping(path = Api.V1 + "/comfort/zones/{zone_id}/score", produces = MediaType.APPLICATION_JSON_VALUE)
    @PreAuthorize(Roles.VIEWER)
    JsonNode zoneScore(@PathVariable("zone_id") String zoneId, @RequestParam("start") String start,
                       @RequestParam("end") String end, HttpServletRequest http) {
        return s2.zoneScore(zoneId, start, end, Traceparent.of(http));
    }

    private static JsonNode object(JsonNode request, String what) {
        if (request == null || !request.isObject()) {
            throw ApiException.validation("Request body must be " + what + " object", List.of());
        }
        return request;
    }
}

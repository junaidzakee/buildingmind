package ai.buildingmind.forecasting;

import jakarta.servlet.http.HttpServletRequest;

import org.springframework.http.MediaType;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;

import tools.jackson.databind.JsonNode;

import ai.buildingmind.remote.Traceparent;
import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;
import ai.buildingmind.shared.ApiException;

/**
 * POST /forecasts (contract operation requestForecast): facade over S1 POST /v1/forecasts,
 * called with the backend's service token, never the user's.
 */
@RestController
class ForecastController {

    private final ForecastingClient s1;

    ForecastController(ForecastingClient s1) {
        this.s1 = s1;
    }

    @PostMapping(path = Api.V1 + "/forecasts", produces = MediaType.APPLICATION_JSON_VALUE)
    @PreAuthorize(Roles.VIEWER)
    JsonNode forecast(@RequestBody JsonNode request, HttpServletRequest http) {
        if (request == null || !request.isObject()) {
            throw ApiException.validation("Request body must be a ForecastRequest object", java.util.List.of());
        }
        return s1.forecast(request, Traceparent.of(http));
    }
}

package ai.buildingmind.forecasting;

import jakarta.servlet.http.HttpServletRequest;

import org.springframework.http.MediaType;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;

import tools.jackson.databind.JsonNode;

import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;
import ai.buildingmind.shared.ApiException;
import ai.buildingmind.shared.TraceIdFilter;

/**
 * POST /forecasts (contract operation requestForecast): facade over S1 POST /v1/forecasts,
 * called with the backend's service token, never the user's.
 */
@RestController
class ForecastController {

    private static final java.security.SecureRandom RANDOM = new java.security.SecureRandom();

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
        Object traceId = http.getAttribute(TraceIdFilter.TRACE_ID_ATTRIBUTE);
        String traceparent = traceId == null ? null : "00-" + traceId + "-" + spanId() + "-01";
        return s1.forecast(request, traceparent);
    }

    private static String spanId() {
        byte[] b = new byte[8];
        RANDOM.nextBytes(b);
        return java.util.HexFormat.of().formatHex(b);
    }
}

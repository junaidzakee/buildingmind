package ai.buildingmind.forecasting;

import java.time.Duration;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import ai.buildingmind.remote.ServiceClient;
import ai.buildingmind.security.ServiceTokens;

/** S1 (contracts/openapi/forecasting.v1.yaml), registration `forecasting`, scope forecast:read. */
@Component
class ForecastingClient {

    private final ServiceClient s1;

    ForecastingClient(ServiceTokens tokens, JsonMapper json,
                      @Value("${bm.services.forecasting.url}") String baseUrl,
                      @Value("${bm.services.forecasting.connect-timeout}") Duration connectTimeout,
                      @Value("${bm.services.forecasting.read-timeout}") Duration readTimeout) {
        this.s1 = new ServiceClient(tokens, json, "forecasting", "S1", "Forecasting", baseUrl, connectTimeout, readTimeout);
    }

    /** POST /v1/forecasts. */
    JsonNode forecast(JsonNode request, String traceparent) {
        return s1.post("/v1/forecasts", request, traceparent);
    }
}

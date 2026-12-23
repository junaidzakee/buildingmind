package ai.buildingmind.forecasting;

import java.net.http.HttpClient;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.security.oauth2.core.OAuth2AuthorizationException;
import org.springframework.stereotype.Component;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;

import tools.jackson.core.JacksonException;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import ai.buildingmind.security.ServiceTokens;
import ai.buildingmind.shared.ApiException;
import ai.buildingmind.shared.ErrorCode;

/**
 * HTTP client for S1 (contracts/openapi/forecasting.v1.yaml) with the backend's service token
 * (registration `forecasting`, scope forecast:read). Request and response bodies pass through
 * unchanged, so the backend never reshapes S1's contract; S1 validates the request.
 */
@Component
class ForecastingClient {

    private static final Logger LOG = LoggerFactory.getLogger(ForecastingClient.class);

    /** S1 problems returned to the caller as they are (code and detail): the caller's request is at fault. */
    private static final Set<Integer> PASS_THROUGH = Set.of(400, 404, 409, 422);

    private final RestClient http;
    private final JsonMapper json;

    ForecastingClient(ServiceTokens tokens, JsonMapper json,
                      @Value("${bm.services.forecasting.url}") String baseUrl,
                      @Value("${bm.services.forecasting.connect-timeout}") Duration connectTimeout,
                      @Value("${bm.services.forecasting.read-timeout}") Duration readTimeout) {
        var factory = new JdkClientHttpRequestFactory(
                HttpClient.newBuilder().connectTimeout(connectTimeout).build());
        factory.setReadTimeout(readTimeout);
        this.http = RestClient.builder()
                .baseUrl(baseUrl)
                .requestFactory(factory)
                .requestInterceptor(tokens.interceptor("forecasting"))
                .build();
        this.json = json;
    }

    /** POST /v1/forecasts. */
    JsonNode forecast(JsonNode request, String traceparent) {
        return post("/v1/forecasts", request, traceparent);
    }

    private JsonNode post(String path, JsonNode body, String traceparent) {
        try {
            return http.post()
                    .uri(path)
                    .contentType(MediaType.APPLICATION_JSON)
                    .accept(MediaType.APPLICATION_JSON, MediaType.APPLICATION_PROBLEM_JSON)
                    .headers(h -> {
                        if (traceparent != null) {
                            h.set("traceparent", traceparent);
                        }
                    })
                    .body(body)
                    .exchange((req, res) -> {
                        int status = res.getStatusCode().value();
                        byte[] bytes = res.getBody().readAllBytes();
                        if (status == 200) {
                            return json.readTree(bytes);
                        }
                        throw translate(path, status, bytes);
                    });
        } catch (ApiException e) {
            throw e;
        } catch (OAuth2AuthorizationException e) {
            LOG.warn("No service token for S1 {}: {}", path, e.getError().getErrorCode());
            throw unavailable("Forecasting is unavailable: the backend could not obtain its service token");
        } catch (ResourceAccessException e) {
            LOG.warn("S1 {} unreachable: {}", path, e.getMessage());
            throw unavailable("Forecasting service is unreachable");
        } catch (RestClientException | JacksonException e) {
            LOG.warn("S1 {} failed: {}", path, e.toString());
            throw unavailable("Forecasting service returned an unusable response");
        }
    }

    private ApiException translate(String path, int status, byte[] bytes) {
        if (PASS_THROUGH.contains(status)) {
            try {
                JsonNode problem = json.readTree(bytes);
                ErrorCode code = codeOf(problem.path("code").asString(""), status);
                List<ApiException.FieldError> errors = new ArrayList<>();
                for (JsonNode e : problem.path("errors")) {
                    errors.add(new ApiException.FieldError(e.path("field").asString(""), e.path("message").asString("")));
                }
                String detail = problem.path("detail").asString("Forecasting refused the request");
                Map<String, Object> extra = new HashMap<>();
                if (problem.path("missing").isArray()) {   // Problem.missing (CAPABILITY_MISSING)
                    List<String> missing = new ArrayList<>();
                    problem.path("missing").forEach(m -> missing.add(m.asString("")));
                    extra.put("missing", missing);
                }
                return new ApiException(code, detail, errors, extra);
            } catch (JacksonException e) {
                return new ApiException(ErrorCode.fromStatus(status), "Forecasting refused the request (HTTP " + status + ")");
            }
        }
        if (status == 401 || status == 403) {
            // The backend's own token was refused (wrong client, scope or realm): a configuration
            // fault, not the user's. The cached token has been dropped by the interceptor.
            LOG.warn("S1 {} refused the backend's service token: HTTP {}", path, status);
            return unavailable("Forecasting refused the backend's service token");
        }
        LOG.warn("S1 {} answered HTTP {}", path, status);
        return unavailable("Forecasting service failed (HTTP " + status + ")");
    }

    /** S1's stable code when this backend knows it and it fits the status, else the code for the status. */
    private static ErrorCode codeOf(String code, int status) {
        try {
            ErrorCode c = ErrorCode.valueOf(code);
            if (c.status().value() == status) {
                return c;
            }
        } catch (IllegalArgumentException ignored) {
            // unknown code: fall through
        }
        return ErrorCode.fromStatus(status);
    }

    private static ApiException unavailable(String detail) {
        return new ApiException(ErrorCode.DEPENDENCY_UNAVAILABLE, detail);
    }
}

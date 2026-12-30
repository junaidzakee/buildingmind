package ai.buildingmind.remote;

import java.net.http.HttpClient;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.MediaType;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.security.oauth2.core.OAuth2AuthorizationException;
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
 * Calls one Python service with the backend's own service token and passes bodies through unchanged, so the
 * backend never reshapes a module's contract; the module validates the request. 400, 404, 409 and 422 keep
 * the module's code, detail, errors and missing; everything else that goes wrong is 503
 * DEPENDENCY_UNAVAILABLE. One instance per service, created by that service's facade module.
 */
public class ServiceClient {

    private static final Logger LOG = LoggerFactory.getLogger(ServiceClient.class);

    /** Problems returned to the caller as they are (code and detail): the caller's request is at fault. */
    private static final Set<Integer> PASS_THROUGH = Set.of(400, 404, 409, 422);

    private final RestClient http;
    private final JsonMapper json;
    private final String label;
    private final String name;

    /**
     * @param registrationId OAuth2 client registration that names the scopes to ask for
     * @param label short name for the log, such as S1
     * @param name name in messages to the user, such as Forecasting
     */
    public ServiceClient(ServiceTokens tokens, JsonMapper json, String registrationId, String label, String name,
                         String baseUrl, Duration connectTimeout, Duration readTimeout) {
        var factory = new JdkClientHttpRequestFactory(
                HttpClient.newBuilder().connectTimeout(connectTimeout).build());
        factory.setReadTimeout(readTimeout);
        this.http = RestClient.builder()
                .baseUrl(baseUrl)
                .requestFactory(factory)
                .requestInterceptor(tokens.interceptor(registrationId))
                .build();
        this.json = json;
        this.label = label;
        this.name = name;
    }

    /** A successful answer: 200 with a result, or 202 with a job reference. */
    public record Answer(int status, JsonNode body) {
    }

    /** POST a JSON body to a fixed path; the answer must be 200. */
    public JsonNode post(String path, JsonNode body, String traceparent) {
        return exchange(http.post().uri(path).contentType(MediaType.APPLICATION_JSON).body(body), path, traceparent,
                Set.of(200)).body();
    }

    /** POST to a path that may answer 202 Accepted; idempotencyKey may be null. */
    public Answer postAccepting(String path, JsonNode body, String idempotencyKey, String traceparent) {
        var request = http.post().uri(path).contentType(MediaType.APPLICATION_JSON);
        if (idempotencyKey != null) {
            request.header("Idempotency-Key", idempotencyKey);
        }
        return exchange(request.body(body), path, traceparent, Set.of(200, 202));
    }

    /** PATCH a JSON body to a path template; values as for {@link #get}. */
    public JsonNode patch(String template, Map<String, String> values, JsonNode body, String traceparent) {
        check(values);
        return exchange(http.patch().uri(template, values).contentType(MediaType.APPLICATION_JSON).body(body), template,
                traceparent, Set.of(200)).body();
    }

    /**
     * GET a path template such as /v1/zones/{id}?start={start}. Values are percent-encoded completely,
     * slashes and question marks included, so a value can neither leave its path segment nor add a
     * parameter. "." and ".." cannot be encoded away and are refused.
     */
    public JsonNode get(String template, Map<String, String> values, String traceparent) {
        check(values);
        return exchange(http.get().uri(template, values), template, traceparent, Set.of(200)).body();
    }

    private static void check(Map<String, String> values) {
        values.forEach((key, value) -> {
            if (value.isBlank() || value.equals(".") || value.equals("..")) {
                throw ApiException.validation("Invalid " + key, List.of(new ApiException.FieldError(key, "not a valid value")));
            }
        });
    }

    private Answer exchange(RestClient.RequestHeadersSpec<?> request, String path, String traceparent, Set<Integer> accepted) {
        try {
            return request
                    .accept(MediaType.APPLICATION_JSON, MediaType.APPLICATION_PROBLEM_JSON)
                    .headers(h -> {
                        if (traceparent != null) {
                            h.set("traceparent", traceparent);
                        }
                    })
                    .exchange((req, res) -> {
                        int status = res.getStatusCode().value();
                        byte[] bytes = res.getBody().readAllBytes();
                        if (accepted.contains(status)) {
                            return new Answer(status, json.readTree(bytes));
                        }
                        throw translate(path, status, bytes);
                    });
        } catch (ApiException e) {
            throw e;
        } catch (OAuth2AuthorizationException e) {
            LOG.warn("No service token for {} {}: {}", label, path, e.getError().getErrorCode());
            throw unavailable(name + " is unavailable: the backend could not obtain its service token");
        } catch (ResourceAccessException e) {
            LOG.warn("{} {} unreachable: {}", label, path, e.getMessage());
            throw unavailable(name + " service is unreachable");
        } catch (RestClientException | JacksonException e) {
            LOG.warn("{} {} failed: {}", label, path, e.toString());
            throw unavailable(name + " service returned an unusable response");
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
                String detail = problem.path("detail").asString(name + " refused the request");
                Map<String, Object> extra = new HashMap<>();
                if (problem.path("missing").isArray()) {   // Problem.missing (CAPABILITY_MISSING)
                    List<String> missing = new ArrayList<>();
                    problem.path("missing").forEach(m -> missing.add(m.asString("")));
                    extra.put("missing", missing);
                }
                return new ApiException(code, detail, errors, extra);
            } catch (JacksonException e) {
                return new ApiException(ErrorCode.fromStatus(status), name + " refused the request (HTTP " + status + ")");
            }
        }
        if (status == 401 || status == 403) {
            // The backend's own token was refused (wrong client, scope or realm): a configuration
            // fault, not the user's. The cached token has been dropped by the interceptor.
            LOG.warn("{} {} refused the backend's service token: HTTP {}", label, path, status);
            return unavailable(name + " refused the backend's service token");
        }
        LOG.warn("{} {} answered HTTP {}", label, path, status);
        return unavailable(name + " service failed (HTTP " + status + ")");
    }

    /** The module's stable code when this backend knows it and it fits the status, else the code for the status. */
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

package ai.buildingmind.shared;

import org.springframework.http.HttpStatus;

/** Stable error codes from contracts/openapi/common.v1.yaml (Problem.code). */
public enum ErrorCode {
    VALIDATION_FAILED(HttpStatus.BAD_REQUEST),
    CAPABILITY_MISSING(HttpStatus.UNPROCESSABLE_CONTENT),
    MODEL_NOT_READY(HttpStatus.CONFLICT),
    OUT_OF_DISTRIBUTION(HttpStatus.UNPROCESSABLE_CONTENT),
    DEPENDENCY_UNAVAILABLE(HttpStatus.SERVICE_UNAVAILABLE),
    CONFLICT(HttpStatus.CONFLICT),
    NOT_FOUND(HttpStatus.NOT_FOUND),
    UNAUTHORIZED(HttpStatus.UNAUTHORIZED),
    FORBIDDEN(HttpStatus.FORBIDDEN),
    INTERNAL(HttpStatus.INTERNAL_SERVER_ERROR);

    private final HttpStatus status;

    ErrorCode(HttpStatus status) {
        this.status = status;
    }

    public HttpStatus status() {
        return status;
    }

    /** Problem type URI, e.g. https://buildingmind.ai/problems/capability-missing. */
    public String typeUri() {
        return "https://buildingmind.ai/problems/" + name().toLowerCase().replace('_', '-');
    }

    /** Maps an HTTP status to the closest code, for framework-raised errors. */
    public static ErrorCode fromStatus(int status) {
        return switch (status) {
            case 400 -> VALIDATION_FAILED;
            case 401 -> UNAUTHORIZED;
            case 403 -> FORBIDDEN;
            case 404 -> NOT_FOUND;
            case 409 -> CONFLICT;
            case 503 -> DEPENDENCY_UNAVAILABLE;
            default -> status >= 500 ? INTERNAL : VALIDATION_FAILED;
        };
    }
}

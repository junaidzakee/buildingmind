package ai.buildingmind.shared;

import java.util.List;
import java.util.Map;

/** An error that is returned to the client as RFC 9457 problem+json with a stable code. */
public class ApiException extends RuntimeException {

    private final ErrorCode code;
    private final transient List<FieldError> errors;
    private final transient Map<String, Object> extra;

    public ApiException(ErrorCode code, String detail) {
        this(code, detail, List.of(), Map.of());
    }

    public ApiException(ErrorCode code, String detail, List<FieldError> errors, Map<String, Object> extra) {
        super(detail);
        this.code = code;
        this.errors = List.copyOf(errors);
        this.extra = Map.copyOf(extra);
    }

    public static ApiException notFound(String what, String id) {
        return new ApiException(ErrorCode.NOT_FOUND, what + " '" + id + "' not found");
    }

    public static ApiException conflict(String detail) {
        return new ApiException(ErrorCode.CONFLICT, detail);
    }

    public static ApiException validation(String detail, List<FieldError> errors) {
        return new ApiException(ErrorCode.VALIDATION_FAILED, detail, errors, Map.of());
    }

    public ErrorCode code() {
        return code;
    }

    public List<FieldError> errors() {
        return errors;
    }

    public Map<String, Object> extra() {
        return extra;
    }

    /** One field-level error (Problem.errors items). */
    public record FieldError(String field, String message) {
    }
}

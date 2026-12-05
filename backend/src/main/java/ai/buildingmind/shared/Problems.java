package ai.buildingmind.shared;

import java.net.URI;
import java.util.List;
import java.util.Map;

import jakarta.servlet.http.HttpServletRequest;

import org.springframework.http.ProblemDetail;

/** Builds problem details in the shape of contracts/openapi/common.v1.yaml#/components/schemas/Problem. */
public final class Problems {

    private Problems() {
    }

    public static ProblemDetail of(ErrorCode code, String detail, HttpServletRequest request) {
        return of(code, detail, request, List.of(), Map.of());
    }

    public static ProblemDetail of(ErrorCode code, String detail, HttpServletRequest request,
                                   List<ApiException.FieldError> errors, Map<String, Object> extra) {
        ProblemDetail problem = ProblemDetail.forStatusAndDetail(code.status(), detail);
        problem.setType(URI.create(code.typeUri()));
        problem.setTitle(code.status().getReasonPhrase());
        problem.setProperty("code", code.name());
        if (request != null) {
            problem.setInstance(URI.create(request.getRequestURI()));
            Object traceId = request.getAttribute(TraceIdFilter.TRACE_ID_ATTRIBUTE);
            if (traceId != null) {
                problem.setProperty("trace_id", traceId.toString());
            }
        }
        if (!errors.isEmpty()) {
            problem.setProperty("errors", errors);
        }
        extra.forEach(problem::setProperty);
        return problem;
    }
}

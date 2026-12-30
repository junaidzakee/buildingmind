package ai.buildingmind.shared;

import java.util.ArrayList;
import java.util.List;

import jakarta.servlet.http.HttpServletRequest;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.ProblemDetail;
import org.springframework.http.converter.HttpMessageNotReadableException;
import org.springframework.security.access.AccessDeniedException;
import org.springframework.security.authorization.AuthorizationDeniedException;
import org.springframework.web.ErrorResponse;
import org.springframework.web.bind.MethodArgumentNotValidException;
import org.springframework.web.bind.MissingServletRequestParameterException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.context.request.async.AsyncRequestNotUsableException;
import org.springframework.web.method.annotation.HandlerMethodValidationException;
import org.springframework.web.method.annotation.MethodArgumentTypeMismatchException;
import org.springframework.web.multipart.MaxUploadSizeExceededException;
import org.springframework.web.multipart.support.MissingServletRequestPartException;

/** Turns every error into problem+json with a stable code (CLAUDE.md conventions). */
@RestControllerAdvice
@org.springframework.core.annotation.Order(org.springframework.core.Ordered.HIGHEST_PRECEDENCE)
public class ProblemHandler {

    private static final Logger log = LoggerFactory.getLogger(ProblemHandler.class);

    @ExceptionHandler(ApiException.class)
    ProblemDetail api(ApiException ex, HttpServletRequest request) {
        return Problems.of(ex.code(), ex.getMessage(), request, ex.errors(), ex.extra());
    }

    @ExceptionHandler(MethodArgumentNotValidException.class)
    ProblemDetail invalidBody(MethodArgumentNotValidException ex, HttpServletRequest request) {
        List<ApiException.FieldError> errors = new ArrayList<>();
        ex.getBindingResult().getFieldErrors()
                .forEach(e -> errors.add(new ApiException.FieldError(e.getField(), e.getDefaultMessage())));
        return Problems.of(ErrorCode.VALIDATION_FAILED, "Request body failed validation", request,
                errors, java.util.Map.of());
    }

    @ExceptionHandler(HandlerMethodValidationException.class)
    ProblemDetail invalidParameters(HandlerMethodValidationException ex, HttpServletRequest request) {
        List<ApiException.FieldError> errors = new ArrayList<>();
        ex.getParameterValidationResults().forEach(r -> r.getResolvableErrors().forEach(e ->
                errors.add(new ApiException.FieldError(r.getMethodParameter().getParameterName(),
                        e.getDefaultMessage()))));
        return Problems.of(ErrorCode.VALIDATION_FAILED, "Request parameters failed validation", request,
                errors, java.util.Map.of());
    }

    @ExceptionHandler({MissingServletRequestParameterException.class, MissingServletRequestPartException.class,
            MethodArgumentTypeMismatchException.class, HttpMessageNotReadableException.class})
    ProblemDetail badRequest(Exception ex, HttpServletRequest request) {
        String detail = ex instanceof HttpMessageNotReadableException
                ? "Request body is missing or is not valid JSON"
                : ex.getMessage();
        return Problems.of(ErrorCode.VALIDATION_FAILED, detail, request);
    }

    @ExceptionHandler(MaxUploadSizeExceededException.class)
    ProblemDetail tooLarge(MaxUploadSizeExceededException ex, HttpServletRequest request) {
        ProblemDetail p = Problems.of(ErrorCode.VALIDATION_FAILED, "Upload too large", request);
        p.setStatus(413);
        p.setTitle("Content Too Large");
        return p;
    }

    @ExceptionHandler({AccessDeniedException.class, AuthorizationDeniedException.class})
    ProblemDetail forbidden(Exception ex, HttpServletRequest request) {
        return Problems.of(ErrorCode.FORBIDDEN, "Your role does not allow this operation", request);
    }

    /** The client left while a stream was open: there is nobody to answer, and it is no fault. */
    @ExceptionHandler(AsyncRequestNotUsableException.class)
    void clientGone(AsyncRequestNotUsableException ex) {
        log.debug("Client disconnected: {}", ex.getMessage());
    }

    @ExceptionHandler(Exception.class)
    ProblemDetail unexpected(Exception ex, HttpServletRequest request) {
        // Framework errors (404 no handler, 405 method, 415 media type, ...) carry their own status.
        if (ex instanceof ErrorResponse er) {
            int status = er.getStatusCode().value();
            ProblemDetail p = Problems.of(ErrorCode.fromStatus(status), er.getBody().getDetail(), request);
            p.setStatus(status);
            p.setTitle(er.getBody().getTitle());
            return p;
        }
        log.error("Unhandled error on {} {}", request.getMethod(), request.getRequestURI(), ex);
        return Problems.of(ErrorCode.INTERNAL, "Unexpected error; see logs with this trace_id", request);
    }
}

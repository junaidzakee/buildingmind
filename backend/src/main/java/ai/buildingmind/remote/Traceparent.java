package ai.buildingmind.remote;

import java.security.SecureRandom;
import java.util.HexFormat;

import jakarta.servlet.http.HttpServletRequest;

import ai.buildingmind.shared.TraceIdFilter;

/** The W3C traceparent header that carries the caller's trace on to a Python service. */
public final class Traceparent {

    private static final SecureRandom RANDOM = new SecureRandom();

    private Traceparent() {
    }

    /** A new span in the request's trace, or null when the request has none. */
    public static String of(HttpServletRequest http) {
        Object traceId = http.getAttribute(TraceIdFilter.TRACE_ID_ATTRIBUTE);
        if (traceId == null) {
            return null;
        }
        byte[] span = new byte[8];
        RANDOM.nextBytes(span);
        return "00-" + traceId + "-" + HexFormat.of().formatHex(span) + "-01";
    }
}

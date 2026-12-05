package ai.buildingmind.telemetry;

import java.time.Instant;
import java.util.List;

/**
 * contracts/openapi/common.v1.yaml#/components/schemas/Series. One value per bucket;
 * buckets with no observations have value and quality null. quality is the worst
 * (highest) code in the bucket.
 */
record Series(String pointType, String unit, int stepMin, List<Instant> timestamps, List<Double> values,
              List<Integer> quality) {
}

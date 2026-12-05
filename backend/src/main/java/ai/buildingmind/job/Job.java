package ai.buildingmind.job;

import java.time.Instant;

import tools.jackson.databind.JsonNode;

/** contracts/openapi/common.v1.yaml#/components/schemas/Job */
public record Job(String jobId, String jobType, String status, double progress, Instant createdAt,
                  Instant startedAt, Instant finishedAt, JsonNode result, JsonNode error) {
}

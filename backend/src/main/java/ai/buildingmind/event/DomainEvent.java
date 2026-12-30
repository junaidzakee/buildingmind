package ai.buildingmind.event;

import tools.jackson.databind.JsonNode;

/**
 * One event of ops.outbox, published in-process by the relay to every {@code @EventListener}. Delivery is at
 * least once: listeners are idempotent on id, return quickly and do not throw.
 *
 * @param type CloudEvents type, such as ai.buildingmind.anomaly.detected.v1
 * @param data the event's data (contracts/events)
 * @param envelope the whole CloudEvent
 */
public record DomainEvent(String id, String type, String traceparent, JsonNode data, JsonNode envelope) {
}

package ai.buildingmind.agent;

import java.time.Instant;
import java.util.UUID;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import tools.jackson.databind.JsonNode;

/**
 * Where an allowed action goes (ARCHITECTURE section 6). Only {@link ActionService} calls it, after the safety policy.
 * A real building needs its own implementation; none exists, so nothing outside this system can be switched.
 */
interface ActuationPort {

    /** SIMULATION, BOPTEST or BMS (contract ActionResult.target). */
    String target();

    void apply(UUID actionId, String buildingId, JsonNode actions, Instant revertAt);

    /** Ends an action early or at its time; the building's own control takes over again. */
    void revert(UUID actionId);
}

/** The digital twin is the building: S5 simulates the action's effect when it evaluates it, so there is nothing to write. */
@Component
class SimulationActuation implements ActuationPort {

    private static final Logger LOG = LoggerFactory.getLogger(SimulationActuation.class);

    @Override
    public String target() {
        return "SIMULATION";
    }

    @Override
    public void apply(UUID actionId, String buildingId, JsonNode actions, Instant revertAt) {
        LOG.info("Action {} applied in simulation for {} until {}", actionId, buildingId, revertAt);
    }

    @Override
    public void revert(UUID actionId) {
        LOG.info("Action {} ended in simulation", actionId);
    }
}

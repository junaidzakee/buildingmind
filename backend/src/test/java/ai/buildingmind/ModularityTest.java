package ai.buildingmind;

import org.junit.jupiter.api.Test;
import org.springframework.modulith.core.ApplicationModules;

/** Fails if a module reaches into another module's internals or modules form a cycle (CLAUDE.md boundaries). */
class ModularityTest {

    @Test
    void modulesRespectBoundaries() {
        ApplicationModules.of(BuildingMindApplication.class).verify();
    }
}

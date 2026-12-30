package ai.buildingmind;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;
import org.springframework.scheduling.annotation.EnableScheduling;

/**
 * BuildingMind backend: the only public API (AD-1). A modular monolith; each direct
 * sub-package is a module whose boundaries are verified by Spring Modulith.
 */
@SpringBootApplication
@ConfigurationPropertiesScan
@EnableScheduling
public class BuildingMindApplication {

    public static void main(String[] args) {
        SpringApplication.run(BuildingMindApplication.class, args);
    }
}

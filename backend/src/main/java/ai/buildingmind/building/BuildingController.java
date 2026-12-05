package ai.buildingmind.building;

import java.util.List;
import java.util.Map;

import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;
import ai.buildingmind.shared.ApiException;

/** Buildings, zones and points (contract tag "buildings"). Read-only: topology is created by ingestion. */
@RestController
class BuildingController {

    private final BuildingRepository repository;

    BuildingController(BuildingRepository repository) {
        this.repository = repository;
    }

    @GetMapping(Api.V1 + "/buildings")
    @PreAuthorize(Roles.VIEWER)
    Map<String, List<Building>> list() {
        return Map.of("buildings", repository.findAll());
    }

    @GetMapping(Api.V1 + "/buildings/{buildingId}")
    @PreAuthorize(Roles.VIEWER)
    BuildingDetail get(@PathVariable String buildingId) {
        Building b = repository.find(buildingId).orElseThrow(() -> ApiException.notFound("Building", buildingId));
        return new BuildingDetail(b.id(), b.name(), b.timezone(), b.climateZone(), b.datasetIds(),
                repository.zones(buildingId));
    }

    @GetMapping(Api.V1 + "/buildings/{buildingId}/points")
    @PreAuthorize(Roles.VIEWER)
    Map<String, List<Point>> points(@PathVariable String buildingId,
                                    @RequestParam(name = "zone_id", required = false) String zoneId) {
        if (repository.find(buildingId).isEmpty()) {
            throw ApiException.notFound("Building", buildingId);
        }
        return Map.of("points", repository.points(buildingId, zoneId));
    }
}

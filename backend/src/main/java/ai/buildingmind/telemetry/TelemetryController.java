package ai.buildingmind.telemetry;

import java.time.Duration;
import java.time.OffsetDateTime;
import java.util.List;

import org.springframework.format.annotation.DateTimeFormat;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;
import ai.buildingmind.shared.ApiException;

/** GET /telemetry/series (contract operation getSeries): canonical series, bucketed for charts. */
@RestController
class TelemetryController {

    private final TelemetryRepository repository;
    private final int maxBuckets;

    TelemetryController(TelemetryRepository repository,
                        @org.springframework.beans.factory.annotation.Value("${bm.telemetry.max-buckets}") int maxBuckets) {
        this.repository = repository;
        this.maxBuckets = maxBuckets;
    }

    @GetMapping(Api.V1 + "/telemetry/series")
    @PreAuthorize(Roles.VIEWER)
    Series series(@RequestParam("point_id") String pointId,
                  @RequestParam("start") @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) OffsetDateTime start,
                  @RequestParam("end") @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) OffsetDateTime end,
                  @RequestParam(name = "step_min", defaultValue = "15") int stepMin) {
        long id;
        try {
            id = Long.parseLong(pointId);
        } catch (NumberFormatException e) {
            throw ApiException.validation("point_id must be a numeric point id",
                    List.of(new ApiException.FieldError("point_id", "not a number")));
        }
        if (stepMin < 15) {
            throw ApiException.validation("step_min must be at least 15",
                    List.of(new ApiException.FieldError("step_min", "minimum 15")));
        }
        if (!end.isAfter(start)) {
            throw ApiException.validation("end must be after start",
                    List.of(new ApiException.FieldError("end", "must be after start")));
        }
        long buckets = Duration.between(start, end).toMinutes() / stepMin + 1;
        if (buckets > maxBuckets) {
            throw ApiException.validation("Range too large for step_min: " + buckets + " buckets, max " + maxBuckets,
                    List.of(new ApiException.FieldError("step_min", "increase step_min or shorten the range")));
        }
        return repository.series(id, start.toInstant(), end.toInstant(), stepMin)
                .orElseThrow(() -> ApiException.notFound("Point", pointId));
    }
}

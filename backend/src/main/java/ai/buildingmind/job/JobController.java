package ai.buildingmind.job;

import java.util.UUID;

import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RestController;

import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;
import ai.buildingmind.shared.ApiException;

/** GET /jobs/{job_id} (contract operation getJobStatus). */
@RestController
class JobController {

    private final JobService jobs;

    JobController(JobService jobs) {
        this.jobs = jobs;
    }

    @GetMapping(Api.V1 + "/jobs/{jobId}")
    @PreAuthorize(Roles.VIEWER)
    Job get(@PathVariable String jobId) {
        UUID id;
        try {
            id = UUID.fromString(jobId);
        } catch (IllegalArgumentException e) {
            throw ApiException.notFound("Job", jobId);
        }
        return jobs.find(id).orElseThrow(() -> ApiException.notFound("Job", jobId));
    }
}

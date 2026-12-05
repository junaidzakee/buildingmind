package ai.buildingmind.dataset;

import java.net.URI;
import java.util.List;
import java.util.Map;

import jakarta.validation.Valid;

import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestPart;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

import ai.buildingmind.dataset.DatasetModels.CapabilityManifest;
import ai.buildingmind.dataset.DatasetModels.Dataset;
import ai.buildingmind.dataset.DatasetModels.DatasetCreate;
import ai.buildingmind.dataset.DatasetModels.JobRef;
import ai.buildingmind.dataset.DatasetModels.MappingValidation;
import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;

/** Dataset registry (contract tag "datasets"). */
@RestController
class DatasetController {

    private final DatasetService service;

    DatasetController(DatasetService service) {
        this.service = service;
    }

    @GetMapping(Api.V1 + "/datasets")
    @PreAuthorize(Roles.VIEWER)
    Map<String, List<Dataset>> list() {
        return Map.of("datasets", service.list());
    }

    @PostMapping(path = Api.V1 + "/datasets", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    @PreAuthorize(Roles.RESEARCHER)
    ResponseEntity<Dataset> register(@RequestPart("metadata") @Valid DatasetCreate metadata,
                                     @RequestPart(name = "files", required = false) List<MultipartFile> files) {
        Dataset created = service.register(metadata, files);
        return ResponseEntity.created(URI.create(Api.V1 + "/datasets/" + created.id())).body(created);
    }

    @GetMapping(Api.V1 + "/datasets/{datasetId}")
    @PreAuthorize(Roles.VIEWER)
    Dataset get(@PathVariable String datasetId) {
        return service.get(datasetId);
    }

    @PutMapping(path = Api.V1 + "/datasets/{datasetId}/mapping", consumes = MediaType.APPLICATION_JSON_VALUE)
    @PreAuthorize(Roles.RESEARCHER)
    MappingValidation putMapping(@PathVariable String datasetId, @RequestBody String mapping) {
        return service.putMapping(datasetId, mapping);
    }

    @PostMapping(Api.V1 + "/datasets/{datasetId}/ingest")
    @PreAuthorize(Roles.RESEARCHER)
    ResponseEntity<JobRef> ingest(@PathVariable String datasetId) {
        JobRef job = service.queueIngestion(datasetId);
        return ResponseEntity.accepted().location(URI.create(Api.V1 + "/jobs/" + job.jobId())).body(job);
    }

    @GetMapping(Api.V1 + "/datasets/{datasetId}/capabilities")
    @PreAuthorize(Roles.VIEWER)
    CapabilityManifest capabilities(@PathVariable String datasetId) {
        return service.capabilities(datasetId);
    }
}

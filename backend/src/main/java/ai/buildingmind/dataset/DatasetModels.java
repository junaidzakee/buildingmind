package ai.buildingmind.dataset;

import java.time.Instant;
import java.util.List;
import java.util.Map;

import com.fasterxml.jackson.annotation.JsonInclude;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;

/** Request and response bodies of the dataset endpoints (contracts/openapi/backend.v1.yaml, data-ingestion.v1.yaml). */
final class DatasetModels {

    private DatasetModels() {
    }

    /** backend.v1.yaml DatasetCreate */
    record DatasetCreate(
            @NotBlank @Pattern(regexp = "^[a-z0-9][a-z0-9-]*$", message = "lowercase letters, digits and '-' only")
            @Size(max = 80) String id,
            @NotBlank @Size(max = 200) String name,
            @Size(max = 500) String sourceUri,
            @Size(max = 200) String licence,
            @Size(max = 50) String version) {
    }

    /** common.v1.yaml TimeRange */
    record TimeRange(Instant start, Instant end) {
    }

    /** backend.v1.yaml Dataset */
    record Dataset(String id, String name, String sourceUri, String licence, String version, String status,
                   TimeRange timeRange, String lastJobId) {
    }

    /** data-ingestion.v1.yaml MappingValidation. Counts are omitted when not computed (schema-only validation). */
    @JsonInclude(JsonInclude.Include.NON_NULL)
    record MappingValidation(boolean valid, Integer detectedColumns, Integer mappedColumns, Integer ignoredColumns,
                             List<String> unmappedColumns, List<Map<String, String>> unitProblems,
                             List<PathError> errors, Map<String, String> derivedCapabilities) {
    }

    record PathError(String path, String message) {
    }

    /** data-ingestion.v1.yaml CapabilityEntry */
    record CapabilityEntry(String capability, String status, String note) {
    }

    /** data-ingestion.v1.yaml CapabilityManifest */
    record CapabilityManifest(String datasetId, List<CapabilityEntry> capabilities) {
    }

    /** common.v1.yaml JobRef */
    record JobRef(String jobId, String status) {
    }
}

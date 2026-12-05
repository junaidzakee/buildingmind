package ai.buildingmind.dataset;

import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import com.fasterxml.jackson.databind.JsonNode;
import com.networknt.schema.JsonSchema;
import com.networknt.schema.JsonSchemaFactory;
import com.networknt.schema.SpecVersion;
import com.networknt.schema.ValidationMessage;

import org.springframework.core.io.ClassPathResource;
import org.springframework.stereotype.Component;

import ai.buildingmind.dataset.DatasetModels.MappingValidation;
import ai.buildingmind.dataset.DatasetModels.PathError;

/**
 * Validates a dataset mapping against contracts/dataset-mappings/dataset-mapping.schema.json
 * (copied onto the classpath at build time), plus cross-field rules the schema cannot express.
 * Deep validation against the actual files is the ingestion service's job (build step 3).
 */
@Component
class MappingValidator {

    private final JsonSchema schema;

    MappingValidator() throws IOException {
        try (InputStream in = new ClassPathResource("contracts/dataset-mapping.schema.json").getInputStream()) {
            schema = JsonSchemaFactory.getInstance(SpecVersion.VersionFlag.V202012).getSchema(in);
        }
    }

    MappingValidation validate(String datasetId, JsonNode mapping) {
        List<PathError> errors = new ArrayList<>();
        Set<ValidationMessage> messages = schema.validate(mapping);
        messages.stream()
                .sorted(Comparator.comparing(m -> m.getInstanceLocation().toString()))
                .forEach(m -> errors.add(new PathError(m.getInstanceLocation().toString(), m.getMessage())));

        if (errors.isEmpty()) {
            String mappedId = mapping.path("dataset").path("id").asText();
            if (!datasetId.equals(mappedId)) {
                errors.add(new PathError("$.dataset.id",
                        "must equal the dataset id in the URL ('" + datasetId + "'), found '" + mappedId + "'"));
            }
            Set<String> zoneIds = new HashSet<>();
            mapping.path("zones").forEach(z -> zoneIds.add(z.path("id").asText()));
            Set<String> seen = new HashSet<>();
            int i = 0;
            for (JsonNode p : mapping.path("points")) {
                String zone = p.path("zone").asText(null);
                if (zone != null && !zoneIds.contains(zone)) {
                    errors.add(new PathError("$.points[" + i + "].zone", "zone '" + zone + "' is not declared in zones"));
                }
                String key = p.path("column").asText() + "|" + (zone == null ? "" : zone);
                if (!seen.add(key)) {
                    errors.add(new PathError("$.points[" + i + "]",
                            "column '" + p.path("column").asText() + "' is mapped twice for the same zone"));
                }
                i++;
            }
            if (mapping.has("zones") && !mapping.has("building")) {
                errors.add(new PathError("$.building", "required when zones are declared"));
            }
        }

        Map<String, String> capabilities = new LinkedHashMap<>();
        mapping.path("capabilities").properties().forEach(e -> capabilities.put(e.getKey(), e.getValue().asText()));
        return new MappingValidation(errors.isEmpty(), null, null, null, null, null, errors, capabilities);
    }
}

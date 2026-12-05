package ai.buildingmind.dataset;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;

import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.multipart.MultipartFile;

import ai.buildingmind.audit.AuditService;
import ai.buildingmind.dataset.DatasetModels.CapabilityManifest;
import ai.buildingmind.dataset.DatasetModels.Dataset;
import ai.buildingmind.dataset.DatasetModels.DatasetCreate;
import ai.buildingmind.dataset.DatasetModels.JobRef;
import ai.buildingmind.dataset.DatasetModels.MappingValidation;
import ai.buildingmind.job.JobService;
import ai.buildingmind.security.CurrentUser;
import ai.buildingmind.shared.ApiException;
import ai.buildingmind.shared.ErrorCode;

/** Dataset registry use cases: register with uploads, store a validated mapping, queue ingestion. */
@Service
class DatasetService {

    /** Job type claimed by the data-ingestion worker (build step 3). */
    static final String INGESTION_JOB = "ingestion.run";

    // Jackson 2 tree model: the JSON Schema validator is built on it. Sorted keys give a stable checksum.
    private static final ObjectMapper CANONICAL = new ObjectMapper()
            .configure(SerializationFeature.ORDER_MAP_ENTRIES_BY_KEYS, true)
            .setPropertyNamingStrategy(com.fasterxml.jackson.databind.PropertyNamingStrategies.SNAKE_CASE);

    private final DatasetRepository repository;
    private final DatasetStorage storage;
    private final MappingValidator validator;
    private final JobService jobs;
    private final AuditService audit;

    DatasetService(DatasetRepository repository, DatasetStorage storage, MappingValidator validator,
                   JobService jobs, AuditService audit) {
        this.repository = repository;
        this.storage = storage;
        this.validator = validator;
        this.jobs = jobs;
        this.audit = audit;
    }

    @Transactional(readOnly = true)
    List<Dataset> list() {
        return repository.findAll();
    }

    @Transactional(readOnly = true)
    Dataset get(String id) {
        return repository.find(id).orElseThrow(() -> ApiException.notFound("Dataset", id));
    }

    @Transactional
    Dataset register(DatasetCreate create, List<MultipartFile> files) {
        List<MultipartFile> uploads = files == null ? List.of() : files.stream().filter(f -> !f.isEmpty()).toList();
        uploads.forEach(f -> storage.checkName(f.getOriginalFilename())); // reject before writing anything
        if (!repository.insert(create, CurrentUser.subjectOrNull())) {
            throw ApiException.conflict("Dataset '" + create.id() + "' already exists");
        }
        List<String> stored = new ArrayList<>();
        try {
            for (MultipartFile f : uploads) {
                DatasetStorage.StoredFile s = storage.store(create.id(), f);
                repository.insertFile(create.id(), s);
                stored.add(s.fileName());
            }
        } catch (IOException | RuntimeException e) {
            storage.deleteQuietly(create.id()); // the transaction rolls back the rows
            if (e instanceof ApiException api) {
                throw api;
            }
            throw new IllegalStateException("Failed to store upload for dataset " + create.id(), e);
        }
        audit.record("dataset.registered", Map.of("dataset_id", create.id(), "files", stored));
        return repository.find(create.id()).orElseThrow();
    }

    @Transactional
    MappingValidation putMapping(String id, String body) {
        Dataset dataset = repository.findForUpdate(id).orElseThrow(() -> ApiException.notFound("Dataset", id));
        if ("INGESTING".equals(dataset.status())) {
            throw ApiException.conflict("Dataset '" + id + "' is being ingested; wait for the job to finish");
        }
        JsonNode mapping;
        try {
            mapping = CANONICAL.readTree(body);
        } catch (IOException e) {
            throw ApiException.validation("Mapping is not valid JSON", List.of());
        }
        if (mapping == null || !mapping.isObject()) {
            throw ApiException.validation("Mapping must be a JSON object", List.of());
        }
        MappingValidation result = validator.validate(id, mapping);
        if (!result.valid()) {
            throw new ApiException(ErrorCode.VALIDATION_FAILED, "Mapping is invalid",
                    result.errors().stream().map(e -> new ApiException.FieldError(e.path(), e.message())).toList(),
                    Map.of());
        }
        try {
            String canonical = CANONICAL.writeValueAsString(mapping);
            repository.upsertMapping(id, mapping.path("adapter").path("type").asText(), canonical,
                    sha256(canonical), CANONICAL.writeValueAsString(result));
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        repository.replaceCapabilities(id, result.derivedCapabilities());
        repository.setStatus(id, "MAPPED", null);
        audit.record("dataset.mapping_stored", Map.of("dataset_id", id));
        return result;
    }

    @Transactional
    JobRef queueIngestion(String id) {
        Dataset dataset = repository.findForUpdate(id).orElseThrow(() -> ApiException.notFound("Dataset", id));
        if (!repository.hasValidMapping(id)) {
            throw ApiException.conflict("Dataset '" + id + "' has no valid mapping; PUT one first");
        }
        if ("INGESTING".equals(dataset.status()) || jobs.hasOpenJob(INGESTION_JOB, "dataset_id", id)) {
            throw ApiException.conflict("An ingestion job for '" + id + "' is already queued or running");
        }
        UUID jobId = jobs.enqueue(INGESTION_JOB, Map.of("dataset_id", id), CurrentUser.subjectOrNull());
        repository.setStatus(id, "INGESTING", jobId);
        audit.record("dataset.ingestion_queued", Map.of("dataset_id", id, "job_id", jobId.toString()));
        return new JobRef(jobId.toString(), "QUEUED");
    }

    @Transactional(readOnly = true)
    CapabilityManifest capabilities(String id) {
        get(id);
        return new CapabilityManifest(id, repository.capabilities(id));
    }

    private static String sha256(String s) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(s.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}

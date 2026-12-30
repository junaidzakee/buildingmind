package ai.buildingmind.experiment;

import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import jakarta.servlet.http.HttpServletRequest;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ObjectNode;

import ai.buildingmind.audit.AuditService;
import ai.buildingmind.job.JobService;
import ai.buildingmind.remote.ServiceClient;
import ai.buildingmind.remote.Traceparent;
import ai.buildingmind.security.CurrentUser;
import ai.buildingmind.security.Roles;
import ai.buildingmind.security.ServiceTokens;
import ai.buildingmind.shared.Api;
import ai.buildingmind.shared.ApiException;
import ai.buildingmind.shared.ErrorCode;

/**
 * Policy comparisons (contract tag experiments). S5 runs them as a job; when the job has ended, the next read copies its
 * result into exp.experiment, exp.run and exp.metric.
 */
@RestController
@RequestMapping(path = Api.V1 + "/experiments", produces = MediaType.APPLICATION_JSON_VALUE)
class ExperimentController {

    private static final String SELECT = """
            SELECT (design || jsonb_build_object('id', id, 'name', name, 'building_id', building_id, 'status', status, 'job_id', job_id, 'result', result))::text
              FROM exp.experiment
            """;

    private final JdbcClient jdbc;
    private final JsonMapper json;
    private final JobService jobs;
    private final AuditService audit;
    private final ServiceClient s5;
    private final TransactionTemplate tx;

    ExperimentController(JdbcClient jdbc, JsonMapper json, JobService jobs, AuditService audit, ServiceTokens tokens, PlatformTransactionManager txManager,
                         @Value("${bm.services.agentic-ai.url}") String baseUrl,
                         @Value("${bm.services.agentic-ai.connect-timeout}") Duration connectTimeout,
                         @Value("${bm.services.agentic-ai.read-timeout}") Duration readTimeout) {
        this.jdbc = jdbc;
        this.json = json;
        this.jobs = jobs;
        this.audit = audit;
        this.s5 = baseUrl.isBlank() ? null
                : new ServiceClient(tokens, json, "agentic-ai", "S5", "Agentic AI", baseUrl, connectTimeout, readTimeout);
        this.tx = new TransactionTemplate(txManager);
    }

    @PostMapping
    @ResponseStatus(HttpStatus.ACCEPTED)
    @PreAuthorize(Roles.RESEARCHER)
    JsonNode create(@RequestBody JsonNode body, @RequestHeader(name = "Idempotency-Key", required = false) String key, HttpServletRequest http) {
        if (!body.isObject() || body.path("name").asString("").isBlank()) {
            throw ApiException.validation("Invalid experiment", List.of(new ApiException.FieldError("name", "required")));
        }
        String building = body.path("building_id").asString("");
        if (!jdbc.sql("SELECT EXISTS (SELECT 1 FROM core.building WHERE id = :b)").param("b", building).query(Boolean.class).single()) {
            throw ApiException.notFound("Building", building);
        }
        if (s5 == null) {
            throw new ApiException(ErrorCode.DEPENDENCY_UNAVAILABLE, "The agentic AI service is not configured (BM_AGENT_URL)");
        }
        String user = CurrentUser.get().subject();
        // The same key by the same user is the same experiment.
        UUID id = key == null ? UUID.randomUUID() : UUID.nameUUIDFromBytes((user + "\n" + key).getBytes(java.nio.charset.StandardCharsets.UTF_8));
        if (exists(id)) {
            return get(id.toString());
        }
        ObjectNode design = ((ObjectNode) body).deepCopy();
        design.remove("name");
        ObjectNode request = design.deepCopy().put("experiment_id", id.toString());
        String job = s5.postAccepting("/v1/experiments/run", request, key, Traceparent.of(http)).body().path("job_id").asString("");   // S5 checks the design
        tx.executeWithoutResult(status -> {
            jdbc.sql("INSERT INTO exp.experiment (id, name, building_id, design, job_id, created_by) VALUES (:id, :name, :b, CAST(:design AS jsonb), CAST(:job AS uuid), :by)")
                    .param("id", id).param("name", body.path("name").asString("")).param("b", building).param("design", design.toString()).param("job", job)
                    .param("by", user).update();
            audit.record("experiment.created", Map.of("experiment_id", id.toString(), "building_id", building));
        });
        return get(id.toString());
    }

    @GetMapping
    @PreAuthorize(Roles.VIEWER)
    Map<String, Object> list() {
        jdbc.sql("SELECT id FROM exp.experiment WHERE status IN ('QUEUED', 'RUNNING')").query(UUID.class).list().forEach(this::update);
        return Map.of("experiments", jdbc.sql(SELECT + " ORDER BY created_at DESC LIMIT 200").query(String.class).list().stream().map(json::readTree).toList());
    }

    @GetMapping("/{experiment_id}")
    @PreAuthorize(Roles.VIEWER)
    JsonNode get(@PathVariable("experiment_id") String id) {
        UUID key;
        try {
            key = UUID.fromString(id);
        } catch (IllegalArgumentException e) {
            throw ApiException.notFound("Experiment", id);
        }
        update(key);
        return jdbc.sql(SELECT + " WHERE id = :id").param("id", key).query(String.class).optional().map(json::readTree)
                .orElseThrow(() -> ApiException.notFound("Experiment", id));
    }

    private boolean exists(UUID id) {
        return jdbc.sql("SELECT EXISTS (SELECT 1 FROM exp.experiment WHERE id = :id)").param("id", id).query(Boolean.class).single();
    }

    /** Takes over the state of an unfinished experiment's job, and its result once. */
    private void update(UUID id) {
        tx.executeWithoutResult(status -> {
            var job = jdbc.sql("SELECT job_id FROM exp.experiment WHERE id = :id AND status IN ('QUEUED', 'RUNNING') AND job_id IS NOT NULL FOR UPDATE")
                    .param("id", id).query(UUID.class).optional().flatMap(jobs::find);
            if (job.isEmpty()) {
                return;
            }
            JsonNode result = job.get().status().equals("SUCCEEDED") ? job.get().result() : null;
            jdbc.sql("UPDATE exp.experiment SET status = :s, result = CAST(:r AS jsonb) WHERE id = :id")
                    .param("s", job.get().status()).param("r", result == null ? null : result.toString()).param("id", id).update();
            if (result == null) {
                return;
            }
            for (JsonNode m : result.path("metrics")) {
                UUID run = UUID.randomUUID();
                jdbc.sql("INSERT INTO exp.run (id, experiment_id, policy, weights, environment) VALUES (:id, :e, :policy, CAST(:weights AS jsonb), :env)")
                        .param("id", run).param("e", id).param("policy", m.path("policy").asString("")).param("weights", m.path("weights").toString())
                        .param("env", result.path("environment").asString("")).update();
                for (var field : m.properties()) {
                    if (field.getValue().isNumber()) {
                        jdbc.sql("INSERT INTO exp.metric (run_id, metric, value) VALUES (:run, :metric, :value)")
                                .param("run", run).param("metric", field.getKey()).param("value", field.getValue().asDouble()).update();
                    }
                }
            }
        });
    }
}

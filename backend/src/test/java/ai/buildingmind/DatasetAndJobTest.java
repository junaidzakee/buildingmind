package ai.buildingmind;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.fasterxml.jackson.dataformat.yaml.YAMLMapper;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.web.servlet.MvcResult;

import static org.assertj.core.api.Assertions.assertThat;
import static org.hamcrest.Matchers.hasSize;
import static org.hamcrest.Matchers.startsWith;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.put;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

class DatasetAndJobTest extends IntegrationTestBase {

    /** The example mapping committed in contracts/, converted from YAML to JSON. */
    private static final String EXAMPLE_ID = "nest-solace-prepared";

    private static String exampleMapping() throws Exception {
        Path yaml = Path.of("..", "contracts", "dataset-mappings", "nest-solace.example.yaml");
        return new ObjectMapper().writeValueAsString(new YAMLMapper().readTree(yaml.toFile()));
    }

    private static MockMultipartFile metadata(String id) {
        String json = "{\"id\":\"" + id + "\",\"name\":\"NEST SolAce\",\"licence\":\"TO_CONFIRM\"}";
        return new MockMultipartFile("metadata", "", MediaType.APPLICATION_JSON_VALUE, json.getBytes(StandardCharsets.UTF_8));
    }

    private void register(String id) throws Exception {
        mvc.perform(multipart("/api/v1/datasets").file(metadata(id)).with(researcher()))
                .andExpect(status().isCreated());
    }

    @Test
    void registersDatasetWithFileAndChecksum() throws Exception {
        byte[] csv = "time,temp\n2019-07-01 00:00:00,24.8\n".getBytes(StandardCharsets.UTF_8);
        MockMultipartFile file = new MockMultipartFile("files", "solace.csv", "text/csv", csv);

        mvc.perform(multipart("/api/v1/datasets").file(metadata(EXAMPLE_ID)).file(file).with(researcher()))
                .andExpect(status().isCreated())
                .andExpect(header().string("Location", "/api/v1/datasets/" + EXAMPLE_ID))
                .andExpect(jsonPath("$.id").value(EXAMPLE_ID))
                .andExpect(jsonPath("$.status").value("REGISTERED"))
                .andExpect(jsonPath("$.licence").value("TO_CONFIRM"))
                .andExpect(jsonPath("$.time_range").isEmpty());

        String expected = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(csv));
        assertThat(db.queryForObject("SELECT sha256 FROM core.dataset_file WHERE dataset_id = ?", String.class, EXAMPLE_ID))
                .isEqualTo(expected);
        assertThat(Files.readAllBytes(UPLOADS.resolve(EXAMPLE_ID).resolve("solace.csv"))).isEqualTo(csv);
        assertThat(db.queryForObject("SELECT action FROM audit.audit_log", String.class)).isEqualTo("dataset.registered");

        mvc.perform(get("/api/v1/datasets").with(viewer()))
                .andExpect(jsonPath("$.datasets", hasSize(1)));
    }

    @Test
    void rejectsDuplicateIdsBadIdsAndUnsafeFileNames() throws Exception {
        register("dup-test");
        mvc.perform(multipart("/api/v1/datasets").file(metadata("dup-test")).with(researcher()))
                .andExpect(status().isConflict())
                .andExpect(jsonPath("$.code").value("CONFLICT"));

        mvc.perform(multipart("/api/v1/datasets").file(metadata("Bad_ID")).with(researcher()))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.code").value("VALIDATION_FAILED"))
                .andExpect(jsonPath("$.errors[0].field").value("id"));

        MockMultipartFile evil = new MockMultipartFile("files", "../../etc/passwd.sh", "text/plain", new byte[]{1});
        mvc.perform(multipart("/api/v1/datasets").file(metadata("evil-test")).file(evil).with(researcher()))
                .andExpect(status().isBadRequest());
        assertThat(db.queryForObject("SELECT count(*) FROM core.dataset WHERE id = 'evil-test'", Integer.class)).isZero();
    }

    @Test
    void storesValidMappingAndItsCapabilities() throws Exception {
        register(EXAMPLE_ID);
        mvc.perform(put("/api/v1/datasets/" + EXAMPLE_ID + "/mapping").with(researcher())
                        .contentType(MediaType.APPLICATION_JSON).content(exampleMapping()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.valid").value(true))
                .andExpect(jsonPath("$.errors", hasSize(0)))
                .andExpect(jsonPath("$.derived_capabilities.occupancy_synthetic").value("SYNTHETIC"))
                .andExpect(jsonPath("$.detected_columns").doesNotExist());

        mvc.perform(get("/api/v1/datasets/" + EXAMPLE_ID).with(viewer()))
                .andExpect(jsonPath("$.status").value("MAPPED"));
        mvc.perform(get("/api/v1/datasets/" + EXAMPLE_ID + "/capabilities").with(viewer()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.dataset_id").value(EXAMPLE_ID))
                .andExpect(jsonPath("$.capabilities[?(@.capability == 'indoor_humidity')].status").value("MISSING"));
        assertThat(db.queryForObject("SELECT mapping -> 'dataset' ->> 'timezone' FROM core.dataset_mapping", String.class))
                .isEqualTo("Europe/Zurich");
    }

    @Test
    void rejectsInvalidMappings() throws Exception {
        register(EXAMPLE_ID);
        ObjectNode bad = (ObjectNode) new ObjectMapper().readTree(exampleMapping());
        ((ObjectNode) bad.withArray("points").get(0)).put("kind", "gauge");
        mvc.perform(put("/api/v1/datasets/" + EXAMPLE_ID + "/mapping").with(researcher())
                        .contentType(MediaType.APPLICATION_JSON).content(bad.toString()))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.code").value("VALIDATION_FAILED"))
                .andExpect(jsonPath("$.errors[0].field").value("$.points[0].kind"));

        ObjectNode otherId = (ObjectNode) new ObjectMapper().readTree(exampleMapping());
        ((ObjectNode) otherId.get("dataset")).put("id", "some-other-dataset");
        mvc.perform(put("/api/v1/datasets/" + EXAMPLE_ID + "/mapping").with(researcher())
                        .contentType(MediaType.APPLICATION_JSON).content(otherId.toString()))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.errors[0].field").value("$.dataset.id"));

        ObjectNode unknownZone = (ObjectNode) new ObjectMapper().readTree(exampleMapping());
        ((ObjectNode) unknownZone.withArray("points").get(7)).put("zone", "z-nowhere");
        mvc.perform(put("/api/v1/datasets/" + EXAMPLE_ID + "/mapping").with(researcher())
                        .contentType(MediaType.APPLICATION_JSON).content(unknownZone.toString()))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.errors[0].field").value("$.points[7].zone"));

        mvc.perform(put("/api/v1/datasets/" + EXAMPLE_ID + "/mapping").with(researcher())
                        .contentType(MediaType.APPLICATION_JSON).content("[1,2]"))
                .andExpect(status().isBadRequest());

        mvc.perform(get("/api/v1/datasets/" + EXAMPLE_ID).with(viewer()))
                .andExpect(jsonPath("$.status").value("REGISTERED"));
    }

    @Test
    void queuesOneIngestionJobPerDataset() throws Exception {
        register(EXAMPLE_ID);
        mvc.perform(post("/api/v1/datasets/" + EXAMPLE_ID + "/ingest").with(researcher()))
                .andExpect(status().isConflict());

        mvc.perform(put("/api/v1/datasets/" + EXAMPLE_ID + "/mapping").with(researcher())
                        .contentType(MediaType.APPLICATION_JSON).content(exampleMapping()))
                .andExpect(status().isOk());

        MvcResult accepted = mvc.perform(post("/api/v1/datasets/" + EXAMPLE_ID + "/ingest").with(researcher()))
                .andExpect(status().isAccepted())
                .andExpect(header().string("Location", startsWith("/api/v1/jobs/")))
                .andExpect(jsonPath("$.status").value("QUEUED"))
                .andReturn();
        String jobId = new ObjectMapper().readTree(accepted.getResponse().getContentAsString()).get("job_id").asText();

        mvc.perform(post("/api/v1/datasets/" + EXAMPLE_ID + "/ingest").with(researcher()))
                .andExpect(status().isConflict());
        mvc.perform(put("/api/v1/datasets/" + EXAMPLE_ID + "/mapping").with(researcher())
                        .contentType(MediaType.APPLICATION_JSON).content(exampleMapping()))
                .andExpect(status().isConflict());

        mvc.perform(get("/api/v1/jobs/" + jobId).with(viewer()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.job_id").value(jobId))
                .andExpect(jsonPath("$.job_type").value("ingestion.run"))
                .andExpect(jsonPath("$.status").value("QUEUED"))
                .andExpect(jsonPath("$.progress").value(0.0))
                .andExpect(jsonPath("$.started_at").isEmpty());
        assertThat(db.queryForObject("SELECT payload ->> 'dataset_id' FROM ops.job", String.class)).isEqualTo(EXAMPLE_ID);

        mvc.perform(get("/api/v1/jobs/not-a-uuid").with(viewer())).andExpect(status().isNotFound());
    }

    @Test
    void researcherCannotReadAuditButAdminCan() throws Exception {
        register("audit-test");
        mvc.perform(get("/api/v1/audit").with(researcher())).andExpect(status().isForbidden());
        mvc.perform(get("/api/v1/audit").with(admin()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.entries[0].action").value("dataset.registered"))
                .andExpect(jsonPath("$.entries[0].user_id").value("researcher"))
                .andExpect(jsonPath("$.entries[0].detail.dataset_id").value("audit-test"));
    }
}

package ai.buildingmind.dataset;

import java.sql.ResultSet;
import java.sql.SQLException;
import java.time.OffsetDateTime;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.stereotype.Repository;

import ai.buildingmind.dataset.DatasetModels.CapabilityEntry;
import ai.buildingmind.dataset.DatasetModels.Dataset;
import ai.buildingmind.dataset.DatasetModels.DatasetCreate;
import ai.buildingmind.dataset.DatasetModels.TimeRange;

@Repository
class DatasetRepository {

    private final JdbcClient jdbc;

    DatasetRepository(JdbcClient jdbc) {
        this.jdbc = jdbc;
    }

    List<Dataset> findAll() {
        return jdbc.sql("SELECT * FROM core.dataset ORDER BY id").query((rs, i) -> dataset(rs)).list();
    }

    Optional<Dataset> find(String id) {
        return jdbc.sql("SELECT * FROM core.dataset WHERE id = :id").param("id", id)
                .query((rs, i) -> dataset(rs)).optional();
    }

    /** Locks the dataset row for the rest of the transaction. */
    Optional<Dataset> findForUpdate(String id) {
        return jdbc.sql("SELECT * FROM core.dataset WHERE id = :id FOR UPDATE").param("id", id)
                .query((rs, i) -> dataset(rs)).optional();
    }

    /** Inserts; returns false if the id already exists. */
    boolean insert(DatasetCreate d, String createdBy) {
        return jdbc.sql("""
                        INSERT INTO core.dataset (id, name, source_uri, licence, version, created_by)
                        VALUES (:id, :name, :source, :licence, :version, :by)
                        ON CONFLICT (id) DO NOTHING
                        """)
                .param("id", d.id()).param("name", d.name()).param("source", d.sourceUri())
                .param("licence", d.licence()).param("version", d.version()).param("by", createdBy)
                .update() == 1;
    }

    void insertFile(String datasetId, DatasetStorage.StoredFile f) {
        jdbc.sql("""
                        INSERT INTO core.dataset_file (dataset_id, file_name, storage_path, size_bytes, sha256)
                        VALUES (:d, :name, :path, :size, :sha)
                        """)
                .param("d", datasetId).param("name", f.fileName()).param("path", f.storagePath())
                .param("size", f.sizeBytes()).param("sha", f.sha256())
                .update();
    }

    void upsertMapping(String datasetId, String adapter, String mappingJson, String checksum, String validationJson) {
        jdbc.sql("""
                        INSERT INTO core.dataset_mapping (dataset_id, adapter, mapping, checksum, valid, validation)
                        VALUES (:d, :adapter, CAST(:mapping AS jsonb), :checksum, true, CAST(:validation AS jsonb))
                        ON CONFLICT (dataset_id) DO UPDATE
                           SET adapter = EXCLUDED.adapter, mapping = EXCLUDED.mapping, checksum = EXCLUDED.checksum,
                               valid = EXCLUDED.valid, validation = EXCLUDED.validation
                        """)
                .param("d", datasetId).param("adapter", adapter).param("mapping", mappingJson)
                .param("checksum", checksum).param("validation", validationJson)
                .update();
    }

    boolean hasValidMapping(String datasetId) {
        return jdbc.sql("SELECT EXISTS (SELECT 1 FROM core.dataset_mapping WHERE dataset_id = :d AND valid)")
                .param("d", datasetId).query(Boolean.class).single();
    }

    void replaceCapabilities(String datasetId, Map<String, String> capabilities) {
        jdbc.sql("DELETE FROM core.dataset_capability WHERE dataset_id = :d").param("d", datasetId).update();
        capabilities.forEach((cap, status) -> jdbc.sql("""
                        INSERT INTO core.dataset_capability (dataset_id, capability, status, note)
                        VALUES (:d, :c, :s, 'declared in mapping')
                        """)
                .param("d", datasetId).param("c", cap).param("s", status).update());
    }

    List<CapabilityEntry> capabilities(String datasetId) {
        return jdbc.sql("""
                        SELECT capability, status, note FROM core.dataset_capability
                         WHERE dataset_id = :d ORDER BY capability
                        """)
                .param("d", datasetId)
                .query((rs, i) -> new CapabilityEntry(rs.getString(1), rs.getString(2), rs.getString(3)))
                .list();
    }

    void setStatus(String datasetId, String status, UUID lastJobId) {
        jdbc.sql("""
                        UPDATE core.dataset SET status = :s, last_job_id = COALESCE(CAST(:job AS uuid), last_job_id)
                         WHERE id = :d
                        """)
                .param("d", datasetId).param("s", status).param("job", lastJobId).update();
    }

    private static Dataset dataset(ResultSet rs) throws SQLException {
        OffsetDateTime start = rs.getObject("time_start", OffsetDateTime.class);
        OffsetDateTime end = rs.getObject("time_end", OffsetDateTime.class);
        TimeRange range = start == null || end == null ? null : new TimeRange(start.toInstant(), end.toInstant());
        Object job = rs.getObject("last_job_id");
        return new Dataset(rs.getString("id"), rs.getString("name"), rs.getString("source_uri"),
                rs.getString("licence"), rs.getString("version"), rs.getString("status"), range,
                job == null ? null : job.toString());
    }
}

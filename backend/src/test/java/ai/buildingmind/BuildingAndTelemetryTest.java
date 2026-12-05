package ai.buildingmind;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import static org.hamcrest.Matchers.hasSize;
import static org.hamcrest.Matchers.nullValue;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

class BuildingAndTelemetryTest extends IntegrationTestBase {

    private long tempPoint;

    @BeforeEach
    void seed() {
        db.update("INSERT INTO core.dataset (id, name, status) VALUES ('nest-test', 'NEST test', 'READY')");
        db.update("INSERT INTO core.building (id, name, timezone) VALUES ('b-test', 'Test unit', 'Europe/Zurich')");
        db.update("INSERT INTO core.building_dataset VALUES ('b-test', 'nest-test')");
        db.update("INSERT INTO core.zone (id, building_id, code, zone_type, floor_area_m2) VALUES ('z-office', 'b-test', 'office', 'office', 42.5)");
        db.update("INSERT INTO core.zone (id, building_id, code) VALUES ('z-living', 'b-test', 'living')");
        tempPoint = db.queryForObject("""
                INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                VALUES ('b-test', 'z-office', 'nest-test', 'zone_air_temperature', 'degC', 'sensor', 'temp_office')
                RETURNING id""", Long.class);
        db.update("""
                INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                VALUES ('b-test', NULL, 'nest-test', 'electric_power_total', 'kW', 'meter', 'total_active_power')""");
        // 10:00, 10:15 measured; 10:30 missing; 10:45 synthetic (quality 2). All UTC.
        db.update("""
                INSERT INTO ts.observation (point_id, ts, value, quality) VALUES
                  (?, '2022-07-15T10:00:00Z', 20.0, 0),
                  (?, '2022-07-15T10:15:00Z', 22.0, 0),
                  (?, '2022-07-15T10:45:00Z', 24.0, 2)""", tempPoint, tempPoint, tempPoint);
    }

    @Test
    void listsAndDescribesBuildings() throws Exception {
        mvc.perform(get("/api/v1/buildings").with(viewer()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.buildings", hasSize(1)))
                .andExpect(jsonPath("$.buildings[0].id").value("b-test"))
                .andExpect(jsonPath("$.buildings[0].dataset_ids[0]").value("nest-test"))
                .andExpect(jsonPath("$.buildings[0].climate_zone").value(nullValue()));

        mvc.perform(get("/api/v1/buildings/b-test").with(viewer()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.zones", hasSize(2)))
                .andExpect(jsonPath("$.zones[0].code").value("living"))
                .andExpect(jsonPath("$.zones[1].floor_area_m2").value(42.5));
    }

    @Test
    void listsPointsOptionallyByZone() throws Exception {
        mvc.perform(get("/api/v1/buildings/b-test/points").with(viewer()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.points", hasSize(2)));
        mvc.perform(get("/api/v1/buildings/b-test/points").param("zone_id", "z-office").with(viewer()))
                .andExpect(jsonPath("$.points", hasSize(1)))
                .andExpect(jsonPath("$.points[0].id").value(Long.toString(tempPoint)))
                .andExpect(jsonPath("$.points[0].point_type").value("zone_air_temperature"));
        mvc.perform(get("/api/v1/buildings/b-none/points").with(viewer()))
                .andExpect(status().isNotFound());
    }

    @Test
    void seriesKeepsEmptyBucketsAsNull() throws Exception {
        mvc.perform(get("/api/v1/telemetry/series").with(viewer())
                        .param("point_id", Long.toString(tempPoint))
                        .param("start", "2022-07-15T10:00:00Z")
                        .param("end", "2022-07-15T11:00:00Z"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.point_type").value("zone_air_temperature"))
                .andExpect(jsonPath("$.unit").value("degC"))
                .andExpect(jsonPath("$.step_min").value(15))
                .andExpect(jsonPath("$.timestamps", hasSize(4)))
                .andExpect(jsonPath("$.timestamps[0]").value("2022-07-15T10:00:00Z"))
                .andExpect(jsonPath("$.values[0]").value(20.0))
                .andExpect(jsonPath("$.values[2]").value(nullValue()))
                .andExpect(jsonPath("$.quality[2]").value(nullValue()))
                .andExpect(jsonPath("$.quality[3]").value(2));
    }

    @Test
    void seriesAveragesIntoLargerBucketsWithWorstQuality() throws Exception {
        mvc.perform(get("/api/v1/telemetry/series").with(viewer())
                        .param("point_id", Long.toString(tempPoint))
                        .param("start", "2022-07-15T10:00:00Z")
                        .param("end", "2022-07-15T11:00:00Z")
                        .param("step_min", "60"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.timestamps", hasSize(1)))
                .andExpect(jsonPath("$.values[0]").value(22.0))
                .andExpect(jsonPath("$.quality[0]").value(2));
    }

    @Test
    void seriesRejectsBadInput() throws Exception {
        mvc.perform(get("/api/v1/telemetry/series").with(viewer())
                        .param("point_id", Long.toString(tempPoint))
                        .param("start", "2022-07-15T10:00:00Z").param("end", "2022-07-15T11:00:00Z")
                        .param("step_min", "5"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.code").value("VALIDATION_FAILED"));
        mvc.perform(get("/api/v1/telemetry/series").with(viewer())
                        .param("point_id", "999999")
                        .param("start", "2022-07-15T10:00:00Z").param("end", "2022-07-15T11:00:00Z"))
                .andExpect(status().isNotFound());
        mvc.perform(get("/api/v1/telemetry/series").with(viewer())
                        .param("point_id", Long.toString(tempPoint))
                        .param("start", "2019-01-01T00:00:00Z").param("end", "2023-01-01T00:00:00Z"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.errors[0].field").value("step_min"));
        mvc.perform(get("/api/v1/telemetry/series").with(viewer())
                        .param("point_id", Long.toString(tempPoint)).param("start", "not-a-time")
                        .param("end", "2022-07-15T11:00:00Z"))
                .andExpect(status().isBadRequest());
    }
}

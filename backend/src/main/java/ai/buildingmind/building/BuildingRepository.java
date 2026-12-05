package ai.buildingmind.building;

import java.sql.Array;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;

import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.stereotype.Repository;

@Repository
class BuildingRepository {

    private static final String SELECT_BUILDING = """
            SELECT b.id, b.name, b.timezone, b.climate_zone,
                   COALESCE(array_agg(bd.dataset_id ORDER BY bd.dataset_id)
                            FILTER (WHERE bd.dataset_id IS NOT NULL), '{}') AS dataset_ids
              FROM core.building b
              LEFT JOIN core.building_dataset bd ON bd.building_id = b.id
            """;

    private final JdbcClient jdbc;

    BuildingRepository(JdbcClient jdbc) {
        this.jdbc = jdbc;
    }

    List<Building> findAll() {
        return jdbc.sql(SELECT_BUILDING + " GROUP BY b.id ORDER BY b.id")
                .query((rs, i) -> building(rs))
                .list();
    }

    Optional<Building> find(String id) {
        return jdbc.sql(SELECT_BUILDING + " WHERE b.id = :id GROUP BY b.id")
                .param("id", id)
                .query((rs, i) -> building(rs))
                .optional();
    }

    List<Zone> zones(String buildingId) {
        return jdbc.sql("""
                        SELECT id, code, zone_type, floor_area_m2 FROM core.zone
                         WHERE building_id = :b ORDER BY code
                        """)
                .param("b", buildingId)
                .query((rs, i) -> new Zone(rs.getString("id"), rs.getString("code"), rs.getString("zone_type"),
                        rs.getObject("floor_area_m2", Double.class)))
                .list();
    }

    List<Point> points(String buildingId, String zoneId) {
        return jdbc.sql("""
                        SELECT id, point_type, unit, kind, zone_id FROM core.point
                         WHERE building_id = :b AND (CAST(:z AS text) IS NULL OR zone_id = :z)
                         ORDER BY point_type, zone_id NULLS FIRST, id
                        """)
                .param("b", buildingId)
                .param("z", zoneId)
                .query((rs, i) -> new Point(Long.toString(rs.getLong("id")), rs.getString("point_type"),
                        rs.getString("unit"), rs.getString("kind"), rs.getString("zone_id")))
                .list();
    }

    private static Building building(ResultSet rs) throws SQLException {
        return new Building(rs.getString("id"), rs.getString("name"), rs.getString("timezone"),
                rs.getString("climate_zone"), textArray(rs.getArray("dataset_ids")));
    }

    static List<String> textArray(Array array) throws SQLException {
        return array == null ? List.of() : Arrays.asList((String[]) array.getArray());
    }
}

package ai.buildingmind.building;

import java.util.List;

/** contracts/openapi/backend.v1.yaml#/components/schemas/Building */
record Building(String id, String name, String timezone, String climateZone, List<String> datasetIds) {
}

/** contracts/openapi/backend.v1.yaml#/components/schemas/BuildingDetail */
record BuildingDetail(String id, String name, String timezone, String climateZone, List<String> datasetIds,
                      List<Zone> zones) {
}

/** contracts/openapi/backend.v1.yaml#/components/schemas/Zone */
record Zone(String id, String code, String zoneType, Double floorAreaM2) {
}

/** contracts/openapi/backend.v1.yaml#/components/schemas/Point. id is the numeric point id as a string. */
record Point(String id, String pointType, String unit, String kind, String zoneId) {
}

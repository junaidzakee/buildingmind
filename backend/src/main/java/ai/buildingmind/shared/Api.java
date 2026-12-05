package ai.buildingmind.shared;

/** API constants shared by all controllers. */
public final class Api {

    /** Base path of the public API; matches servers[0].url in contracts/openapi/backend.v1.yaml. */
    public static final String V1 = "/api/v1";

    /** Version of contracts/openapi/backend.v1.yaml this backend implements. */
    public static final String CONTRACT_VERSION = "1.0.0";

    private Api() {
    }
}

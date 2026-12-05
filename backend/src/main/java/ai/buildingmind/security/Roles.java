package ai.buildingmind.security;

/**
 * Realm roles (contracts/openapi/backend.v1.yaml Role). Cumulative:
 * VIEWER &lt; RESEARCHER &lt; OPERATOR &lt; ADMIN, enforced by the role hierarchy.
 * Use the constants in @PreAuthorize expressions.
 */
public final class Roles {

    public static final String VIEWER = "hasRole('VIEWER')";
    public static final String RESEARCHER = "hasRole('RESEARCHER')";
    public static final String OPERATOR = "hasRole('OPERATOR')";
    public static final String ADMIN = "hasRole('ADMIN')";

    static final String HIERARCHY = """
            ROLE_ADMIN > ROLE_OPERATOR
            ROLE_OPERATOR > ROLE_RESEARCHER
            ROLE_RESEARCHER > ROLE_VIEWER
            """;

    private Roles() {
    }
}

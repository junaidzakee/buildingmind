package ai.buildingmind;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import org.junit.jupiter.api.BeforeEach;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.testcontainers.service.connection.ServiceConnection;
import org.springframework.boot.webmvc.test.autoconfigure.AutoConfigureMockMvc;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.security.core.GrantedAuthority;
import org.springframework.security.core.authority.SimpleGrantedAuthority;
import org.springframework.security.test.web.servlet.request.SecurityMockMvcRequestPostProcessors.JwtRequestPostProcessor;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.web.servlet.MockMvc;
import org.testcontainers.postgresql.PostgreSQLContainer;

import static org.springframework.security.test.web.servlet.request.SecurityMockMvcRequestPostProcessors.jwt;

/**
 * Full application against a real PostgreSQL 16 (same image as docker-compose), with the
 * real Flyway migrations. One container is shared by all test classes; each test starts
 * from empty application tables.
 */
// Test classes share one database: only the class that tests the relay runs one (a dynamic property overrides this).
@SpringBootTest(properties = "bm.events.relay-enabled=false")
@AutoConfigureMockMvc
public abstract class IntegrationTestBase {

    @ServiceConnection
    static final PostgreSQLContainer POSTGRES = new PostgreSQLContainer("postgres:16.16-alpine");

    static final Path UPLOADS;

    static {
        POSTGRES.start();
        try {
            UPLOADS = Files.createTempDirectory("bm-uploads");
        } catch (java.io.IOException e) {
            throw new IllegalStateException(e);
        }
    }

    @DynamicPropertySource
    static void properties(DynamicPropertyRegistry registry) {
        // In tests Flyway runs as the container's superuser instead of bm_owner.
        registry.add("spring.flyway.user", POSTGRES::getUsername);
        registry.add("spring.flyway.password", POSTGRES::getPassword);
        registry.add("bm.storage.datasets-dir", UPLOADS::toString);
    }

    @Autowired
    protected MockMvc mvc;

    @Autowired
    protected JdbcTemplate db;

    @BeforeEach
    void cleanTables() {
        db.execute("""
                TRUNCATE core.dataset, core.building, ops.job, ops.outbox, iam.app_user, audit.audit_log
                RESTART IDENTITY CASCADE
                """);
    }

    /** A JWT for a user with the given realm roles (authorities as the real converter would map them). */
    protected static JwtRequestPostProcessor user(String subject, String... roles) {
        return jwt()
                .jwt(j -> j.subject(subject)
                        .claim("preferred_username", subject)
                        .claim("email", subject + "@buildingmind.test")
                        .claim("name", "Test " + subject))
                .authorities(Arrays.stream(roles)
                        .<GrantedAuthority>map(r -> new SimpleGrantedAuthority("ROLE_" + r)).toList());
    }

    protected static JwtRequestPostProcessor viewer() {
        return user("viewer", "VIEWER");
    }

    protected static JwtRequestPostProcessor researcher() {
        return user("researcher", "RESEARCHER");
    }

    protected static JwtRequestPostProcessor operator() {
        return user("operator", "OPERATOR");
    }

    protected static JwtRequestPostProcessor admin() {
        return user("admin", "ADMIN");
    }
}

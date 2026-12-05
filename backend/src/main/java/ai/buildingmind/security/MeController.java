package ai.buildingmind.security;

import java.util.List;

import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

import ai.buildingmind.shared.Api;

/** GET /me (contract operation getMe). Also refreshes the user mirror in iam.app_user. */
@RestController
class MeController {

    private final JdbcClient jdbc;

    MeController(JdbcClient jdbc) {
        this.jdbc = jdbc;
    }

    record Me(String userId, String name, String email, List<String> roles) {
    }

    @GetMapping(Api.V1 + "/me")
    @PreAuthorize(Roles.VIEWER)
    @Transactional
    Me me() {
        CurrentUser user = CurrentUser.get();
        jdbc.sql("""
                        INSERT INTO iam.app_user (subject, username, email, display_name)
                        VALUES (:sub, :username, :email, :name)
                        ON CONFLICT (subject) DO UPDATE
                           SET username = EXCLUDED.username, email = EXCLUDED.email,
                               display_name = EXCLUDED.display_name, last_seen_at = now()
                        """)
                .param("sub", user.subject())
                .param("username", user.username())
                .param("email", user.email())
                .param("name", user.displayName())
                .update();
        return new Me(user.subject(), user.displayName(), user.email(), user.roles());
    }
}

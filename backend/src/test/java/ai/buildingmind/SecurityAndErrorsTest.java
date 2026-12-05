package ai.buildingmind;

import org.junit.jupiter.api.Test;

import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.matchesPattern;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.content;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

class SecurityAndErrorsTest extends IntegrationTestBase {

    @Test
    void noTokenGives401Problem() throws Exception {
        mvc.perform(get("/api/v1/buildings"))
                .andExpect(status().isUnauthorized())
                .andExpect(content().contentTypeCompatibleWith("application/problem+json"))
                .andExpect(jsonPath("$.code").value("UNAUTHORIZED"))
                .andExpect(jsonPath("$.status").value(401));
    }

    @Test
    void userWithoutApplicationRoleIsForbidden() throws Exception {
        mvc.perform(get("/api/v1/buildings").with(user("nobody")))
                .andExpect(status().isForbidden())
                .andExpect(jsonPath("$.code").value("FORBIDDEN"))
                .andExpect(jsonPath("$.type").value("https://buildingmind.ai/problems/forbidden"));
    }

    @Test
    void viewerCannotRegisterDatasets() throws Exception {
        org.springframework.mock.web.MockMultipartFile metadata = new org.springframework.mock.web.MockMultipartFile(
                "metadata", "", "application/json", "{\"id\":\"viewer-test\",\"name\":\"x\"}".getBytes());
        mvc.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders
                        .multipart("/api/v1/datasets").file(metadata).with(viewer()))
                .andExpect(status().isForbidden())
                .andExpect(jsonPath("$.code").value("FORBIDDEN"));
        org.assertj.core.api.Assertions.assertThat(
                db.queryForObject("SELECT count(*) FROM core.dataset", Integer.class)).isZero();
    }

    @Test
    void roleHierarchyLetsAdminDoViewerThings() throws Exception {
        mvc.perform(get("/api/v1/buildings").with(admin())).andExpect(status().isOk());
        mvc.perform(get("/api/v1/audit").with(admin())).andExpect(status().isOk());
        mvc.perform(get("/api/v1/audit").with(user("op", "OPERATOR"))).andExpect(status().isForbidden());
    }

    @Test
    void meReturnsRolesAndMirrorsTheUser() throws Exception {
        mvc.perform(get("/api/v1/me").with(user("alice", "RESEARCHER")))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.user_id").value("alice"))
                .andExpect(jsonPath("$.roles[0]").value("RESEARCHER"));
        org.assertj.core.api.Assertions.assertThat(
                db.queryForObject("SELECT email FROM iam.app_user WHERE subject = 'alice'", String.class))
                .isEqualTo("alice@buildingmind.test");
    }

    @Test
    void incomingTraceIdIsKeptAndReportedInErrors() throws Exception {
        String trace = "4bf92f3577b34da6a3ce929d0e0e4736";
        mvc.perform(get("/api/v1/buildings/b-missing").with(viewer())
                        .header("traceparent", "00-" + trace + "-00f067aa0ba902b7-01"))
                .andExpect(status().isNotFound())
                .andExpect(jsonPath("$.code").value("NOT_FOUND"))
                .andExpect(jsonPath("$.trace_id").value(trace))
                .andExpect(jsonPath("$.instance").value("/api/v1/buildings/b-missing"))
                .andExpect(header().string("traceparent", containsString(trace)));
    }

    @Test
    void newTraceIsStartedWhenNoneIsSent() throws Exception {
        mvc.perform(get("/api/v1/buildings").with(viewer()))
                .andExpect(header().string("traceparent", matchesPattern("^00-[0-9a-f]{32}-[0-9a-f]{16}-01$")));
    }

    @Test
    void unknownEndpointIsDenied() throws Exception {
        mvc.perform(get("/internal/agent/policy").with(admin())).andExpect(status().isForbidden());
    }

    @Test
    void healthIsPublic() throws Exception {
        mvc.perform(get("/actuator/health")).andExpect(status().isOk());
    }
}

package ai.buildingmind.model;

import jakarta.servlet.http.HttpServletRequest;

import org.springframework.http.MediaType;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import tools.jackson.databind.JsonNode;

import ai.buildingmind.remote.Traceparent;
import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;

/**
 * GET /models (contract operation listAllModels): the trained models each Python service reports, read-only.
 * Training and activation are not offered here; activating a model stays a deliberate manual step.
 */
@RestController
class ModelController {

    private final ModelClients services;

    ModelController(ModelClients services) {
        this.services = services;
    }

    @GetMapping(path = Api.V1 + "/models", produces = MediaType.APPLICATION_JSON_VALUE)
    @PreAuthorize(Roles.VIEWER)
    JsonNode list(@RequestParam(name = "module", required = false) String module, HttpServletRequest http) {
        return services.models(module, Traceparent.of(http));
    }
}

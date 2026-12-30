package ai.buildingmind.security;

import tools.jackson.databind.json.JsonMapper;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.core.annotation.Order;
import org.springframework.http.MediaType;
import org.springframework.security.config.annotation.web.builders.HttpSecurity;
import org.springframework.security.config.http.SessionCreationPolicy;
import org.springframework.security.oauth2.jwt.JwtValidators;
import org.springframework.security.oauth2.jwt.NimbusJwtDecoder;
import org.springframework.security.oauth2.server.resource.authentication.JwtAuthenticationConverter;
import org.springframework.security.web.AuthenticationEntryPoint;
import org.springframework.security.web.SecurityFilterChain;
import org.springframework.security.web.access.AccessDeniedHandler;

import ai.buildingmind.shared.ErrorCode;
import ai.buildingmind.shared.Problems;

/**
 * The /internal routes (contracts/openapi/backend-internal.v1.yaml), for the agent's service account only: a token of the
 * same issuer whose scope claim holds agent:recommend. Keycloak gives that scope to the client bm-agentic-ai alone, so a
 * user's token never opens these routes, and a service token, which has no realm role and no buildingmind-api audience,
 * never opens /api/v1.
 */
@Configuration
class InternalApiSecurity {

    @Bean
    @Order(1)
    SecurityFilterChain internalSecurity(HttpSecurity http, SecurityProperties props, JsonMapper json) throws Exception {
        NimbusJwtDecoder decoder = NimbusJwtDecoder.withJwkSetUri(props.jwkSetUri()).build();
        decoder.setJwtValidator(JwtValidators.createDefaultWithIssuer(props.issuer()));
        AuthenticationEntryPoint unauthorized = (request, response, ex) -> {
            response.setStatus(401);
            response.setContentType(MediaType.APPLICATION_PROBLEM_JSON_VALUE);
            json.writeValue(response.getOutputStream(), Problems.of(ErrorCode.UNAUTHORIZED, "Missing or invalid service token", request));
        };
        AccessDeniedHandler forbidden = (request, response, ex) -> {
            response.setStatus(403);
            response.setContentType(MediaType.APPLICATION_PROBLEM_JSON_VALUE);
            json.writeValue(response.getOutputStream(), Problems.of(ErrorCode.FORBIDDEN, "The token lacks the scope agent:recommend", request));
        };
        http
                .securityMatcher("/internal/**")
                .csrf(csrf -> csrf.disable()) // bearer tokens only, no cookies
                .sessionManagement(s -> s.sessionCreationPolicy(SessionCreationPolicy.STATELESS))
                .authorizeHttpRequests(auth -> auth.anyRequest().hasAuthority("SCOPE_agent:recommend"))
                .oauth2ResourceServer(rs -> rs
                        // The plain converter: scopes become SCOPE_ authorities, realm roles are ignored.
                        .jwt(jwt -> jwt.decoder(decoder).jwtAuthenticationConverter(new JwtAuthenticationConverter()))
                        .authenticationEntryPoint(unauthorized)
                        .accessDeniedHandler(forbidden))
                .exceptionHandling(e -> e.authenticationEntryPoint(unauthorized).accessDeniedHandler(forbidden));
        return http.build();
    }
}

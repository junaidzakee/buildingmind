package ai.buildingmind.security;

import java.util.List;

import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Token validation settings. issuer is what tokens carry (always the browser-facing
 * Keycloak URL); jwkSetUri is where the backend fetches signing keys (may be an
 * internal address). audience must appear in the token's aud claim.
 */
@ConfigurationProperties("bm.security")
public record SecurityProperties(String issuer, String jwkSetUri, String audience, List<String> allowedOrigins) {
}

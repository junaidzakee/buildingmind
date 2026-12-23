package ai.buildingmind.security;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.security.oauth2.client.AuthorizedClientServiceOAuth2AuthorizedClientManager;
import org.springframework.security.oauth2.client.OAuth2AuthorizedClientManager;
import org.springframework.security.oauth2.client.OAuth2AuthorizedClientProviderBuilder;
import org.springframework.security.oauth2.client.OAuth2AuthorizedClientService;
import org.springframework.security.oauth2.client.registration.ClientRegistrationRepository;

/**
 * Service-to-service tokens (ARCHITECTURE section 10): the backend's own Keycloak client
 * (`bm-backend`, client credentials) gets tokens with only the scope a call needs. Tokens are
 * cached by the authorized-client service and renewed shortly before they expire. Module
 * facades build their HTTP clients with {@link ServiceTokens#interceptor}.
 */
@Configuration
class ServiceTokenConfig {

    /** Works outside a user request (no HttpServletRequest needed), unlike the default manager. */
    @Bean
    OAuth2AuthorizedClientManager serviceAuthorizedClientManager(ClientRegistrationRepository registrations,
                                                                 OAuth2AuthorizedClientService clients) {
        var manager = new AuthorizedClientServiceOAuth2AuthorizedClientManager(registrations, clients);
        manager.setAuthorizedClientProvider(OAuth2AuthorizedClientProviderBuilder.builder()
                .clientCredentials()
                .build());
        return manager;
    }
}

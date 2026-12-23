package ai.buildingmind.security;

import java.util.List;

import org.springframework.security.authentication.AnonymousAuthenticationToken;
import org.springframework.security.core.Authentication;
import org.springframework.security.core.authority.SimpleGrantedAuthority;
import org.springframework.security.oauth2.client.OAuth2AuthorizedClientManager;
import org.springframework.security.oauth2.client.OAuth2AuthorizedClientService;
import org.springframework.security.oauth2.client.web.client.OAuth2ClientHttpRequestInterceptor;
import org.springframework.stereotype.Component;

/**
 * Builds the request interceptor that adds the backend's service-account token to calls to a
 * Python service. The token belongs to the backend, not to the user who triggered the call: it is
 * requested and cached under one fixed principal, so users never share or receive it. When the
 * called service answers 401 or 403, the cached token is dropped and the next call gets a new one.
 */
@Component
public class ServiceTokens {

    /** Fixed principal (name "bm-backend-service-account") the client-credentials tokens are cached under. */
    static final Authentication SERVICE_PRINCIPAL = new AnonymousAuthenticationToken(
            "bm-service-tokens", "bm-backend-service-account", List.of(new SimpleGrantedAuthority("ROLE_SERVICE")));

    private final OAuth2AuthorizedClientManager manager;
    private final OAuth2AuthorizedClientService clients;

    ServiceTokens(OAuth2AuthorizedClientManager manager, OAuth2AuthorizedClientService clients) {
        this.manager = manager;
        this.clients = clients;
    }

    /** Interceptor for one client registration (spring.security.oauth2.client.registration.{id}). */
    public OAuth2ClientHttpRequestInterceptor interceptor(String registrationId) {
        var interceptor = new OAuth2ClientHttpRequestInterceptor(manager);
        interceptor.setClientRegistrationIdResolver(request -> registrationId);
        interceptor.setPrincipalResolver(request -> SERVICE_PRINCIPAL);
        interceptor.setAuthorizationFailureHandler(
                OAuth2ClientHttpRequestInterceptor.authorizationFailureHandler(clients));
        return interceptor;
    }
}

/** Public settings; the defaults are the local stack of docker-compose.yml. */
export const config = {
  apiUrl: import.meta.env.VITE_API_URL ?? 'http://localhost:8080/api/v1',
  oidcAuthority: import.meta.env.VITE_OIDC_AUTHORITY ?? 'http://localhost:8081/realms/buildingmind',
  oidcClientId: import.meta.env.VITE_OIDC_CLIENT_ID ?? 'buildingmind-frontend',
}

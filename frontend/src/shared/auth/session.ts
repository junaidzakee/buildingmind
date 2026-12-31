import { UserManager, WebStorageStateStore } from 'oidc-client-ts'
import { config } from '@/shared/config'

/** Authorization code flow with PKCE; tokens live in sessionStorage and end with the tab. */
export const session = new UserManager({
  authority: config.oidcAuthority,
  client_id: config.oidcClientId,
  redirect_uri: `${window.location.origin}/signed-in`,
  post_logout_redirect_uri: `${window.location.origin}/`,
  scope: 'openid profile',
  automaticSilentRenew: true,
  userStore: new WebStorageStateStore({ store: window.sessionStorage }),
})

export async function accessToken(): Promise<string | null> {
  let user = await session.getUser()
  if (user?.expired && user.refresh_token) {
    user = await session.signinSilent().catch(() => null)
  }
  return user && !user.expired ? user.access_token : null
}

export function signIn(): Promise<void> {
  return session.signinRedirect({ state: { returnTo: window.location.pathname + window.location.search } })
}

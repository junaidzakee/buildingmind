import createClient from 'openapi-fetch'
import { accessToken } from '@/shared/auth/session'
import { config } from '@/shared/config'
import { ApiError } from './errors'
import type { paths } from './schema'

/** The one way to the platform: the backend, with the user's token. Types come from contracts/openapi. */
export const api = createClient<paths>({ baseUrl: config.apiUrl })

api.use({
  async onRequest({ request }) {
    const token = await accessToken()
    if (token) request.headers.set('Authorization', `Bearer ${token}`)
    return request
  },
  onResponse({ response }) {
    if (response.status === 401) window.dispatchEvent(new Event('bm:unauthorised'))
  },
  onError() {
    return new ApiError(0, null)
  },
})

export function unwrap<T>(result: { data?: T; error?: unknown; response: Response }): T {
  if (result.error !== undefined || result.data === undefined) {
    const problem = result.error && typeof result.error === 'object' ? result.error : null
    throw new ApiError(result.response.status, problem)
  }
  return result.data
}

/** One key per user intention, so a repeated click cannot start the same thing twice. */
export function idempotencyKey(): string {
  return crypto.randomUUID()
}

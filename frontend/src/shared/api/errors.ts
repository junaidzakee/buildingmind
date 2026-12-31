import type { Schemas } from './types'

export type ErrorKind = 'missing' | 'not-ready' | 'forbidden' | 'invalid' | 'down' | 'conflict' | 'not-found' | 'other'

/** A backend problem (RFC 9457) with its stable code, or a network failure. */
export class ApiError extends Error {
  readonly code: string
  readonly status: number
  readonly errors: { field?: string; message?: string }[]
  readonly missing: string[]

  constructor(status: number, problem: Partial<Schemas['Problem']> | null) {
    super(problem?.detail ?? problem?.title ?? (status === 0 ? 'The backend cannot be reached' : `Request failed (HTTP ${status})`))
    this.name = 'ApiError'
    this.status = status
    this.code = problem?.code ?? (status === 0 ? 'DEPENDENCY_UNAVAILABLE' : 'INTERNAL')
    this.errors = problem?.errors ?? []
    this.missing = problem?.missing ?? []
  }

  get kind(): ErrorKind {
    switch (this.code) {
      case 'CAPABILITY_MISSING': return 'missing'
      case 'MODEL_NOT_READY': return 'not-ready'
      case 'FORBIDDEN': return 'forbidden'
      case 'VALIDATION_FAILED':
      case 'OUT_OF_DISTRIBUTION': return 'invalid'
      case 'DEPENDENCY_UNAVAILABLE': return 'down'
      case 'CONFLICT': return 'conflict'
      case 'NOT_FOUND': return 'not-found'
      default: return 'other'
    }
  }
}

/** Only an outage is worth another try; a refusal stays a refusal. */
export function worthRetrying(count: number, error: unknown): boolean {
  return count < 1 && error instanceof ApiError && error.kind === 'down'
}

/** What to tell the user, field messages included. */
export function explain(error: unknown): string {
  if (error instanceof ApiError) {
    const fields = error.errors.map((e) => e.message).filter(Boolean)
    return fields.length ? `${error.message}: ${fields.join('; ')}` : error.message
  }
  return error instanceof Error ? error.message : 'Something went wrong'
}

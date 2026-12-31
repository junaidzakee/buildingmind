import type { Schemas } from '@/shared/api/types'

export type Role = Schemas['Role']

const ORDER: Role[] = ['VIEWER', 'RESEARCHER', 'OPERATOR', 'ADMIN']

/** Roles are cumulative, as in the backend. The backend enforces them; the interface only explains them. */
export function hasRole(roles: readonly Role[], needed: Role): boolean {
  return roles.some((r) => ORDER.indexOf(r) >= ORDER.indexOf(needed))
}

export function topRole(roles: readonly Role[]): Role {
  return ORDER.filter((r) => roles.includes(r)).at(-1) ?? 'VIEWER'
}

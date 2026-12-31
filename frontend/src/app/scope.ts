import { useCallback } from 'react'
import { useSearchParams } from 'react-router'
import { iso, toStep } from '@/shared/lib/time'

/** Where the replay opens: ordinary occupied working hours inside the period the digital twin can simulate. */
const OPENING: Record<string, string> = {
  'b-solace': '2021-01-12T09:00:00Z',
  'b-dfab': '2021-01-12T09:00:00Z',
  'b-umar': '2021-01-12T09:00:00Z',
  'b-robod': '2021-09-28T04:00:00Z',
}
const FIRST_BUILDING = 'b-solace'
const FALLBACK = '2021-01-12T09:00:00Z'

export const openingMoment = (building: string) => Date.parse(OPENING[building] ?? FALLBACK)

/** Building and replay moment live in the URL, so every view can be bookmarked and shared. */
export function useScope() {
  const [params, setParams] = useSearchParams()
  const building = params.get('building') ?? FIRST_BUILDING
  const asked = Date.parse(params.get('at') ?? '')
  const moment = Number.isFinite(asked) ? toStep(asked) : openingMoment(building)

  const go = useCallback((next: { building?: string; moment?: number }) => {
    setParams((old) => {
      const p = new URLSearchParams(old)
      if (next.building && next.building !== (old.get('building') ?? FIRST_BUILDING)) {
        p.set('building', next.building)
        p.delete('at')
        for (const key of ['event', 'cycle', 'zone']) p.delete(key)
      }
      if (next.moment !== undefined) p.set('at', iso(toStep(next.moment)))
      return p
    }, { replace: next.building === undefined })
  }, [setParams])

  return { building, moment, momentIso: iso(moment), go }
}

/** Keeps building and moment when moving between pages, drops page-specific choices. */
export function carry(search: string): string {
  const old = new URLSearchParams(search)
  const kept = new URLSearchParams()
  for (const key of ['building', 'at']) {
    const value = old.get(key)
    if (value) kept.set(key, value)
  }
  const text = kept.toString()
  return text ? `?${text}` : ''
}

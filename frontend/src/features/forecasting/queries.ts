import { useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query'
import { api, unwrap } from '@/shared/api/client'
import { ApiError } from '@/shared/api/errors'
import type { ForecastResponse } from '@/shared/api/types'
import { RECORDED, sameBuilding } from '@/features/buildings/queries'
import { HOUR, MIN, iso } from '@/shared/lib/time'

export type Target = 'electric_power_gross' | 'electric_power_total'
export const HORIZONS = [15, 30, 60, 1440] as const
export type Horizon = (typeof HORIZONS)[number]
export type Predicted = { t: number; issued: number; value: number; lower: number | null; upper: number | null }

async function forecast(building: string, target: Target, issued: number, horizons: Horizon[]): Promise<ForecastResponse> {
  return unwrap(await api.POST('/forecasts', { body: { building_id: building, target, issue_time: iso(issued), horizons_min: horizons, include_intervals: true } }))
}

/** What the active model expects at the moment, for all four horizons. */
export const useForecast = (building: string, target: Target | null | undefined, moment: number) =>
  useQuery({
    queryKey: ['forecast', building, target, moment], enabled: Boolean(target), ...RECORDED,
    queryFn: () => forecast(building, target!, moment, [...HORIZONS]), placeholderData: sameBuilding(building),
  })

function onePoint(client: QueryClient, building: string, target: Target, horizon: Horizon, t: number): Promise<Predicted | null> {
  const issued = t - horizon * MIN
  return client.fetchQuery({
    queryKey: ['forecast-point', building, target, horizon, issued], ...RECORDED,
    queryFn: async () => {
      try {
        const p = (await forecast(building, target, issued, [horizon])).forecasts[0]
        return p ? { t: Date.parse(p.target_time), issued, value: p.value, lower: p.lower ?? null, upper: p.upper ?? null } : null
      } catch (e) {
        // A gap in the record leaves a gap in the curve; an outage or a missing model stops it.
        if (e instanceof ApiError && (e.kind === 'invalid' || e.kind === 'not-found')) return null
        throw e
      }
    },
  })
}

/** Runs the calls a few at a time, so the service and the rest of the page stay responsive. */
export async function inTurns<T, R>(items: T[], width: number, run: (item: T) => Promise<R>): Promise<R[]> {
  const out: R[] = new Array(items.length)
  let next = 0
  await Promise.all(Array.from({ length: Math.min(width, items.length) }, async () => {
    while (next < items.length) {
      const i = next++
      out[i] = await run(items[i]!)
    }
  }))
  return out
}

/** Every full hour (or step) in (start, end]. */
export function hoursBetween(start: number, end: number, step = HOUR): number[] {
  const out: number[] = []
  for (let t = Math.floor(start / step) * step + step; t <= end; t += step) out.push(t)
  return out
}

/**
 * The curve one horizon draws: each point was forecast `horizon` minutes before its own time.
 * With 1440 minutes the curve reaches 24 hours past the moment and still uses nothing recorded after it.
 */
export function useCurve(building: string, target: Target | null | undefined, horizon: Horizon, start: number, end: number, step = HOUR) {
  const client = useQueryClient()
  const times = hoursBetween(start, end, step)
  const queryKey = ['curve', building, target, horizon, times[0], times.at(-1), step]
  return useQuery({
    queryKey, enabled: Boolean(target) && times.length > 0,
    queryFn: async () => {
      const known: Predicted[] = []
      await inTurns(times, 4, async (t) => {
        const p = await onePoint(client, building, target!, horizon, t)
        if (p) known.push(p)
        // The line grows while the model answers.
        if (known.length % 8 === 0 && known.length) client.setQueryData(queryKey, [...known].sort((a, b) => a.t - b.t))
      })
      return known.sort((a, b) => a.t - b.t)
    },
    placeholderData: sameBuilding(building), ...RECORDED,
  })
}

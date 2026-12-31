import { useMemo } from 'react'
import { useQueries, useQuery, type Query } from '@tanstack/react-query'
import { api, unwrap } from '@/shared/api/client'
import type { Point, Zone } from '@/shared/api/types'
import { samples, sumSeries, type Sample } from '@/shared/lib/series'
import { DAY, STEP, iso } from '@/shared/lib/time'

/** Recorded history does not change; it is fetched once. */
export const RECORDED = { staleTime: Infinity, gcTime: 30 * 60_000 }

/** Keeps the last answer on screen while the moment moves, but never another building's. */
export function sameBuilding<T>(building: string) {
  return (previous: T | undefined, query: Query<T, Error, T, readonly unknown[]> | undefined): T | undefined =>
    query?.queryKey[1] === building ? previous : undefined
}

export const useBuildings = () =>
  useQuery({ queryKey: ['buildings'], queryFn: async () => unwrap(await api.GET('/buildings')).buildings, ...RECORDED })

export const useBuilding = (id: string) =>
  useQuery({
    queryKey: ['building', id],
    queryFn: async () => unwrap(await api.GET('/buildings/{building_id}', { params: { path: { building_id: id } } })), ...RECORDED,
  })

export const usePoints = (id: string) =>
  useQuery({
    queryKey: ['points', id],
    queryFn: async () => unwrap(await api.GET('/buildings/{building_id}/points', { params: { path: { building_id: id } } })).points,
    ...RECORDED,
  })

export const useBuildingState = (building: string, momentIso: string) =>
  useQuery({
    queryKey: ['state', building, momentIso] as const,
    queryFn: async () => unwrap(await api.GET('/twin/state', { params: { query: { building_id: building, at: momentIso } } })),
    placeholderData: sameBuilding(building), ...RECORDED,
  })

export const useCapabilities = (dataset: string | undefined) =>
  useQuery({
    queryKey: ['capabilities', dataset], enabled: Boolean(dataset),
    queryFn: async () => unwrap(await api.GET('/datasets/{dataset_id}/capabilities', { params: { path: { dataset_id: dataset! } } })),
    ...RECORDED,
  })

export type ModelModule = 'forecasting' | 'occupancy-comfort' | 'anomaly-detection' | 'digital-twin'
export const useModels = (module: ModelModule) =>
  useQuery({
    queryKey: ['models', module], staleTime: 5 * 60_000,
    queryFn: async () => unwrap(await api.GET('/models', { params: { query: { module } } })).models,
  })

async function fetchSeries(pointId: string, start: number, end: number, stepMin: number): Promise<Sample[]> {
  return samples(unwrap(await api.GET('/telemetry/series', {
    params: { query: { point_id: pointId, start: iso(start), end: iso(end), step_min: stepMin } },
  })))
}

export type SeriesResult = { data: Sample[] | undefined; error: unknown; isPending: boolean; refetch: () => void }

/** Several meters added up step by step (or one). */
export function useSummedSeries(ids: string[], start: number, end: number, stepMin: number): SeriesResult {
  const results = useQueries({
    queries: ids.map((id) => ({
      queryKey: ['series', id, start, end, stepMin], queryFn: () => fetchSeries(id, start, end, stepMin), ...RECORDED,
    })),
  })
  const ready = ids.length > 0 && results.every((r) => r.data)
  const stamp = results.map((r) => r.dataUpdatedAt).join()
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const data = useMemo(() => (ready ? sumSeries(results.map((r) => r.data!)) : undefined), [ready, stamp, ids.join()])
  return {
    data, error: results.find((r) => r.error)?.error ?? null, isPending: !ready, refetch: () => results.forEach((r) => void r.refetch()),
  }
}

/** One series per key, for example one per room. */
export function useSeriesByKey(points: { key: string; id: string }[], start: number, end: number, stepMin: number) {
  const results = useQueries({
    queries: points.map((p) => ({
      queryKey: ['series', p.id, start, end, stepMin], queryFn: () => fetchSeries(p.id, start, end, stepMin), ...RECORDED,
    })),
  })
  const stamp = results.map((r) => r.dataUpdatedAt).join()
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const data = useMemo(() => new Map(points.flatMap((p, i) => (results[i]?.data ? [[p.key, results[i].data] as const] : []))), [stamp, points.map((p) => p.id).join()])
  return {
    data, isPending: results.some((r) => r.isPending), error: results.find((r) => r.error)?.error ?? null,
    refetch: () => results.forEach((r) => void r.refetch()),
  }
}

export type Load = { ids: string[]; label: string; target: 'electric_power_gross' | 'electric_power_total' | null; metered: 'building' | 'rooms' }

/** The electric load a building can show: the forecast target when it is metered, else the sum of its room meters. */
export function loadOf(points: Point[] | undefined): Load | null {
  if (!points) return null
  for (const target of ['electric_power_gross', 'electric_power_total'] as const) {
    const meter = points.find((p) => p.point_type === target && !p.zone_id)
    if (meter) return { ids: [meter.id], label: 'Electric load', target, metered: 'building' }
  }
  const rooms = points.filter((p) => ['lighting_power', 'plug_power', 'fan_power'].includes(p.point_type))
  return rooms.length ? { ids: rooms.map((p) => p.id), label: 'Room electricity (lights, sockets, fans)', target: null, metered: 'rooms' } : null
}

const RECORD_FROM = Date.UTC(2019, 0, 1)
const RECORD_TO = Date.UTC(2025, 0, 1)

/** Daily mean load of the whole record and where the record begins and ends. */
export function useRecord(building: string) {
  const points = usePoints(building)
  const load = useMemo(() => loadOf(points.data), [points.data])
  const daily = useSummedSeries(load?.ids ?? [], RECORD_FROM, RECORD_TO, 1440)
  const known = useMemo(() => daily.data?.filter((p) => p.v !== null) ?? [], [daily.data])
  // The first and last day are looked at step by step: the record rarely begins or ends at midnight UTC.
  const first = known[0]?.t ?? null
  const last = known.at(-1)?.t ?? null
  const ids = first === null ? [] : (load?.ids ?? [])
  const head = useSummedSeries(ids, first ?? 0, (first ?? 0) + DAY, 15)
  const tail = useSummedSeries(ids, last ?? 0, (last ?? 0) + DAY, 15)
  return useMemo(() => ({
    load, daily: known, error: daily.error ?? points.error,
    start: first === null ? null : (head.data?.find((p) => p.v !== null)?.t ?? first),
    end: last === null ? null : (tail.data?.findLast((p) => p.v !== null)?.t ?? last + DAY - STEP) + STEP,
  }), [known, daily.error, load, points.error, first, last, head.data, tail.data])
}

/** "Room 371", "Office", "Room 1": the building's own room codes in readable form. */
export function zoneName(zone: Zone | undefined, id?: string): string {
  if (!zone) return id ?? ''
  if (/^\d+$/.test(zone.code)) return `Room ${zone.code}`
  const numbered = /^room(\d+)$/.exec(zone.code)
  if (numbered) return `Room ${numbered[1]}`
  return zone.code.charAt(0).toUpperCase() + zone.code.slice(1)
}

export const zoneKind = (zone: Zone) => zone.zone_type?.replaceAll('_', ' ').replace('residential ', '') ?? 'room'

/** Room names of a building by zone id. */
export function useZoneNames(building: string): (id: string) => string {
  const { data } = useBuilding(building)
  return (id) => zoneName(data?.zones.find((z) => z.id === id), id)
}

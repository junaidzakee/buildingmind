import { useQuery } from '@tanstack/react-query'
import { api, unwrap } from '@/shared/api/client'
import { RECORDED, sameBuilding } from '@/features/buildings/queries'

/** Presence, count, temperature, humidity and PMV per room for the next hour and day. */
export const useComfort = (building: string, zones: string[] | undefined, momentIso: string) =>
  useQuery({
    queryKey: ['comfort', building, momentIso, zones?.join()], enabled: Boolean(zones?.length), ...RECORDED, placeholderData: sameBuilding(building),
    queryFn: async () =>
      unwrap(await api.POST('/comfort/forecast', { body: { building_id: building, zone_ids: zones!, issue_time: momentIso, horizons_min: [15, 30, 60, 1440], standard: 'ISO7730_PMV' } })),
  })

export const useZoneScore = (zone: string | undefined, start: string, end: string) =>
  useQuery({
    queryKey: ['score', zone, start, end], enabled: Boolean(zone), ...RECORDED,
    queryFn: async () =>
      unwrap(await api.GET('/comfort/zones/{zone_id}/score', { params: { path: { zone_id: zone! }, query: { start, end } } })),
  })

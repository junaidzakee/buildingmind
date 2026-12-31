import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api, unwrap } from '@/shared/api/client'
import type { AnomalyEvent } from '@/shared/api/types'

export const useAnomalies = (building: string) =>
  useQuery({
    queryKey: ['anomalies', building], staleTime: 30_000,
    queryFn: async () => unwrap(await api.GET('/anomalies', { params: { query: { building_id: building, limit: 500 } } })).events,
  })

export type NewStatus = 'ACKNOWLEDGED' | 'RESOLVED' | 'FALSE_POSITIVE'

export function useSetStatus() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: async (v: { id: string; status: NewStatus; note: string }) =>
      unwrap(await api.PATCH('/anomalies/{anomaly_id}', { params: { path: { anomaly_id: v.id } }, body: { status: v.status, ...(v.note ? { note: v.note } : {}) } })),
    onSettled: () => client.invalidateQueries({ queryKey: ['anomalies'] }),
  })
}

export function useDetect() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: async (v: { building: string; start: string; end: string }): Promise<AnomalyEvent[]> => {
      const answer = unwrap(await api.POST('/anomalies/detect', { body: { building_id: v.building, window: { start: v.start, end: v.end }, context_aware: true } }))
      return 'events' in answer ? answer.events : []
    },
    onSettled: () => client.invalidateQueries({ queryKey: ['anomalies'] }),
  })
}

export const SEVERITIES = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'] as const
export const severityTone = { LOW: 'idle', MEDIUM: 'warning', HIGH: 'serious', CRITICAL: 'critical' } as const

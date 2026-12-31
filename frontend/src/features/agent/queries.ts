import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api, idempotencyKey, unwrap } from '@/shared/api/client'
import type { AgentPolicy, Cycle } from '@/shared/api/types'

const FRESH = { staleTime: 15_000, refetchOnWindowFocus: true }
const MOVING: Cycle['status'][] = ['RUNNING', 'ACTING', 'EVALUATING']
/** Still changing on the server: working, or a person has answered and the safety check and the action are to come. */
export const isMoving = (c: Cycle) =>
  MOVING.includes(c.status) || (c.status === 'AWAITING_APPROVAL' && Boolean(c.recommendation?.status) && c.recommendation?.status !== 'PENDING')

export const useCycles = (building: string) =>
  useQuery({
    queryKey: ['cycles', building], ...FRESH,
    queryFn: async () => unwrap(await api.GET('/agent/cycles', { params: { query: { building_id: building, limit: 100 } } })).cycles,
    refetchInterval: (q) => (q.state.data?.some(isMoving) ? 2500 : false),
  })

export const usePending = (building: string) =>
  useQuery({
    queryKey: ['recommendations', building, 'PENDING'], ...FRESH, refetchInterval: 60_000,
    queryFn: async () =>
      unwrap(await api.GET('/agent/recommendations', { params: { query: { building_id: building, status: 'PENDING' } } })).recommendations,
  })

export const usePolicy = (building: string) =>
  useQuery({
    queryKey: ['policy', building], ...FRESH,
    queryFn: async () => unwrap(await api.GET('/agent/policy', { params: { query: { building_id: building } } })),
  })

export const useExperiments = () =>
  useQuery({ queryKey: ['experiments'], ...FRESH, queryFn: async () => unwrap(await api.GET('/experiments')).experiments })

function useRefresh() {
  const client = useQueryClient()
  return () => {
    for (const key of ['cycles', 'recommendations', 'policy']) void client.invalidateQueries({ queryKey: [key] })
  }
}

export function useDecide() {
  return useMutation({
    mutationFn: async (v: { id: string; decision: 'APPROVED' | 'REJECTED'; note: string }) =>
      unwrap(await api.POST('/agent/recommendations/{recommendation_id}/decision', {
        params: { path: { recommendation_id: v.id }, header: { 'Idempotency-Key': idempotencyKey() } },
        body: { decision: v.decision, ...(v.note ? { note: v.note } : {}) },
      })),
    onSettled: useRefresh(),
  })
}

export function useStartCycle() {
  return useMutation({
    mutationFn: async (v: { building: string; policy: Cycle['policy']; scope: NonNullable<Cycle['scope']>; at: string }) =>
      unwrap(await api.POST('/agent/cycles', {
        params: { header: { 'Idempotency-Key': idempotencyKey() } },
        body: { building_id: v.building, policy: v.policy, scope: v.scope, simulation_time: v.at },
      })),
    onSettled: useRefresh(),
  })
}

export function useSavePolicy() {
  return useMutation({
    mutationFn: async (policy: AgentPolicy) => unwrap(await api.PUT('/agent/policy', { body: policy })),
    onSettled: useRefresh(),
  })
}

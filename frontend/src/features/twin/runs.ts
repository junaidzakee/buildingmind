import { useMutation } from '@tanstack/react-query'
import { create } from 'zustand'
import { api, unwrap } from '@/shared/api/client'
import type { ScenarioResult } from '@/shared/api/types'
import { iso } from '@/shared/lib/time'
import { toActions, type Draft } from './logic'

export type Run = { id: string; building: string; start: number; draft: Draft; title: string; result: ScenarioResult }

type Store = { runs: Run[]; current: string | null; add: (r: Run) => void; show: (id: string | null) => void; remove: (id: string) => void }

/** The server can return one stored scenario but not list them, so the comparison lasts as long as the page is open. */
export const useRuns = create<Store>((set) => ({
  runs: [], current: null,
  add: (r) => set((s) => ({ runs: [...s.runs, r].slice(-12), current: r.id })),
  show: (current) => set({ current }),
  remove: (id) => set((s) => ({ runs: s.runs.filter((r) => r.id !== id), current: s.current === id ? null : s.current })),
}))

export function useSimulate() {
  const add = useRuns((s) => s.add)
  return useMutation({
    mutationFn: async (v: { building: string; start: number; draft: Draft; title: string; strict: boolean }) =>
      unwrap(await api.POST('/twin/scenarios', {
        body: { building_id: v.building, start: iso(v.start), horizon_min: v.draft.horizon, actions: toActions(v.draft), include_trajectories: true, reject_out_of_distribution: v.strict },
      })),
    onSuccess: (result, v) => add({ id: result.scenario_id ?? crypto.randomUUID(), building: v.building, start: v.start, draft: v.draft, title: v.title, result }),
  })
}

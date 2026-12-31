import type { ModelSummary } from '@/shared/api/types'
import type { Horizon } from './queries'

/** A stored score, or null where the model was not scored for it. */
export function metric(m: ModelSummary, key: string): number | null {
  const v: unknown = m.metrics?.[key]
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}

export type Contender = { model: ModelSummary; validation: number; test: number | null; active: boolean }

/**
 * One model per algorithm for a building and horizon (a building has one forecast target), chosen by its validation error (never by its test error),
 * plus the model in use. Sorted by validation error.
 */
export function contenders(models: ModelSummary[], building: string, horizon: Horizon): Contender[] {
  const best = new Map<string, Contender>()
  for (const model of models) {
    if (model.building_id !== building || !['ACTIVE', 'READY'].includes(model.status)) continue
    const validation = metric(model, `val_h${horizon}_mae`)
    if (validation === null) continue
    const active = model.status === 'ACTIVE'
    const next = { model, validation, test: metric(model, `test_h${horizon}_mae`), active }
    const held = best.get(model.algorithm)
    if (!held || active || (!held.active && validation < held.validation)) best.set(model.algorithm, next)
  }
  return [...best.values()].sort((a, b) => a.validation - b.validation)
}

export const activeModel = (models: ModelSummary[], building: string) => models.find((m) => m.building_id === building && m.status === 'ACTIVE')

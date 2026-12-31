import type { Experiment, Schemas } from '@/shared/api/types'

export type Week = { key: string; building: string; start: string; end: string; result: Schemas['ExperimentResult']; metrics: Schemas['PolicyMetrics'][] }

/** Runs scored before this version counted savings in hours when heating or cooling was off; they are left out. */
export const SCORING = 2
const ORDER = ['RULE_BASED', 'OPTIMISATION', 'AGENTIC']

/**
 * One entry per week of one building. Runs of the same week are joined only when they were scored the same way against the
 * same baseline; for each policy the run that also has costs is kept.
 */
export function weeks(experiments: Experiment[], building: string): Week[] {
  const out = new Map<string, Week>()
  for (const e of experiments) {
    const r = e.result
    if (e.building_id !== building || e.status !== 'SUCCEEDED' || !r || r.scoring !== SCORING) continue
    const key = [r.period.start, r.period.end, r.environment, (r.baseline?.energy_kwh ?? 0).toFixed(2)].join('|')
    const held = out.get(key) ?? { key, building, start: r.period.start, end: r.period.end, result: r, metrics: [] }
    for (const m of r.metrics) {
      const i = held.metrics.findIndex((x) => x.policy === m.policy)
      if (i < 0) held.metrics.push(m)
      else if (held.metrics[i]!.cost_savings == null && m.cost_savings != null) held.metrics[i] = m
    }
    if (held.result.currency == null && r.currency != null) held.result = r
    held.metrics.sort((a, b) => ORDER.indexOf(a.policy) - ORDER.indexOf(b.policy))
    out.set(key, held)
  }
  return [...out.values()].sort((a, b) => b.start.localeCompare(a.start))
}

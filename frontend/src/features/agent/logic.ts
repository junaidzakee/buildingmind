import type { Action, Cycle, Recommendation } from '@/shared/api/types'
import { num, words } from '@/shared/lib/format'
import { duration } from '@/shared/lib/time'
import type { Tone } from '@/shared/ui/blocks'

export const STAGES = ['Observation', 'Analysis', 'Recommendation', 'Human approval', 'Execution', 'Verification'] as const
export type StageState = 'done' | 'now' | 'waiting' | 'stopped' | 'skipped'
export type Stage = { name: (typeof STAGES)[number]; state: StageState; text: string }

const nodes = (c: Cycle, ...names: string[]) => c.steps.filter((s) => names.some((n) => s.node === n || s.node.startsWith(`${n}.`)))
/** Service shorthand to readable signs; the words stay the service's own. */
export const tidy = (s: string) => s.replaceAll(' degC', ' °C').replaceAll('>=', '≥').replaceAll('<=', '≤').replace(/^act: /, 'Act: ').replace(/^(.)/, (c) => c.toUpperCase())

/** A service text for people: room names instead of ids, readable units. The statements are not touched. */
export const plain = (s: string, room: (id: string) => string) =>
  tidy(s.replace(/\bz-[a-z0-9]+(?:-[a-z0-9]+)*/g, (id) => room(id))).replace(/ degc\b/g, ' °C')

const last = <T,>(list: T[]): T | undefined => list.at(-1)

const BLOCKED: Record<string, string> = {
  KILL_SWITCH: 'the kill switch is on', AUTONOMY_OFF: 'the room is switched off for the agent', NOT_APPROVED: 'nobody approved it',
  OUT_OF_CATALOGUE: 'this action is not allowed in the room', OUT_OF_BOUNDS: 'it would leave the hard temperature limits',
  RATE_LIMIT: 'too many actions within an hour', CONCURRENCY_LIMIT: 'another action is still running',
  OUT_OF_DISTRIBUTION: 'the twin does not know such conditions', EXPIRED: 'it had expired',
}
/** Why the action service refused, from the codes in the last step. */
export function blockedBecause(c: Cycle): string | null {
  const said = last(nodes(c, 'act'))?.summary ?? ''
  const reasons = Object.keys(BLOCKED).filter((k) => new RegExp(`\\b${k}\\b`).test(said)).map((k) => BLOCKED[k]!)
  return reasons.length ? reasons.join(', ') : null
}

/** Where one decision cycle really is. Every word comes from the stored cycle and the status of its recommendation. */
export function stages(c: Cycle): Stage[] {
  const running = c.status === 'RUNNING'
  const failed = c.status === 'FAILED'
  const observed = nodes(c, 'observe')
  const analysed = nodes(c, 'reason', 'triage', 'plan', 'simulate', 'validate_comfort', 'optimise', 'decide')
  const rec = c.recommendation
  const status = rec?.status
  const rest = (state: StageState, text: string) => ({ state, text })

  const observation = observed.length ? rest('done', tidy(last(observed)!.summary)) : rest(running ? 'now' : failed ? 'stopped' : 'waiting', running ? 'Reading the building' : 'Not reached')
  const analysis = analysed.length
    ? rest(running && !rec ? 'now' : 'done', tidy(last(analysed)!.summary))
    : rest(failed ? 'stopped' : running ? 'waiting' : 'skipped', 'Not reached')
  const recommendation = rec
    ? rest('done', `Expects to save ${num(rec.expected_saving_pct, 1)}% (simulated)`)
    : rest(running ? 'waiting' : failed ? 'stopped' : 'skipped', running ? 'Not yet' : failed ? 'The cycle failed' : c.no_action_reason ?? 'No action worth taking')

  let approval = rest('skipped', 'Nothing to approve')
  let execution = rest('skipped', 'Nothing was applied')
  if (rec) {
    if (status === 'PENDING') { approval = rest('now', 'Waiting for a person'); execution = rest('waiting', 'Not applied') }
    else if (status === 'APPROVED') { approval = rest('done', 'Approved'); execution = rest('now', 'Approved, not applied yet') }
    else if (status === 'APPLIED' || status === 'REVERTED') {
      approval = c.autonomy_mode === 'AUTO_WITHIN_LIMITS' ? rest('done', 'Released by the automatic mode, within the limits') : rest('done', 'Approved')
      execution = rest('done', status === 'APPLIED' ? 'Applied in simulation' : 'Applied in simulation, then ended')
    }
    else if (status === 'REJECTED') { approval = rest('stopped', 'Rejected by a person'); execution = rest('skipped', 'Not applied') }
    else if (status === 'EXPIRED') { approval = rest('stopped', 'Expired without an answer'); execution = rest('skipped', 'Not applied') }
    else if (status === 'BLOCKED') { const why = blockedBecause(c); approval = rest('done', 'The safety rules had the last word'); execution = rest('stopped', `Not applied${why ? `: ${why}` : ', stopped by the safety rules'}`) }
    else { approval = rest('waiting', 'No record yet'); execution = rest('waiting', 'Not applied') }
  }
  const o = c.outcome
  const verification = o
    ? rest('done', `${num(o.realised_saving_pct, 1)}% ${o.evaluated_with === 'MEASURED' ? 'worked out from measured data' : 'in the twin over the time after'}`)
    : status === 'APPLIED' ? rest('now', 'Check is still running') : rest(status === 'PENDING' || status === 'APPROVED' ? 'waiting' : 'skipped', 'No action to check')
  return [observation, analysis, recommendation, approval, execution, verification].map((s, i) => ({ name: STAGES[i]!, ...s }))
}

export function recommendationStatus(status: Recommendation['status']): { tone: Tone; text: string } {
  switch (status) {
    case 'PENDING': return { tone: 'warning', text: 'Waits for approval' }
    case 'APPROVED': return { tone: 'predicted', text: 'Approved, not applied yet' }
    case 'APPLIED': return { tone: 'simulated', text: 'Applied in simulation' }
    case 'REVERTED': return { tone: 'simulated', text: 'Applied in simulation, ended' }
    case 'REJECTED': return { tone: 'idle', text: 'Rejected' }
    case 'EXPIRED': return { tone: 'idle', text: 'Expired' }
    case 'BLOCKED': return { tone: 'critical', text: 'Stopped by safety rules' }
    default: return { tone: 'idle', text: 'No status' }
  }
}

export function cycleStatus(c: Cycle): { tone: Tone; text: string } {
  if (c.recommendation?.status) return recommendationStatus(c.recommendation.status)
  switch (c.status) {
    case 'RUNNING': case 'ACTING': case 'EVALUATING': return { tone: 'predicted', text: 'Working' }
    case 'FAILED': return { tone: 'critical', text: 'Failed' }
    case 'NO_ACTION': return { tone: 'good', text: 'No action needed' }
    default: return { tone: 'idle', text: words(c.status) }
  }
}

/** "reduced to 50% for 1 h, from 4 h on" */
export function actionText(a: Action): string {
  const from = a.start_offset_min ? `, starting ${duration(a.start_offset_min)} later` : ''
  const how = `for ${duration(a.duration_min)}${from}`
  switch (a.action_type) {
    case 'SET_SETPOINT': return `setpoint ${num(a.value, 1)} °C ${how}`
    case 'HVAC_REDUCE': return `heating and cooling at ${num((a.value ?? 0) * 100, 0)}% ${how}`
    case 'HVAC_OFF': return `heating and cooling off ${how}`
    case 'LIGHTING_OFF': return `lights off while empty ${how}`
    default: return `${words(a.action_type).toLowerCase()} ${how}`
  }
}

/** The language model that wrote the explanation, or none. */
export const languageModel = (c: Cycle): string | null => c.steps.map((s) => s.llm?.model).find(Boolean) ?? null

/** Plain reading of how risky the record itself says an action is. Not a model output. */
export function risk(c: Cycle): { tone: Tone; text: string }[] {
  const rec = c.recommendation
  if (!rec) return []
  const out: { tone: Tone; text: string }[] = []
  const added = rec.expected_comfort?.violation_zone_h
  if (added != null) out.push(added > 0 ? { tone: 'serious', text: `${num(added, 2)} room-hours outside the comfort limits expected` } : { tone: 'good', text: 'No extra time outside the comfort limits expected' })
  const pmv = rec.expected_comfort?.max_abs_pmv
  if (pmv != null) out.push({ tone: pmv > 0.7 ? 'serious' : pmv > 0.5 ? 'warning' : 'good', text: `Largest PMV ${num(pmv, 2)} away from neutral` })
  if (c.steps.some((s) => s.node === 'guard')) out.push({ tone: 'idle', text: `Safety rules: ${last(nodes(c, 'guard'))!.summary}` })
  return out
}

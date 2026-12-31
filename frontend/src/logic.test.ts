import { describe, expect, it } from 'vitest'
import { describe as tell } from '@/app/activity'
import { carry } from '@/app/scope'
import { weeks } from '@/features/agent/comparisons'
import { actionText, cycleStatus, plain, recommendationStatus, stages } from '@/features/agent/logic'
import { isMoving } from '@/features/agent/queries'
import { evidenceShares, filterEvents, scoreOf } from '@/features/anomalies/logic'
import { runs } from '@/features/comfort/Ribbon'
import { contenders } from '@/features/forecasting/models'
import { hoursBetween, inTurns } from '@/features/forecasting/queries'
import { problems, toActions, verdict, type Draft } from '@/features/twin/logic'
import { ApiError, explain, worthRetrying } from '@/shared/api/errors'
import type { AnomalyEvent, Cycle, Experiment, ModelSummary, Recommendation, ScenarioResult } from '@/shared/api/types'
import { kw, NONE, num, signed } from '@/shared/lib/format'
import { DAY, HOUR, STEP, fromInput, fromWall, toInput, toWall } from '@/shared/lib/time'

// Values here are made up to exercise the logic. None of them is a result of the project.
const as = <T,>(v: unknown) => v as T
const T0 = Date.UTC(2021, 0, 12, 9)

describe('time', () => {
  it('reads and writes building time across daylight saving', () => {
    for (const t of [Date.UTC(2021, 0, 12, 9), Date.UTC(2021, 6, 1, 12), Date.UTC(2021, 2, 28, 3)]) expect(fromWall(toWall(t, 'Europe/Zurich'), 'Europe/Zurich')).toBe(t)
    expect(toInput(T0, 'Asia/Singapore')).toBe('2021-01-12T17:00')
    expect(fromInput('2021-01-12T10:00', 'Europe/Zurich')).toBe(T0)
  })
})

describe('numbers', () => {
  it('shows a missing value as a dash, never as zero', () => {
    expect([num(null), kw(undefined), num(NaN), signed(null)]).toEqual([NONE, NONE, NONE, NONE])
    expect(kw(0)).toBe('0.00')
  })
})

describe('links', () => {
  it('keeps building and moment, drops page choices', () => {
    expect(carry('?building=b-dfab&event=1&at=2021-01-12T09:00:00Z')).toBe('?building=b-dfab&at=2021-01-12T09%3A00%3A00Z')
    expect(carry('?cycle=1')).toBe('')
  })
})

describe('errors', () => {
  const refuse = (status: number, code: string) => new ApiError(status, as({ code, title: 'No', errors: [{ field: 'x', message: 'too big' }] }))
  it('tries again only after an outage', () => {
    expect(worthRetrying(0, new ApiError(0, null))).toBe(true)
    expect(worthRetrying(0, refuse(422, 'CAPABILITY_MISSING'))).toBe(false)
    expect(worthRetrying(0, refuse(403, 'FORBIDDEN'))).toBe(false)
  })
  it('passes on what the server says', () => expect(explain(refuse(422, 'VALIDATION_FAILED'))).toBe('No: too big'))
})

const rec = (status: Recommendation['status']): Recommendation => as({ id: 'r', status, expected_saving_pct: 12, actions: [], rationale: '', evidence: {} })
const cycle = (part: object): Cycle => as({ cycle_id: 'c', building_id: 'b', status: 'COMPLETED', policy: 'OPTIMISATION', steps: [{ node: 'observe', summary: '2 zones' }, { node: 'decide', summary: 'act' }], ...part })

describe('what a decision may be called', () => {
  it('never says executed before the action is applied', () => {
    for (const status of ['PENDING', 'APPROVED', 'REJECTED', 'EXPIRED', 'BLOCKED'] as const) {
      const execution = stages(cycle({ recommendation: rec(status) }))[4]!
      expect(execution.state).not.toBe('done')
      expect(execution.text).toMatch(/not applied/i)
      expect(recommendationStatus(status).text).not.toMatch(/^applied/i)
    }
  })
  it('says applied in simulation, never just applied', () => {
    expect(stages(cycle({ recommendation: rec('APPLIED') }))[4]).toMatchObject({ state: 'done', text: 'Applied in simulation' })
    expect(cycleStatus(cycle({ recommendation: rec('REVERTED') })).text).toBe('Applied in simulation, ended')
  })
  it('says why the safety rules stopped an approved action', () => {
    const c = cycle({ recommendation: rec('BLOCKED'), steps: [{ node: 'act', summary: 'blocked: CONCURRENCY_LIMIT' }] })
    expect(stages(c)[4]).toMatchObject({ state: 'stopped', text: 'Not applied: another action is still running' })
  })
  it('keeps watching after a person has answered', () => {
    const waiting = (s: Recommendation['status']) => isMoving(cycle({ status: 'AWAITING_APPROVAL', recommendation: rec(s) }))
    expect([waiting('PENDING'), waiting('APPROVED'), waiting('REJECTED')]).toEqual([false, true, true])
  })
  it('waits for a person while pending', () => expect(stages(cycle({ recommendation: rec('PENDING') }))[3]).toMatchObject({ state: 'now', text: 'Waiting for a person' }))
  it('tells automatic release from approval', () => {
    expect(stages(cycle({ recommendation: rec('APPLIED'), autonomy_mode: 'AUTO_WITHIN_LIMITS' }))[3]!.text).toMatch(/automatic/)
  })
  it('gives the reason when nothing is recommended', () => expect(stages(cycle({ status: 'NO_ACTION', no_action_reason: 'Heating is off' }))[2]).toMatchObject({ state: 'skipped', text: 'Heating is off' }))
  it('reads actions and ids in plain words', () => {
    expect(actionText(as({ action_type: 'HVAC_REDUCE', value: 0.5, start_offset_min: 60, duration_min: 90 }))).toBe('heating and cooling at 50% for 1 h 30 min, starting 1 h later')
    expect(plain('z-solace-office is at 21.8 degc.', () => 'Office')).toBe('Office is at 21.8 °C.')
  })
})

describe('notifications', () => {
  const event = (type: string, data: object) => tell(as({ id: '1', type: `ai.buildingmind.${type}.v1`, time: '', data }))
  it('names the approval that is needed and ignores technical events', () => {
    expect(event('recommendation.created', { expected_saving_pct: 5, requires_approval: true })!.text).toMatch(/waits for approval/)
    expect(event('job.updated', {})).toBeNull()
  })
})

describe('policy comparison', () => {
  const run = (policy: string, extra: object = {}, cost: number | null = null): Experiment => as({
    building_id: 'b', status: 'SUCCEEDED', result: { scoring: 2, environment: 'DATA_DRIVEN_TWIN', period: { start: '2021-02-08', end: '2021-02-15' }, baseline: { energy_kwh: 10 }, currency: cost ? 'CHF' : null, metrics: [{ policy, cost_savings: cost }], ...extra },
  })
  it('leaves out old scoring and other buildings', () => {
    expect(weeks([run('AGENTIC', { scoring: 1 }), run('AGENTIC', { scoring: undefined })], 'b')).toHaveLength(0)
    expect(weeks([run('AGENTIC')], 'other')).toHaveLength(0)
  })
  it('joins runs of one week only on the same baseline and keeps costs', () => {
    const w = weeks([run('AGENTIC'), run('RULE_BASED'), run('RULE_BASED', {}, 2), run('OPTIMISATION', { baseline: { energy_kwh: 11 } })], 'b')
    expect(w).toHaveLength(2)
    expect(w[0]!.metrics.map((m) => [m.policy, m.cost_savings])).toEqual([['RULE_BASED', 2], ['AGENTIC', null]])
  })
})

describe('model comparison', () => {
  const model = (algorithm: string, status: string, val: number, building = 'b'): ModelSummary => as({ building_id: building, algorithm, status, version: algorithm + val, metrics: { val_h60_mae: val, test_h60_mae: 9 - val } })
  it('chooses by validation, keeps the active model, hides retired ones', () => {
    const c = contenders([model('gru', 'READY', 3), model('gru', 'READY', 2), model('lstm', 'READY', 1), model('lstm', 'ACTIVE', 4), model('linear', 'RETIRED', 0), model('linear', 'READY', 1, 'x')], 'b', 60)
    expect(c.map((x) => [x.model.version, x.active])).toEqual([['gru2', false], ['lstm4', true]])
  })
})

describe('forecast curve', () => {
  it('asks for each full hour after the start', () => expect(hoursBetween(T0 + STEP, T0 + 3 * HOUR)).toEqual([T0 + HOUR, T0 + 2 * HOUR, T0 + 3 * HOUR]))
  it('keeps the order and the limit of parallel calls', async () => {
    let now = 0
    let most = 0
    const out = await inTurns([1, 2, 3, 4, 5], 2, async (n) => { most = Math.max(most, ++now); await new Promise((r) => setTimeout(r, 5 - n)); now--; return n * 2 })
    expect(out).toEqual([2, 4, 6, 8, 10])
    expect(most).toBe(2)
  })
})

describe('presence ribbon', () => {
  it('joins equal steps and leaves gaps open', () => {
    const d = [1, 1, null, 1, 0].map((v, i) => ({ t: T0 + i * STEP, v }))
    expect(runs(d, T0)).toEqual([{ from: T0, to: T0 + 2 * STEP, v: 1 }, { from: T0 + 3 * STEP, to: T0 + 4 * STEP, v: 1 }, { from: T0 + 4 * STEP, to: T0 + 5 * STEP, v: 0 }])
    expect(runs(d, T0 + DAY)).toEqual([])
  })
})

describe('anomalies', () => {
  const e: AnomalyEvent = as({ id: 'e', severity: 'HIGH', status: 'OPEN', anomaly_type: 'OTHER', zone_id: 'z', explanation: { summary: 'Fan power', evidence: [
    { factor: 'anomaly_score', value: 31.9, effect: 'above the alarm threshold 23.7' }, { factor: 'fan_power', value: 1, effect: '57% of the anomaly score; high' }] } })
  const all = { severities: ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'] as AnomalyEvent['severity'][], status: '', type: '', room: '', text: '' }
  it('filters', () => {
    expect(filterEvents([e], { ...all, text: 'fan' }, () => 'Room 1')).toHaveLength(1)
    expect(filterEvents([e], { ...all, severities: ['LOW'] }, () => 'Room 1')).toHaveLength(0)
    expect(filterEvents([e], { ...all, room: 'other' }, () => 'Room 1')).toHaveLength(0)
  })
  it('reads score and shares from the evidence', () => {
    expect(scoreOf(e)).toEqual({ value: 31.9, threshold: 23.7 })
    expect(evidenceShares(e)).toEqual([{ name: 'fan_power', share: 57 }])
  })
})

describe('scenarios', () => {
  const d: Draft = { kind: 'HVAC_REDUCE', rooms: ['a', 'b'], value: 50, duration: 120, offset: 60, horizon: 240 }
  it('sends one action per room and none for the baseline', () => {
    expect(toActions(d)).toEqual(['a', 'b'].map((zone_id) => ({ zone_id, action_type: 'HVAC_REDUCE', value: 0.5, start_offset_min: 60, duration_min: 120 })))
    expect(toActions({ ...d, kind: 'NONE' })).toEqual([])
    expect(toActions({ ...d, kind: 'HVAC_OFF' })[0]!.value).toBeNull()
  })
  it('finds an action that outlasts the simulation', () => {
    expect(problems(d)).toEqual([])
    expect(problems({ ...d, horizon: 120 })).toHaveLength(1)
    expect(problems({ ...d, rooms: [] })).toHaveLength(1)
  })
  it('calls every saving simulated and claims none without an energy model', () => {
    const r = (kwh: number | null): ScenarioResult => as({ actions: [{}], baseline: { energy_kwh: kwh }, delta: { energy_kwh: kwh, energy_pct: kwh } })
    expect(verdict(r(-2))).toMatch(/^Simulated: 2\.00 kWh less/)
    expect(verdict(r(null))).toMatch(/temperatures only/)
  })
})

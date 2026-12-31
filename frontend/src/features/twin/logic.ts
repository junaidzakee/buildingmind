import type { Action, ScenarioResult } from '@/shared/api/types'
import { num, pct, signed, words } from '@/shared/lib/format'
import { duration } from '@/shared/lib/time'

export type Kind = 'NONE' | 'HVAC_OFF' | 'HVAC_REDUCE' | 'SET_SETPOINT'
export type Draft = { kind: Kind; rooms: string[]; value: number; duration: number; offset: number; horizon: number }

export const KINDS: { value: Kind; label: string }[] = [
  { value: 'HVAC_REDUCE', label: 'Reduce' }, { value: 'HVAC_OFF', label: 'Switch off' },
  { value: 'SET_SETPOINT', label: 'Change setpoint' }, { value: 'NONE', label: 'No action' },
]

/** Only what the form itself can know. Limits, supported actions and allowed models are the server's to judge. */
export function problems(d: Draft): string[] {
  const out: string[] = []
  if (d.kind !== 'NONE') {
    if (!d.rooms.length) out.push('Choose at least one room in the drawing.')
    if (d.offset + d.duration > d.horizon) out.push('The action ends after the simulated time. Shorten it or simulate longer.')
    if (d.kind === 'SET_SETPOINT' && !Number.isFinite(d.value)) out.push('Enter a setpoint.')
  }
  return out
}

export function toActions(d: Draft): Action[] {
  if (d.kind === 'NONE') return []
  const type = d.kind
  return d.rooms.map((zone_id) => ({
    zone_id, action_type: type, value: type === 'HVAC_OFF' ? null : type === 'HVAC_REDUCE' ? d.value / 100 : d.value,
    start_offset_min: d.offset, duration_min: d.duration,
  }))
}

export function title(d: Draft, room: (id: string) => string, all: number): string {
  if (d.kind === 'NONE') return 'No action'
  const where = d.rooms.length === all && all > 1 ? 'all rooms' : d.rooms.length > 2 ? `${d.rooms.length} rooms` : d.rooms.map(room).join(' and ')
  const what = d.kind === 'HVAC_OFF' ? 'Off' : d.kind === 'HVAC_REDUCE' ? `At ${num(d.value, 0)}%` : `Setpoint ${num(d.value, 1)} °C`
  return `${what}, ${where}, ${duration(d.duration)}${d.offset ? ` after ${duration(d.offset)}` : ''}`
}

/** The headline of a run. It says "simulated" every time. */
export function verdict(r: ScenarioResult): string {
  const { energy_kwh: kwh, energy_pct: percent } = r.delta
  if (!r.actions?.length) return r.baseline.energy_kwh === null ? 'Simulated without any action' : `Without any action: ${num(r.baseline.energy_kwh, 1)} kWh of heat simulated`
  if (kwh === null) return 'Simulated temperatures only: this building has no energy model'
  if (Math.abs(kwh) < 0.005) return 'No difference in energy in the simulation'
  return `Simulated: ${num(Math.abs(kwh), 2)} kWh ${kwh < 0 ? 'less' : 'more'}${percent === null ? '' : ` (${signed(percent, 1)}%)`}`
}

export function comfortWord(r: ScenarioResult): { tone: 'good' | 'warning' | 'serious'; text: string } | null {
  switch (r.comfort?.assessment) {
    case 'ACCEPTABLE': return { tone: 'good', text: 'Stays within the comfort limits' }
    case 'NOT_WORSE': return { tone: 'warning', text: 'Outside the limits at times, but no longer than without the action' }
    case 'WORSE': return { tone: 'serious', text: `${num(r.comfort.added_violation_zone_h, 1)} more room-hours outside the comfort limits` }
    default: return null
  }
}

export const energyBasis = (r: ScenarioResult) =>
  r.result.energy_basis === 'HVAC_THERMAL' ? 'heat delivered to or taken from the rooms' : r.result.energy_basis === 'HVAC_ELECTRIC' ? 'electricity for heating and cooling' : 'not available'

export const change = (r: ScenarioResult) => (r.delta.energy_pct === null ? '–' : pct(r.delta.energy_pct, 1).replace('-', '−'))
export const kindWord = (k: Kind) => (k === 'NONE' ? 'No action' : words(k))

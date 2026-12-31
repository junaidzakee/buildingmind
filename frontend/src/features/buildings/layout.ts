import type { Zone } from '@/shared/api/types'

export type Room = { zone: Zone; x: number; y: number; w: number; h: number }

/** Storeys from the building's own room codes (371 is on level 3); rooms without a number share one storey. Top storey first. */
export function storeys(zones: Zone[]): Zone[][] {
  const levels = new Map<number, Zone[]>()
  for (const z of zones) {
    const level = /^\d{3}$/.test(z.code) ? Number(z.code[0]) : 0
    levels.set(level, [...(levels.get(level) ?? []), z])
  }
  return [...levels.entries()].sort(([a], [b]) => b - a).map(([, rooms]) => rooms)
}

export function layout(zones: Zone[], width: number, roomHeight: number): { rooms: Room[]; height: number } {
  const floors = storeys(zones)
  const rooms = floors.flatMap((floor, row) =>
    floor.map((zone, i) => ({ zone, x: (width / floor.length) * i, y: row * roomHeight, w: width / floor.length, h: roomHeight })))
  return { rooms, height: floors.length * roomHeight }
}

const COLD = [58, 104, 176]
const MILD = [222, 229, 226]
const WARM = [200, 92, 44]

/** Diverging fill around 22 °C; full colour is reached 5 K away. */
export function heat(t: number | null | undefined, night = false): string {
  if (t === null || t === undefined) return night ? '#1d2c2e' : '#eef1f0'
  const f = Math.max(-1, Math.min(1, (t - 22) / 5))
  const mid = night ? [58, 76, 76] : MILD
  const pole = f < 0 ? COLD : WARM
  const a = Math.abs(f) ** 1.25
  return `rgb(${mid.map((m, i) => Math.round(m + (pole[i]! - m) * a)).join(' ')})`
}

/** Black or white, whichever reads better on a fill made by heat(). */
export function inkOn(fill: string): string {
  const [r = 255, g = 255, b = 255] = (fill.match(/\d+/g) ?? []).map(Number)
  return fill.startsWith('#') ? (fill === '#1d2c2e' ? '#e9efec' : '#16211f') : r * 0.299 + g * 0.587 + b * 0.114 > 140 ? '#16211f' : '#ffffff'
}

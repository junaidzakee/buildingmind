/** Times are UTC in the API and in the URL; people read them in the building's own time zone. */
export const MIN = 60_000
export const HOUR = 60 * MIN
export const DAY = 24 * HOUR
export const STEP = 15 * MIN

export const iso = (ms: number): string => new Date(ms).toISOString().replace('.000Z', 'Z')
export const toStep = (ms: number): number => Math.floor(ms / STEP) * STEP

const formatters = new Map<string, Intl.DateTimeFormat>()
function formatter(zone: string, key: string, options: Intl.DateTimeFormatOptions): Intl.DateTimeFormat {
  const id = `${zone}|${key}`
  let found = formatters.get(id)
  if (!found) {
    found = new Intl.DateTimeFormat('en-GB', { timeZone: zone, ...options })
    formatters.set(id, found)
  }
  return found
}

type Time = string | number
const at = (t: Time) => new Date(t)

export const clock = (t: Time, zone: string) => formatter(zone, 'clock', { hour: '2-digit', minute: '2-digit' }).format(at(t))
export const day = (t: Time, zone: string) => formatter(zone, 'day', { day: 'numeric', month: 'short', year: 'numeric' }).format(at(t))
export const weekday = (t: Time, zone: string) => formatter(zone, 'weekday', { weekday: 'short' }).format(at(t))
export const dayClock = (t: Time, zone: string) => `${day(t, zone)}, ${clock(t, zone)}`
export const shortDayClock = (t: Time, zone: string) =>
  `${formatter(zone, 'short', { day: 'numeric', month: 'short' }).format(at(t))}, ${clock(t, zone)}`

/** Offset of a zone from UTC in ms at one moment, daylight saving included. */
export function zoneOffset(ms: number, zone: string): number {
  const parts = formatter(zone, 'parts', {
    year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23',
  }).formatToParts(ms)
  const get = (type: string) => Number(parts.find((p) => p.type === type)?.value)
  const wall = Date.UTC(get('year'), get('month') - 1, get('day'), get('hour'), get('minute'), get('second'))
  return wall - Math.floor(ms / 1000) * 1000
}

/** Charts draw in UTC; shifted by the zone's offset, their axis reads building time. */
export const toWall = (t: Time, zone: string): number => at(t).getTime() + zoneOffset(at(t).getTime(), zone)
export function fromWall(wall: number, zone: string): number {
  const guess = wall - zoneOffset(wall, zone)
  return wall - zoneOffset(guess, zone)
}

/** Value of a datetime-local input. */
export const toInput = (ms: number, zone: string): string => new Date(toWall(ms, zone)).toISOString().slice(0, 16)
export const fromInput = (value: string, zone: string): number => fromWall(Date.parse(`${value}:00Z`), zone)

export function duration(minutes: number): string {
  if (minutes < 60) return `${minutes} min`
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  return m ? `${h} h ${m} min` : `${h} h`
}

import type { Series } from '@/shared/api/types'

export type Sample = { t: number; v: number | null }

export function samples(series: Series | undefined): Sample[] {
  if (!series) return []
  return series.timestamps.map((t, i) => ({ t: Date.parse(t), v: series.values[i] ?? null }))
}

/** Sum of meters step by step; a step counts only when every meter has a value. */
export function sumSeries(all: Sample[][]): Sample[] {
  const [first, ...rest] = all
  if (!first) return []
  const others = rest.map((s) => new Map(s.map((p) => [p.t, p.v])))
  return first.map(({ t, v }) => {
    let total = v
    for (const other of others) {
      const next = other.get(t) ?? null
      total = total === null || next === null ? null : total + next
    }
    return { t, v: total }
  })
}

export type Summary = { mean: number; peak: number; peakAt: number; low: number; energy: number; coverage: number }

/** Mean, peak and energy of a power series in kW; energy uses only measured steps. */
export function summarise(data: Sample[], stepMin: number): Summary | null {
  const known = data.filter((p): p is { t: number; v: number } => p.v !== null)
  if (!known.length) return null
  let total = 0
  let peak = known[0]!
  let low = known[0]!.v
  for (const p of known) {
    total += p.v
    if (p.v > peak.v) peak = p
    if (p.v < low) low = p.v
  }
  return {
    mean: total / known.length, peak: peak.v, peakAt: peak.t, low, energy: (total * stepMin) / 60, coverage: known.length / data.length,
  }
}

export type Pair = { t: number; actual: number; predicted: number; lower: number | null; upper: number | null }

/** Error of the predictions on screen; not the model's evaluation on its test period. */
export function errorOf(pairs: Pair[]): { mae: number; bias: number; inside: number | null; n: number } | null {
  if (!pairs.length) return null
  const n = pairs.length
  const mae = pairs.reduce((s, p) => s + Math.abs(p.predicted - p.actual), 0) / n
  const bias = pairs.reduce((s, p) => s + (p.predicted - p.actual), 0) / n
  const banded = pairs.filter((p) => p.lower !== null && p.upper !== null)
  const inside = banded.length ? banded.filter((p) => p.actual >= p.lower! && p.actual <= p.upper!).length / banded.length : null
  return { mae, bias, inside, n }
}

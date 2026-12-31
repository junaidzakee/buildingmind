import { useMemo, type ReactNode } from 'react'
import { colour } from '@/app/theme'
import { kw, NONE } from '@/shared/lib/format'
import type { Sample } from '@/shared/lib/series'
import { MIN, dayClock, shortDayClock, toWall } from '@/shared/lib/time'
import { band, Chart, grid, plain, momentLine, timeAxis, tipRows, tooltip, valueAxis } from '@/shared/ui/Chart'
import { Prov } from '@/shared/ui/provenance'
import type { Predicted } from './queries'

/** Measured load as a solid line, predictions dashed with their interval. The two never share a mark. */
export function LoadChart({ measured, later, predicted, near, moment, zone, height = 340, showBand = true, controls, onPick, label, predictedLabel = 'Predicted', until }: {
  measured: Sample[]; later?: Sample[]; predicted: Predicted[]; near?: Predicted[]; moment: number; zone: string; height?: number
  showBand?: boolean; controls?: ReactNode; onPick?: (t: number) => void; label: string; predictedLabel?: string
  /** Right end of the time axis, so it stays put while predictions arrive. */
  until?: number
}) {
  const tone = plain
  const expected = colour.predicted
  const option = useMemo(() => {
    const wall = (t: number) => toWall(t, zone)
    const actualAt = new Map([...measured, ...(later ?? [])].map((p) => [p.t, p.v]))
    const predictedAt = new Map([...predicted, ...(near ?? [])].map((p) => [p.t, p]))
    const utcOf = new Map([...actualAt.keys(), ...predictedAt.keys()].map((t) => [wall(t), t]))
    const banded = predicted.filter((p): p is Predicted & { lower: number; upper: number } => p.lower !== null && p.upper !== null)
    const line = (name: string, data: Sample[], style: object) => ({
      name, type: 'line', showSymbol: false, symbolSize: 9, connectNulls: false, data: data.map((p) => [wall(p.t), p.v]), lineStyle: { width: 2.2, ...style }, z: 3,
    })
    return {
      useUTC: true, grid, xAxis: timeAxis(tone, until ? { max: wall(until) } : {}), yAxis: valueAxis('kW', tone),
      tooltip: tooltip(tone, {
        formatter: (rows: { axisValue: number }[]) => {
          const t = utcOf.get(Number(rows[0]?.axisValue))
          if (t === undefined) return ''
          const p = predictedAt.get(t)
          const out = [{ colour: tone.strong, name: 'Measured', value: `${kw(actualAt.get(t))} kW` }]
          if (p) {
            out.push({ colour: expected, name: predictedLabel, value: `${kw(p.value)} kW` })
            if (p.lower !== null && p.upper !== null) out.push({ colour: expected, name: '90% interval', value: `${kw(p.lower)} to ${kw(p.upper)}` })
          }
          return tipRows(dayClock(t, zone), out.filter((r) => r.value !== `${NONE} kW`))
        },
      }),
      series: [
        ...(showBand ? [band('Interval', banded.map((p) => ({ t: wall(p.t), lower: p.lower, upper: p.upper })), 'rgba(240,132,63,.16)')] : []),
        { ...line('Measured', measured, { color: tone.strong }), itemStyle: { color: tone.strong }, markLine: momentLine(wall(moment), tone, !until && !predicted.length && !later?.length) },
        ...(later?.length ? [{ ...line('Measured later', later, { color: tone.strong, opacity: 0.38 }), itemStyle: { color: tone.text } }] : []),
        { ...line('Predicted', predicted.map((p) => ({ t: p.t, v: p.value })), { color: expected, type: [7, 4] }), itemStyle: { color: expected } },
        ...(near?.length ? [{ name: 'Next hour', type: 'scatter', symbolSize: 10, z: 5, itemStyle: { color: colour.sheet, borderColor: expected, borderWidth: 2.4 }, data: near.map((p) => [wall(p.t), p.value]) }] : []),
      ],
    }
  }, [measured, later, predicted, near, moment, zone, tone, expected, showBand, predictedLabel, until])

  const rows = useMemo(() => {
    const p = new Map([...predicted, ...(near ?? [])].map((q) => [q.t, q]))
    const m = new Map([...measured, ...(later ?? [])].map((q) => [q.t, q.v]))
    return [...new Set([...m.keys(), ...p.keys()])].sort((a, b) => a - b).map((t) => {
      const q = p.get(t)
      return [shortDayClock(t, zone), kw(m.get(t)), q ? kw(q.value) : NONE, q?.lower != null && q.upper != null ? `${kw(q.lower)} to ${kw(q.upper)}` : NONE]
    })
  }, [measured, later, predicted, near, zone])

  return (
    <Chart
      option={option} height={height} label={label} controls={controls}
      onPick={onPick && ((e) => {
        const x = Array.isArray(e.data) ? Number(e.data[0]) : NaN
        const hit = [...predicted, ...(near ?? []), ...measured, ...(later ?? [])].find((q) => toWall(q.t, zone) === x)
        if (hit) onPick(hit.t)
      })}
      table={{ columns: ['Time', 'Measured, kW', 'Predicted, kW', '90% interval, kW'], rows }}
      legend={<>
        <Prov kind="measured">Measured</Prov>
        {(predicted.length > 0 || (near?.length ?? 0) > 0) && <Prov kind="predicted">{predictedLabel}{showBand ? ', with 90% interval' : ''}</Prov>}
        {later && later.length > 0 && <span className="small soft">Pale line: measured after the replay moment</span>}
      </>}
    />
  )
}

export const horizonText = (min: number) => (min === 1440 ? '24 hours' : `${min} minutes`)
export const nearPoints = (forecasts: { horizon_min: number; target_time: string; value: number; lower?: number | null; upper?: number | null }[], issued: number): Predicted[] =>
  forecasts.filter((f) => f.horizon_min <= 60).map((f) => ({ t: issued + f.horizon_min * MIN, issued, value: f.value, lower: f.lower ?? null, upper: f.upper ?? null }))

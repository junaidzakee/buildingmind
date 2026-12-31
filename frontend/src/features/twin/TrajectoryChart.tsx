import { useMemo } from 'react'
import { colour } from '@/app/theme'
import type { Schemas } from '@/shared/api/types'
import { num, pct } from '@/shared/lib/format'
import { dayClock, shortDayClock, toWall } from '@/shared/lib/time'
import { Chart, dark, grid, momentLine, timeAxis, tipRows, tooltip, valueAxis } from '@/shared/ui/Chart'
import { Prov } from '@/shared/ui/provenance'

type T = Schemas['ZoneTrajectory']
const WHAT = {
  temperature: { label: 'Air temperature', unit: '°C', base: (t: T) => t.baseline_temperature_degc, result: (t: T) => t.result_temperature_degc, scale: 1 },
  valve: { label: 'Valve opening', unit: '%', base: (t: T) => t.baseline_valve_position, result: (t: T) => t.result_valve_position, scale: 100 },
  pmv: { label: 'PMV', unit: '', base: (t: T) => t.baseline_pmv, result: (t: T) => t.result_pmv, scale: 1 },
} as const
export type Quantity = keyof typeof WHAT
export const quantities = (t: T) => (Object.keys(WHAT) as Quantity[]).filter((q) => WHAT[q].base(t)?.length && WHAT[q].result(t)?.length)
export const quantityLabel = (q: Quantity) => WHAT[q].label

/** Two simulations side by side: with the action, and the same hours without it. Neither is a measurement. */
export function TrajectoryChart({ trajectory: t, quantity, zone, at, room, acts, onPick }: {
  trajectory: T; quantity: Quantity; zone: string; at: number; room: string; acts: { from: number; to: number } | null; onPick: (index: number) => void
}) {
  const w = WHAT[quantity]
  const base = useMemo(() => (w.base(t) ?? []).map((v) => v * w.scale), [t, w])
  const result = useMemo(() => (w.result(t) ?? []).map((v) => v * w.scale), [t, w])
  const say = (v: number | undefined) => (quantity === 'valve' ? pct(v, 0) : `${num(v, 2)}${w.unit && ` ${w.unit}`}`)
  const option = useMemo(() => {
    const x = t.timestamps.map((s) => toWall(s, zone))
    return {
      useUTC: true, grid, animation: false, xAxis: timeAxis(dark), yAxis: valueAxis(w.unit, dark, quantity === 'valve' ? { scale: false, min: 0, max: 100 } : {}),
      tooltip: tooltip(dark, { formatter: (p: { dataIndex: number }[]) => {
        const i = p[0]?.dataIndex ?? 0
        return tipRows(dayClock(t.timestamps[i]!, zone), [
          { colour: colour.stageSimulated, name: 'With the action', value: say(result[i]) }, { colour: colour.stageSoft, name: 'No action', value: say(base[i]) },
        ])
      } }),
      series: [
        { type: 'line', name: 'No action', showSymbol: false, triggerEvent: true, data: x.map((v, i) => [v, base[i]]), lineStyle: { color: colour.stageSoft, width: 2, type: [2, 3] }, itemStyle: { color: colour.stageSoft } },
        { type: 'line', name: 'With the action', showSymbol: false, triggerEvent: true, data: x.map((v, i) => [v, result[i]]), lineStyle: { color: colour.stageSimulated, width: 2.6 }, itemStyle: { color: colour.stageSimulated },
          markLine: momentLine(toWall(t.timestamps[at]!, zone), dark, at > t.timestamps.length * 0.8, 'Shown in the drawing'),
          ...(acts ? { markArea: { silent: true, itemStyle: { color: 'rgba(240,123,168,.13)' }, data: [[{ xAxis: toWall(acts.from, zone) }, { xAxis: toWall(acts.to, zone) }]] } } : {}) },
      ],
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [t, base, result, zone, at, acts?.from, acts?.to, quantity])
  return <Chart option={option} height={300} label={`${w.label} in ${room}, simulated with and without the action`} onPick={(p) => p.dataIndex !== undefined && onPick(p.dataIndex)}
    legend={<><Prov kind="simulated">With the action</Prov><span className="small soft">Dotted: simulated without it.{acts ? ' Shaded: while the action runs.' : ''}</span></>}
    table={{ columns: ['Time', 'No action', 'With the action'], rows: t.timestamps.map((s, i) => [shortDayClock(s, zone), say(base[i]), say(result[i])]) }} />
}

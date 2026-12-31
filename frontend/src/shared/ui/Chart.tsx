import { useEffect, useRef, useState, type ReactNode } from 'react'
import { BarChart, CustomChart, HeatmapChart, LineChart, ScatterChart } from 'echarts/charts'
import {
  AriaComponent, DataZoomComponent, GridComponent, MarkAreaComponent, MarkLineComponent, TooltipComponent, VisualMapComponent,
} from 'echarts/components'
import * as echarts from 'echarts/core'
import type { EChartsCoreOption } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { colour } from '@/app/theme'

echarts.use([
  LineChart, BarChart, ScatterChart, HeatmapChart, CustomChart, GridComponent, TooltipComponent, MarkLineComponent, MarkAreaComponent,
  DataZoomComponent, VisualMapComponent, AriaComponent, CanvasRenderer,
])

export type ChartTable = { columns: string[]; rows: (string | number)[][] }

/** One chart: legend, plot and the same numbers as a table. */
export function Chart({ option, height = 300, label, legend, table, controls, onPick }: {
  option: EChartsCoreOption; height?: number; label: string; legend?: ReactNode; table?: ChartTable; controls?: ReactNode
  onPick?: (params: { seriesName?: string; data?: unknown; dataIndex?: number; name?: string }) => void
}) {
  const box = useRef<HTMLDivElement>(null)
  const chart = useRef<echarts.ECharts | null>(null)
  const pick = useRef(onPick)
  pick.current = onPick
  const [asTable, setAsTable] = useState(false)

  useEffect(() => {
    if (asTable || !box.current) return
    const made = echarts.init(box.current)
    chart.current = made
    made.on('click', (p) => pick.current?.(p as Parameters<NonNullable<typeof onPick>>[0]))
    const watch = new ResizeObserver(() => made.resize())
    watch.observe(box.current)
    return () => {
      watch.disconnect()
      made.dispose()
      chart.current = null
    }
  }, [asTable])

  useEffect(() => {
    chart.current?.setOption({ animationDuration: 240, animationDurationUpdate: 180, ...option }, { notMerge: true })
  }, [option, asTable])

  return (
    <figure aria-label={label}>
      {(legend || table || controls) && (
        <div className="chart-head">
          <div className="chart-legend">{legend}</div>
          <div className="row">
            {controls}
            {table && <button type="button" className="link small" aria-pressed={asTable} onClick={() => setAsTable(!asTable)}>{asTable ? 'Show chart' : 'Show as table'}</button>}
          </div>
        </div>
      )}
      {asTable && table ? (
        <div key="table" className="chart-table" tabIndex={0} role="region" aria-label={`${label}, table`} style={{ maxHeight: height }}>
          <table>
            <thead><tr>{table.columns.map((c, i) => <th key={c} className={i ? 'n' : ''}>{c}</th>)}</tr></thead>
            <tbody>{table.rows.map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j} className={j ? 'n' : ''}>{v}</td>)}</tr>)}</tbody>
          </table>
        </div>
      ) : <div key="chart" ref={box} className="chart" style={{ height }} role="img" aria-label={label} />}
    </figure>
  )
}

export type ChartTone = { text: string; line: string; strong: string; sheet: string }
export const dark: ChartTone = { text: colour.stageSoft, line: colour.stageLine, strong: colour.stageText, sheet: '#182628' }
export const light: ChartTone = { text: colour.soft, line: colour.faint, strong: colour.ink, sheet: '#ffffff' }

export const textStyle = { fontFamily: "'IBM Plex Sans', sans-serif", fontSize: 12.5 }

export function timeAxis(tone: ChartTone = light, extra: object = {}) {
  return {
    type: 'time', axisLine: { lineStyle: { color: tone.text } }, axisTick: { show: false }, splitLine: { show: false },
    axisLabel: { color: tone.text, ...textStyle, hideOverlap: true, formatter: { day: '{d} {MMM}', hour: '{HH}:{mm}', minute: '{HH}:{mm}', month: '{MMM} {yyyy}', year: '{yyyy}' } },
    ...extra,
  }
}

export function valueAxis(name: string, tone: ChartTone = light, extra: object = {}) {
  return {
    type: 'value', name, nameTextStyle: { color: tone.text, ...textStyle, align: 'left', padding: [0, 0, 4, -34] }, scale: true,
    axisLabel: { color: tone.text, ...textStyle }, splitLine: { lineStyle: { color: tone.line } }, axisLine: { show: false }, ...extra,
  }
}

export function tooltip(tone: ChartTone = light, extra: object = {}) {
  return {
    trigger: 'axis', confine: true, backgroundColor: tone.sheet, borderColor: tone.text, borderWidth: 1, padding: [8, 12],
    textStyle: { color: tone.strong, ...textStyle }, axisPointer: { type: 'line', lineStyle: { color: tone.text, width: 1 } },
    extraCssText: 'border-radius:2px;box-shadow:0 8px 24px rgba(16,27,28,.16)', ...extra,
  }
}

export const grid = { left: 44, right: 18, top: 30, bottom: 28 }

/** Interval band between lower and upper, drawn as one polygon so it also works below zero. */
export function band(name: string, points: { t: number; lower: number; upper: number }[], fill: string) {
  return {
    name, type: 'custom', silent: true, z: 1, tooltip: { show: false }, clip: true,
    // Every bound is a data point, so the axis makes room for the band; the polygon is drawn once.
    data: points.flatMap((p) => [[p.t, p.lower], [p.t, p.upper]]),
    renderItem: (item: { dataIndex: number }, a: { coord: (p: number[]) => number[] }) => item.dataIndex > 0 ? undefined : ({
      type: 'polygon',
      shape: { points: [...points.map((p) => a.coord([p.t, p.upper])), ...[...points].reverse().map((p) => a.coord([p.t, p.lower]))] },
      style: { fill },
    }),
    encode: { x: 0, y: 1 },
  }
}

/** The replay moment inside a chart. */
export function momentLine(wall: number, tone: ChartTone = light, atEnd = false, label = 'Replay moment') {
  return {
    silent: true, symbol: 'none', animation: false, data: [{ xAxis: wall }], lineStyle: { color: colour.playhead, width: 3, type: 'solid' },
    label: { formatter: label, position: 'insideEndTop', rotate: 0, color: tone.strong, ...textStyle, distance: [6, 4], align: atEnd ? 'right' : 'left' },
  }
}

const escape = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`)
export function tipRows(title: string, rows: { colour: string; name: string; value: string }[]): string {
  return `<div style="font-weight:600;margin-bottom:4px">${escape(title)}</div>` + rows.map((r) =>
    `<div style="display:flex;gap:8px;align-items:center"><i style="width:12px;height:3px;background:${r.colour}"></i><span>${escape(r.name)}</span><b style="margin-left:auto;padding-left:14px;font-weight:600">${escape(r.value)}</b></div>`).join('')
}

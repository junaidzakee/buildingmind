import type { Schemas } from '@/shared/api/types'
import { num, pct } from '@/shared/lib/format'
import type { Sample } from '@/shared/lib/series'
import { DAY, HOUR, STEP, clock, toWall } from '@/shared/lib/time'

export type RibbonRow = { zone: string; name: string; measured: Sample[]; counted: boolean; forecast: Schemas['ComfortForecastPoint'][] }

/** Joins equal neighbouring steps, so a day of presence is a handful of bars. */
export function runs(data: Sample[], start: number): { from: number; to: number; v: number }[] {
  const out: { from: number; to: number; v: number }[] = []
  for (const p of data) {
    if (p.v === null || p.t < start) continue
    const lastRun = out.at(-1)
    if (lastRun && lastRun.v === p.v && lastRun.to === p.t) lastRun.to = p.t + STEP
    else out.push({ from: p.t, to: p.t + STEP, v: p.v })
  }
  return out
}

/** Who was in which room over the last day, and how sure the model is about the next hour. */
export function Ribbon({ rows, moment, zone, selected, onSelect }: { rows: RibbonRow[]; moment: number; zone: string; selected: string | undefined; onSelect: (z: string) => void }) {
  const start = moment - DAY
  const x = (t: number) => ((t - start) / DAY) * 100
  const firstTick = Math.ceil(toWall(start, zone) / (4 * HOUR)) * 4 * HOUR - (toWall(start, zone) - start)
  const ticks = Array.from({ length: 6 }, (_, i) => firstTick + i * 4 * HOUR).filter((t) => t < moment - HOUR / 2)
  return (
    <div className="ribbon">
      <div className="ribbon-row head" aria-hidden="true">
        <span />
        <div className="ribbon-axis">{ticks.map((t) => <span key={t} style={{ left: `${x(t)}%` }}>{clock(t, zone)}</span>)}</div>
        <div className="ribbon-next"><span>15 min</span><span>30 min</span><span>1 h</span><span>24 h</span></div>
      </div>
      {rows.map((r) => {
        const top = Math.max(1, ...r.measured.map((p) => p.v ?? 0))
        const known = r.measured.filter((p) => p.v !== null && p.t >= start)
        const busy = known.filter((p) => p.v! > 0).length / 4
        return (
          <button type="button" className="ribbon-row" key={r.zone} aria-pressed={selected === r.zone} onClick={() => onSelect(r.zone)}
            aria-label={`${r.name}: occupied ${num(busy, 1)} hours of the last day${r.forecast.length ? `, ${r.forecast.map((f) => `${pct(f.presence_prob * 100, 0)} in ${f.horizon_min} minutes`).join(', ')}` : ''}`}>
            <span className="strong">{r.name}<span className="small soft">{known.length ? `${num(busy, 1)} h occupied${r.counted ? `, up to ${num(top, 0)}` : ''}` : 'not recorded'}</span></span>
            <svg viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true">
              <line x1="0" x2="100" y1="39.500" y2="39.500" stroke="#7c7c86" vectorEffect="non-scaling-stroke" />
              {runs(known, start).filter((q) => q.v > 0).map((q) => {
                const h = r.counted ? 6 + (q.v / top) * 32 : 30
                return <rect key={q.from} x={x(q.from)} width={x(q.to) - x(q.from) + 0.02} y={39.5 - h} height={h} fill="#f4f4f5" />
              })}
            </svg>
            <span className="ribbon-next">
              {[15, 30, 60, 1440].map((h) => {
                const f = r.forecast.find((q) => q.horizon_min === h)
                return <span key={h} className="chance">{f && <><i style={{ height: `${Math.max(4, f.presence_prob * 100)}%` }} /><b>{f.count != null ? num(f.count, 1) : pct(f.presence_prob * 100, 0)}</b></>}</span>
              })}
            </span>
          </button>
        )
      })}
    </div>
  )
}

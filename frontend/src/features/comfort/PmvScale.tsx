import type { Schemas } from '@/shared/api/types'
import { num } from '@/shared/lib/format'

type Row = { zone: string; name: string; points: Schemas['ComfortForecastPoint'][] }
const FEEL = ['Cold', 'Cool', 'Slightly cool', 'Neutral', 'Slightly warm', 'Warm', 'Hot']
const pos = (v: number) => ((Math.max(-3, Math.min(3, v)) + 3) / 6) * 100

/** Predicted thermal sensation on the seven-point scale of ISO 7730, with the limits that hold for each room. */
export function PmvScale({ rows }: { rows: Row[] }) {
  return (
    <div className="pmv">
      <div className="pmv-head" aria-hidden="true">{FEEL.map((f, i) => <span key={f} style={{ left: `${(i / 6) * 100}%` }}>{f}</span>)}</div>
      {rows.map((r) => {
        const next = r.points.find((p) => p.horizon_min === 60) ?? r.points[0]
        if (!next) return null
        return (
          <div className="pmv-row" key={r.zone}>
            <span className="strong">{r.name}</span>
            <div className="pmv-track" role="img" aria-label={`${r.name}: PMV ${num(next.pmv, 2)} in an hour, limits ${num(next.limits.pmv_min, 1)} to ${num(next.limits.pmv_max, 1)}`}>
              <i className="limits" style={{ left: `${pos(next.limits.pmv_min)}%`, width: `${pos(next.limits.pmv_max) - pos(next.limits.pmv_min)}%` }} />
              {[-2, -1, 0, 1, 2].map((t) => <i key={t} className="tick" style={{ left: `${pos(t)}%` }} />)}
              {r.points.filter((p) => p.horizon_min !== 60).map((p) => <i key={p.horizon_min} className="ghost" style={{ left: `${pos(p.pmv)}%` }} title={`PMV ${num(p.pmv, 2)}, ${p.horizon_min} min ahead`} />)}
              <i className={`dot ${next.within_limits ? '' : 'out'}`} style={{ left: `${pos(next.pmv)}%` }} />
            </div>
            <span className="small">{num(next.pmv, 2)}<span className="soft">, {num(next.ppd, 0)}% unhappy</span></span>
          </div>
        )
      })}
    </div>
  )
}

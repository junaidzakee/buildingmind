import { useMemo, type ReactNode } from 'react'
import { Link, useLocation, useNavigate } from 'react-router'
import { carry, useScope } from '@/app/scope'
import { cycleStatus, languageModel } from '@/features/agent/logic'
import { useCycles, usePending, usePolicy } from '@/features/agent/queries'
import { severityTone, useAnomalies } from '@/features/anomalies/queries'
import { HeatScale, Section } from '@/features/buildings/Section'
import { loadOf, useBuilding, useBuildingState, useModels, usePoints, useSummedSeries, useZoneNames, zoneName } from '@/features/buildings/queries'
import { useComfort } from '@/features/comfort/queries'
import { LoadChart, nearPoints } from '@/features/forecasting/LoadChart'
import { useCurve, useForecast } from '@/features/forecasting/queries'
import { ApiError } from '@/shared/api/errors'
import { algorithm, count, degC, kw, NONE, num, signed, words } from '@/shared/lib/format'
import { DAY, STEP, dayClock } from '@/shared/lib/time'
import { Block, Empty, Load, Problem, Status, Wait, type Tone } from '@/shared/ui/blocks'

/** The start page: the building, four numbers, the energy curve and what needs a person. */
export function CommandPage() {
  const { building, moment, momentIso } = useScope()
  const { search } = useLocation()
  const navigate = useNavigate()
  const to = (path: string, extra?: string) => { const kept = carry(search); return path + kept + (extra ? `${kept ? '&' : '?'}${extra}` : '') }
  const detail = useBuilding(building)
  const points = usePoints(building)
  const state = useBuildingState(building, momentIso)
  const load = useMemo(() => loadOf(points.data), [points.data])
  const zone = detail.data?.timezone ?? 'UTC'
  const name = detail.data?.name ?? building

  const past = useSummedSeries(load?.ids ?? [], moment - DAY, moment + STEP, 15)
  const now = useForecast(building, load?.target, moment)
  const ahead = useCurve(building, load?.target, 1440, moment, moment + DAY)
  const comfort = useComfort(building, detail.data?.zones.map((z) => z.id), momentIso)
  const events = useAnomalies(building)
  const pending = usePending(building)

  const at = (t: number) => past.data?.find((p) => p.t === t)?.v ?? null
  const current = at(moment) ?? past.data?.findLast((p) => p.v !== null)?.v ?? null
  const yesterday = at(moment - DAY)
  const change = current !== null && yesterday ? ((current - yesterday) / Math.abs(yesterday)) * 100 : 0
  const hour = now.data?.forecasts.find((f) => f.horizon_min === 60)
  const near = useMemo(() => (now.data ? nearPoints(now.data.forecasts, Date.parse(now.data.issue_time)) : []), [now.data])
  const lost = now.error ?? ahead.error
  const open = events.data?.filter((a) => a.status === 'OPEN') ?? []
  const urgent = open.filter((a) => a.severity === 'HIGH' || a.severity === 'CRITICAL').length
  const waiting = pending.data?.length ?? 0
  const felt = comfort.data?.forecasts.map((f) => f.forecast.find((p) => p.horizon_min === 60)).filter((p) => p !== undefined) ?? []
  const outside = felt.filter((p) => !p.within_limits).length
  const simulates = Boolean(state.data?.twin_model)

  return (
    <div className="page">
      <section className="hero" aria-label="The building now">
        <div className="hero-text">
          <h1>{name}</h1>
          <p>{waiting ? `${count(waiting, 'recommendation')} ${waiting === 1 ? 'waits' : 'wait'} for your decision.` : outside ? `${count(outside, 'room')} will be outside the comfort limits in an hour.` : urgent ? `${count(urgent, 'serious alert')} in the record to look into.` : 'Nothing urgent at this moment.'} This is how the building was at {dayClock(moment, zone)}.</p>
          <p className="row" style={{ gap: 8 }}>
            {detail.data && <span className="pill">{count(detail.data.zones.length, 'room')}</span>}
            {state.data?.weather?.outdoor_temperature_degc != null && <span className="pill">{degC(state.data.weather.outdoor_temperature_degc)} °C outside</span>}
            <span className="pill">{zone.replace('_', ' ')} time</span>
          </p>
          <div className="row">
            {waiting ? <Link className="btn fill" to={to('/decisions')}>Review the recommendation</Link> : simulates ? <Link className="btn fill" to={to('/twin')}>Try a what-if</Link> : <Link className="btn fill" to={to('/comfort')}>See the rooms</Link>}
            <Link className="btn" to={to('/buildings')}>Change building</Link>
          </div>
        </div>
        <div>
          {detail.data && state.data ? <Section building={detail.data} state={state.data} roomHeight={detail.data.zones.length > 5 ? 100 : 150} onSelect={(z) => navigate(to('/comfort', `zone=${z}`))} /> : state.error ? <Problem error={state.error} retry={() => state.refetch()} /> : <Wait height={240} />}
          <div className="row between" style={{ marginTop: 8 }}><span className="small soft">Choose a room to look closer</span><HeatScale /></div>
        </div>
      </section>

      <div className="kpis">
        <Kpi to={to('/buildings')} label="Using now" value={kw(current)} unit="kW" note={current !== null && yesterday ? (Math.abs(change) < 0.5 ? 'Same as yesterday at this time' : `${signed(change, 0)}% against yesterday, same time`) : load?.metered === 'rooms' ? 'Sum of the room meters' : 'Measured'} />
        <Kpi to={to('/forecast')} label="Expected in one hour" value={load && !load.target ? 'No forecast' : kw(hour?.value)} unit={hour ? 'kW' : undefined} note={load && !load.target ? 'This building has no main meter' : hour?.lower != null && hour.upper != null ? `Between ${kw(hour.lower)} and ${kw(hour.upper)} kW` : now.error ? 'The model is not answering' : 'Forecast'} />
        <Kpi to={to('/comfort')} label="Comfort in one hour" value={felt.length ? (outside ? `${outside} of ${felt.length} rooms off` : 'All rooms fine') : comfort.error ? 'No forecast' : NONE} note={felt.length ? 'Forecast against the comfort limits' : comfort.error ? 'Occupancy was not measured here' : 'Asking the model'} />
        <Kpi to={to('/anomalies')} label="Open alerts" value={events.data ? String(open.length) : NONE} note={events.data ? (urgent ? `${urgent} high or critical` : 'None high or critical') : 'Loading'} />
      </div>

      <div className="grid split-8-4">
        <Block title="Energy" note={`Yesterday until tomorrow. ${load?.target === 'electric_power_gross' ? 'Load before solar production.' : load?.metered === 'rooms' ? 'Sum of the room meters.' : 'Electricity at the main meter.'}`} aside={<Link className="link small" to={to('/forecast')}>Open forecast</Link>}>
          {past.error ? <Problem error={past.error} retry={past.refetch} /> : !past.data ? <Wait height={380} /> : (
            <LoadChart measured={past.data.filter((p) => p.t <= moment)} predicted={ahead.data ?? []} near={near} moment={moment} zone={zone} height={350} until={load?.target ? moment + DAY : undefined} label={`${load?.label ?? 'Load'} of ${name}, measured and predicted`} />
          )}
          {load?.target ? (lost ? <Problem error={lost} retry={() => { void now.refetch(); void ahead.refetch() }} /> : ahead.isFetching && <p className="small soft">Asking the model for the day ahead…</p>)
            : load && <p className="small soft">No forecast here: the models learn from a main meter, and this building has none.</p>}
        </Block>
        <Insights building={building} to={to} />
      </div>

      <div className="grid split-8-4 gap-top">
        <Rooms building={building} to={to} comfort={comfort} />
        <Readiness building={building} forecast={now} hasTarget={Boolean(load?.target)} points={points.isPending} comfort={comfort} twin={state.data?.twin_model} />
      </div>
    </div>
  )
}

function Kpi({ to, label, value, unit, note }: { to: string; label: string; value: string; unit?: string; note: string }) {
  return <Link className="kpi" to={to}><span>{label}</span><span className="figure-value">{value}{unit && value !== NONE && <small>{unit}</small>}</span><span>{note}</span></Link>
}

/** What a person should look at, most pressing first. */
function Insights({ building, to }: { building: string; to: (p: string, extra?: string) => string }) {
  const pending = usePending(building)
  const anomalies = useAnomalies(building)
  const cycles = useCycles(building)
  const room = useZoneNames(building)
  const zone = useBuilding(building).data?.timezone ?? 'UTC'
  const rank = { CRITICAL: 3, HIGH: 2, MEDIUM: 1, LOW: 0 }
  const top = (anomalies.data?.filter((a) => a.status === 'OPEN') ?? []).sort((a, b) => rank[b.severity] - rank[a.severity] || Date.parse(b.started_at) - Date.parse(a.started_at)).slice(0, pending.data?.length ? 1 : 2)
  const last = cycles.data?.[0]
  return (
    <Block title="Needs a look" aside={<Link className="link small" to={to('/anomalies')}>All alerts</Link>}>
      <Load query={anomalies} height={300}>{() => (
        <div className="insights">
          {pending.data?.map((r) => (
            <article className="insight" key={r.id}>
              <h3>{count(r.actions.length, 'action')} recommended</h3>
              <Status tone="warning">Waits for approval</Status>
              <p>{num(r.expected_saving_pct, 1)}% saving expected in the simulation. Nothing is applied until somebody approves it.</p>
              <div><Link className="btn" to={to('/decisions')}>Review</Link></div>
            </article>
          ))}
          {top.map((a) => (
            <article className="insight" key={a.id}>
              <h3>{words(a.anomaly_type)}{a.zone_id ? `, ${room(a.zone_id)}` : ''}</h3>
              <span className="row small" style={{ gap: 10 }}><Status tone={severityTone[a.severity]}>{words(a.severity)}</Status><time className="soft" dateTime={a.started_at}>{dayClock(a.started_at, zone)}</time></span>
              <p>{a.zone_id ? a.explanation.summary.replace(`zone ${a.zone_id}`, room(a.zone_id)) : a.explanation.summary}</p>
              <div><Link className="btn" to={to('/anomalies', `event=${a.id}`)}>Look into it</Link></div>
            </article>
          ))}
          {!top.length && !pending.data?.length && <Empty title="Nothing is waiting">No open alert and no recommendation for this building.</Empty>}
          {last && <p className="small soft">Latest decision: {cycleStatus(last).text.toLowerCase()}. <Link className="link" to={to('/decisions', `cycle=${last.cycle_id}`)}>See it</Link></p>}
        </div>
      )}</Load>
    </Block>
  )
}

function Rooms({ building, to, comfort }: { building: string; to: (p: string, extra?: string) => string; comfort: ReturnType<typeof useComfort> }) {
  const { momentIso } = useScope()
  const detail = useBuilding(building)
  const state = useBuildingState(building, momentIso)
  return (
    <Block title="Rooms" aside={<Link className="link small" to={to('/comfort')}>Open comfort</Link>}>
      <Load query={state} height={180}>{(s) => (
        <div className="table-wrap"><table>
          <thead><tr><th>Room</th><th className="n">Now, °C</th><th>People</th><th>Comfort in one hour</th></tr></thead>
          <tbody>{detail.data?.zones.map((z) => {
            const r = s.zones.find((q) => q.zone_id === z.id)
            const p = comfort.data?.forecasts.find((f) => f.zone_id === z.id)?.forecast.find((q) => q.horizon_min === 60)
            return <tr key={z.id}><td><Link className="link" to={to('/comfort', `zone=${z.id}`)}>{zoneName(z)}</Link></td><td className="n">{degC(r?.air_temperature_degc)}</td>
              <td>{r?.occupancy ? (r.occupancy.presence ? (r.occupancy.count != null ? num(r.occupancy.count, 0) : 'Occupied') : 'Empty') : 'Not measured'}</td>
              <td>{p ? <Status tone={p.within_limits ? 'good' : 'serious'}>{words(p.comfort_class)}</Status> : <span className="soft">No forecast</span>}</td></tr>
          })}</tbody>
        </table></div>
      )}</Load>
    </Block>
  )
}

type Q = { data: unknown; error: unknown; isPending: boolean }
function word(q: Q, ready: ReactNode): { tone: Tone; text: ReactNode } {
  if (q.data) return { tone: 'good', text: ready }
  if (q.error instanceof ApiError && (q.error.kind === 'missing' || q.error.kind === 'not-ready')) return { tone: 'idle', text: q.error.kind === 'missing' ? 'Not possible here, the sensors are missing' : 'No active model' }
  if (q.error) return { tone: 'critical', text: 'Not answering' }
  return { tone: 'idle', text: 'Checking' }
}

function Readiness({ building, forecast, hasTarget, points, comfort, twin }: {
  building: string; forecast: ReturnType<typeof useForecast>; hasTarget: boolean; points: boolean; comfort: ReturnType<typeof useComfort>
  twin: { version: string } | null | undefined
}) {
  const detectors = useModels('anomaly-detection')
  const policy = usePolicy(building)
  const cycles = useCycles(building)
  const detector = detectors.data?.find((m) => m.building_id === building && m.status === 'ACTIVE')
  const llm = cycles.data?.map(languageModel).find(Boolean)
  const version = (v: string | null | undefined) => algorithm(v?.split('-')[0] ?? '')
  const rows: [string, { tone: Tone; text: ReactNode }][] = [
    ['Energy forecast', points || hasTarget ? word(forecast, `${version(forecast.data?.provenance.model_version)} model answering`) : { tone: 'idle', text: 'Not possible here, no main meter' }],
    ['Occupancy and comfort', word(comfort, `${version(comfort.data?.occupancy_provenance.model_version)} model answering`)],
    ['Anomaly detection', detectors.data ? (detector ? { tone: 'good', text: `${algorithm(detector.algorithm)} active` } : { tone: 'idle', text: 'No active model' }) : word(detectors, '')],
    ['Digital twin', twin === undefined ? { tone: 'idle', text: 'Checking' } : twin ? { tone: 'good', text: `${version(twin.version)} active` } : { tone: 'idle', text: 'No twin for this building' }],
    ['Decisions', policy.data ? (policy.data.kill_switch ? { tone: 'critical', text: 'Stopped by the kill switch' } : { tone: 'good', text: llm ? `Ready, last explained by ${llm}` : 'Ready' }) : word(policy, '')],
  ]
  return (
    <Block title="System">
      <dl className="readiness">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd><Status tone={v.tone}>{v.text}</Status></dd></div>)}</dl>
    </Block>
  )
}

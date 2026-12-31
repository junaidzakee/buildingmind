import { useMemo, type ReactNode } from 'react'
import { Link, useLocation } from 'react-router'
import { carry, useScope } from '@/app/scope'
import { cycleStatus, languageModel } from '@/features/agent/logic'
import { ProcessLine } from '@/features/agent/ProcessLine'
import { useCycles, usePending, usePolicy } from '@/features/agent/queries'
import { severityTone, useAnomalies } from '@/features/anomalies/queries'
import { HeatScale, Section } from '@/features/buildings/Section'
import { loadOf, useBuilding, useBuildingState, useModels, usePoints, useSummedSeries, useZoneNames } from '@/features/buildings/queries'
import { useComfort } from '@/features/comfort/queries'
import { LoadChart, nearPoints } from '@/features/forecasting/LoadChart'
import { useCurve, useForecast } from '@/features/forecasting/queries'
import { ApiError } from '@/shared/api/errors'
import { algorithm, count, degC, kw, NONE, num, words } from '@/shared/lib/format'
import { DAY, STEP, dayClock } from '@/shared/lib/time'
import { Block, Empty, Load, PageHead, Problem, Reading, Status, Wait, type Tone } from '@/shared/ui/blocks'
import { Prov } from '@/shared/ui/provenance'

/** Everything at one moment: the load, the rooms, what needs a person, and what is running. */
export function CommandPage() {
  const { building, moment, momentIso } = useScope()
  const { search } = useLocation()
  const to = (path: string) => path + carry(search)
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

  const current = past.data?.findLast((p) => p.v !== null)
  const hour = now.data?.forecasts.find((f) => f.horizon_min === 60)
  const near = useMemo(() => (now.data ? nearPoints(now.data.forecasts, Date.parse(now.data.issue_time)) : []), [now.data])
  const lost = now.error ?? ahead.error

  return (
    <div className="page">
      <PageHead title={current ? <>{name} is using {kw(current.v)} kW{hour ? <>, and {kw(hour.value)} kW is expected in an hour</> : null}</> : name}>
        <p>{dayClock(moment, zone)}, {zone.replace('_', ' ')} time. {load?.metered === 'rooms' ? 'This building has no main meter: the load is the sum of its room meters.' : load?.target === 'electric_power_gross' ? 'Load before solar production.' : 'Electricity at the main meter.'}</p>
      </PageHead>

      <div className="grid split-7-5 command-top">
        <Block title="Energy, the day before and the day ahead" aside={<Link className="link small" to={to('/forecast')}>Open forecasting</Link>}>
          {past.error ? <Problem error={past.error} retry={past.refetch} /> : !past.data ? <Wait height={400} /> : (
            <LoadChart measured={past.data.filter((p) => p.t <= moment)} predicted={ahead.data ?? []} near={near} moment={moment} zone={zone} height={372} until={load?.target ? moment + DAY : undefined} label={`${load?.label ?? 'Load'} of ${name}, measured and predicted`} />
          )}
          {load?.target ? (
            lost ? <div style={{ marginTop: 12 }}><Problem error={lost} retry={() => { void now.refetch(); void ahead.refetch() }} /></div>
              : <p className="small soft" style={{ marginTop: 10 }}>{ahead.isFetching ? 'Asking the model for the day ahead…' : 'Each point of the dashed line was forecast 24 hours before its own time. The circles are the forecasts for the next hour.'}</p>
          ) : load && <div style={{ marginTop: 12 }}><Empty title="No energy forecast for this building">The forecasting models learn from a building-level meter, and this record has none.</Empty></div>}
        </Block>

        <Block title="The building now" note="Schematic section, room colour is measured air temperature" aside={<HeatScale />}>
          <Load query={state} height={330}>{(s) => (
            <div className="stack">
              {detail.data ? <Section building={detail.data} state={s} roomHeight={detail.data.zones.length > 5 ? 96 : 128} /> : <Wait height={300} />}
              <NowReadings state={s} comfort={comfort} />
            </div>
          )}</Load>
        </Block>
      </div>

      <div className="grid split-8-4" style={{ marginTop: 'clamp(30px, 4vw, 56px)' }}>
        <Attention building={building} to={to} />
        <Readiness building={building} forecast={now} hasTarget={Boolean(load?.target)} points={points.isPending} comfort={comfort} twin={state.data?.twin_model} />
      </div>

      <div style={{ marginTop: 'clamp(30px, 4vw, 56px)' }}><LatestDecision building={building} to={to} /></div>
    </div>
  )
}

function NowReadings({ state, comfort }: { state: NonNullable<ReturnType<typeof useBuildingState>['data']>; comfort: ReturnType<typeof useComfort> }) {
  const sensed = state.zones.filter((z) => z.occupancy)
  const occupied = sensed.filter((z) => z.occupancy?.presence).length
  const people = sensed.every((z) => z.occupancy?.count != null) && sensed.length ? sensed.reduce((s, z) => s + (z.occupancy?.count ?? 0), 0) : null
  const b = state.building
  const heatIn = b?.heating_power_kw
  const coolIn = b?.cooling_power_kw
  const temps = state.zones.map((z) => z.air_temperature_degc).filter((t): t is number => t !== null)
  const pmv = comfort.data?.forecasts.map((f) => f.forecast.find((p) => p.horizon_min === 60)).filter((p) => p !== undefined) ?? []
  const outside = pmv.filter((p) => !p.within_limits).length
  return (
    <dl className="readings">
      <Reading label="Rooms" value={temps.length ? `${degC(Math.min(...temps))} to ${degC(Math.max(...temps))}` : NONE} unit="°C" />
      {sensed.length > 0 && <Reading label={people !== null ? 'People counted' : 'Rooms occupied'} value={people !== null ? num(people, 0) : `${occupied} of ${sensed.length}`} />}
      {b?.hvac_power_kw != null ? <Reading label="Heating and cooling" value={kw(b.hvac_power_kw)} unit="kW" />
        : heatIn != null || coolIn != null ? <Reading label={(coolIn ?? 0) > (heatIn ?? 0) ? 'Cooling delivered' : 'Heating delivered'} value={kw(Math.max(heatIn ?? 0, coolIn ?? 0))} unit="kW" /> : null}
      {pmv.length > 0 && <Reading label="Comfort in an hour" value={outside ? `${outside} of ${pmv.length} outside` : 'Within limits'} mark={<Prov kind="predicted" />} />}
    </dl>
  )
}

function Attention({ building, to }: { building: string; to: (p: string) => string }) {
  const pending = usePending(building)
  const anomalies = useAnomalies(building)
  const room = useZoneNames(building)
  const open = anomalies.data?.filter((a) => a.status === 'OPEN') ?? []
  const rank = { CRITICAL: 3, HIGH: 2, MEDIUM: 1, LOW: 0 }
  const top = [...open].sort((a, b) => rank[b.severity] - rank[a.severity] || Date.parse(b.started_at) - Date.parse(a.started_at)).slice(0, 5)
  const zone = useBuilding(building).data?.timezone ?? 'UTC'
  return (
    <Block title="Needs a person" note={anomalies.data ? `${count(open.length, 'open anomaly', 'open anomalies')} in the record, ${count(pending.data?.length ?? 0, 'recommendation')} waiting` : undefined}
      aside={<Link className="link small" to={to('/anomalies')}>All anomalies</Link>}>
      <Load query={anomalies} height={220}>{() => (
        <ul className="attention">
          {pending.data?.map((r) => (
            <li key={r.id}><Link to={to('/decisions')}>
              <Status tone="warning">Approval</Status>
              <span><b>{count(r.actions.length, 'action')} recommended, {num(r.expected_saving_pct, 1)}% expected</b><span className="small soft">Simulated saving. Nothing is applied until somebody approves it.</span></span>
            </Link></li>
          ))}
          {top.map((a) => (
            <li key={a.id}><Link to={`${to('/anomalies')}${to('').includes('?') ? '&' : '?'}event=${a.id}`}>
              <Status tone={severityTone[a.severity]}>{words(a.severity)}</Status>
              <span><b>{words(a.anomaly_type)}{a.zone_id ? `, ${room(a.zone_id)}` : ''}</b><span className="small soft">{a.zone_id ? a.explanation.summary.replace(`zone ${a.zone_id}`, room(a.zone_id)) : a.explanation.summary}</span></span>
              <time className="small soft" dateTime={a.started_at}>{dayClock(a.started_at, zone)}</time>
            </Link></li>
          ))}
          {!top.length && !pending.data?.length && <Empty title="Nothing is waiting">No open anomaly and no recommendation for this building.</Empty>}
        </ul>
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
    <Block title="What is running">
      <dl className="readiness">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd><Status tone={v.tone}>{v.text}</Status></dd></div>)}</dl>
    </Block>
  )
}

function LatestDecision({ building, to }: { building: string; to: (p: string) => string }) {
  const cycles = useCycles(building)
  const zone = useBuilding(building).data?.timezone ?? 'UTC'
  return (
    <Block title="Latest decision" aside={<Link className="link small" to={to('/decisions')}>Open decisions</Link>}>
      <Load query={cycles} height={150}>{(all) => {
        const c = all[0]
        if (!c) return <Empty title="No decision has been asked for yet">An operator can start one on the decisions page.</Empty>
        const s = cycleStatus(c)
        return (
          <div className="stack">
            <p className="row"><Status tone={s.tone}>{s.text}</Status><span className="soft">{words(c.policy)}, about {c.simulation_time ? dayClock(c.simulation_time, zone) : 'an unknown moment'}</span></p>
            <ProcessLine cycle={c} />
          </div>
        )
      }}</Load>
    </Block>
  )
}


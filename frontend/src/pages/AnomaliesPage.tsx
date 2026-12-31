import { useMemo, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router'
import { useScope } from '@/app/scope'
import { colour } from '@/app/theme'
import { SEVERITIES, severityTone, useAnomalies, useDetect, useSetStatus, type NewStatus } from '@/features/anomalies/queries'
import { evidenceShares, filterEvents, scoreOf, type Filter } from '@/features/anomalies/logic'
import { useBuilding, usePoints, useSummedSeries, useZoneNames, zoneName } from '@/features/buildings/queries'
import type { AnomalyEvent } from '@/shared/api/types'
import { useMe } from '@/shared/auth/AuthGate'
import { algorithm, count, degC, kw, NONE, num, pct, pointName, signed, words } from '@/shared/lib/format'
import { DAY, HOUR, MIN, STEP, dayClock, duration, iso, toWall } from '@/shared/lib/time'
import { Block, Empty, Load, PageHead, Problem, Reading, Segments, Status, Tabs, Wait } from '@/shared/ui/blocks'
import { Chart, grid, plain, textStyle, timeAxis, tipRows, tooltip, valueAxis } from '@/shared/ui/Chart'
import { Confirm } from '@/shared/ui/Confirm'
import { Prov } from '@/shared/ui/provenance'

const FILL = { LOW: '#8d8d97', MEDIUM: '#f5c542', HIGH: '#ff8f9c', CRITICAL: '#ff5560' }
const SHAPE = { LOW: 'circle', MEDIUM: 'triangle', HIGH: 'diamond', CRITICAL: 'rect' }
const ALL: Filter = { severities: [...SEVERITIES], status: '', type: '', room: '', text: '' }

export function AnomaliesPage() {
  const { building, moment } = useScope()
  const [params, setParams] = useSearchParams()
  const detail = useBuilding(building)
  const zone = detail.data?.timezone ?? 'UTC'
  const events = useAnomalies(building)
  const room = useZoneNames(building)
  const [filter, setFilter] = useState<Filter>(ALL)
  const [tab, setTab] = useState<'list' | 'time'>('list')
  const shown = useMemo(() => filterEvents(events.data ?? [], filter, room), [events.data, filter, room])
  const asked = params.get('event')
  const event = events.data?.find((e) => e.id === asked) ?? [...shown].sort((a, b) => SEVERITIES.indexOf(b.severity) - SEVERITIES.indexOf(a.severity))[0]
  const select = (id: string) => setParams((p) => { const n = new URLSearchParams(p); n.set('event', id); return n }, { replace: true, preventScrollReset: true })
  const open = events.data?.filter((e) => e.status === 'OPEN').length ?? 0
  const set = (part: Partial<Filter>) => setFilter({ ...filter, ...part })

  return (
    <div className="page">
      <PageHead title="Alerts" aside={<Detect building={building} moment={moment} zone={zone} onFound={(e) => e[0] && select(e[0].id)} />} answer={events.data ? (events.data.length ? `${count(open, 'open anomaly', 'open anomalies')} in ${detail.data?.name ?? building}` : 'No anomaly is stored for this building') : undefined}>
        <p>Times when the building used energy differently than expected. Choose one to see why. Periods nobody has checked stay empty.</p>
      </PageHead>

      <Load query={events} height={420}>{(all) => all.length ? <>
        <div className="controls">
          <fieldset className="field plain"><legend>Severity</legend><div className="row">{SEVERITIES.map((s) => (
            <label className="check" key={s}><input type="checkbox" checked={filter.severities.includes(s)} onChange={() => set({ severities: filter.severities.includes(s) ? filter.severities.filter((x) => x !== s) : [...filter.severities, s] })} /><Status tone={severityTone[s]}>{words(s)}</Status></label>
          ))}</div></fieldset>
          <label className="field"><span>Search</span><input type="search" value={filter.text} placeholder="fan power" onChange={(e) => set({ text: e.target.value })} /></label>
          <details className="more"><summary>More filters</summary><div className="row">
            <label className="field"><span>Status</span><select value={filter.status} onChange={(e) => set({ status: e.target.value })}><option value="">Any</option>{['OPEN', 'ACKNOWLEDGED', 'RESOLVED', 'FALSE_POSITIVE'].map((s) => <option key={s} value={s}>{words(s)}</option>)}</select></label>
            <label className="field"><span>Kind</span><select value={filter.type} onChange={(e) => set({ type: e.target.value })}><option value="">Any</option>{[...new Set(all.map((e) => e.anomaly_type))].map((t) => <option key={t} value={t}>{words(t)}</option>)}</select></label>
            {all.some((e) => e.zone_id) && <label className="field"><span>Room</span><select value={filter.room} onChange={(e) => set({ room: e.target.value })}><option value="">Any</option>{detail.data?.zones.map((z) => <option key={z.id} value={z.id}>{zoneName(z)}</option>)}</select></label>}
          </div></details>
        </div>
        <Tabs label="Ways to see the alerts" value={tab} onChange={setTab} options={[{ value: 'list', label: 'List' }, { value: 'time', label: 'Timeline' }]}>
          {!shown.length ? <Empty title="No event matches these filters"><button type="button" className="link" onClick={() => setFilter(ALL)}>Clear the filters</button></Empty>
            : tab === 'time' ? <Block title="When it happened"><TimeField events={shown} selected={event?.id} zone={zone} room={room} onSelect={(id) => { select(id); setTab('list') }} /></Block>
            : event && <div className="grid split-list">
              <Block title={count(shown.length, 'event')}>
                <ul className="event-list" tabIndex={0} aria-label="Events">
                  {shown.map((e) => (
                    <li key={e.id}><button type="button" aria-pressed={e.id === event.id} onClick={() => select(e.id)}>
                      <Status tone={severityTone[e.severity]}>{words(e.anomaly_type)}</Status>
                      <span className="small soft">{e.zone_id ? `${room(e.zone_id)}, ` : ''}{dayClock(e.started_at, zone)}{e.status !== 'OPEN' ? `, ${words(e.status).toLowerCase()}` : ''}</span>
                    </button></li>
                  ))}
                </ul>
              </Block>
              <Sheet key={event.id} event={event} zone={zone} place={event.zone_id ? room(event.zone_id) : 'Whole building'} />
            </div>}
        </Tabs>
      </> : <Empty title="Nothing found so far">Researchers can check a period with the detector.</Empty>}</Load>
    </div>
  )
}

function TimeField({ events, selected, zone, room, onSelect }: { events: AnomalyEvent[]; selected: string | undefined; zone: string; room: (id: string) => string; onSelect: (id: string) => void }) {
  const option = useMemo(() => ({
    useUTC: true, grid: { ...grid, left: 74, bottom: 74, top: 10 }, xAxis: timeAxis(plain, { splitLine: { show: true, lineStyle: { color: plain.line } } }),
    yAxis: { type: 'category', data: SEVERITIES.map((s) => words(s)), axisTick: { show: false }, axisLine: { show: false }, splitLine: { show: true, lineStyle: { color: plain.line } }, axisLabel: { color: plain.strong, ...textStyle } },
    dataZoom: [{ type: 'slider', height: 26, bottom: 10, borderColor: plain.line, fillerColor: 'rgba(255,255,255,.1)', handleStyle: { color: colour.sheet, borderColor: colour.ink }, moveHandleStyle: { color: '#5b5b64' }, textStyle: { color: plain.text, ...textStyle }, brushSelect: false, showDataShadow: false, labelFormatter: (v: number) => new Date(v).toISOString().slice(0, 10) }, { type: 'inside', zoomOnMouseWheel: 'ctrl' }],
    tooltip: tooltip(plain, { trigger: 'item', formatter: (p: { data: { id: string } }) => {
      const e = events.find((x) => x.id === p.data.id)!
      return tipRows(words(e.anomaly_type), [
        { colour: FILL[e.severity], name: dayClock(e.started_at, zone), value: e.zone_id ? room(e.zone_id) : 'building' },
        { colour: colour.ink, name: 'Measured', value: `${kw(e.observed_kw)} kW` }, { colour: colour.predicted, name: 'Expected', value: `${kw(e.expected_kw)} kW` },
      ])
    } }),
    series: [{ type: 'scatter', data: events.map((e) => ({
      id: e.id, value: [toWall(e.started_at, zone), words(e.severity)], symbol: SHAPE[e.severity], symbolSize: e.id === selected ? 22 : 13,
      itemStyle: { color: FILL[e.severity], opacity: e.id === selected ? 1 : 0.72, borderColor: e.id === selected ? '#ffffff' : colour.sheet, borderWidth: e.id === selected ? 4 : 1 },
    })) }],
  }), [events, selected, zone, room])
  return <Chart option={option} height={270} label="Anomalies by time and severity" onPick={(p) => { const id = (p.data as { id?: string } | undefined)?.id; if (id) onSelect(id) }}
    legend={<span className="small soft">Drag the handles below to narrow the dates. Choose a mark to investigate it.</span>}
    table={{ columns: ['Start', 'Severity', 'Kind', 'Place', 'Measured, kW', 'Expected, kW'], rows: events.map((e) => [dayClock(e.started_at, zone), words(e.severity), words(e.anomaly_type), e.zone_id ? room(e.zone_id) : 'building', kw(e.observed_kw), kw(e.expected_kw)]) }} />
}

const DECISIONS: { status: NewStatus; button: string; title: string; text: string }[] = [
  { status: 'ACKNOWLEDGED', button: 'Acknowledge', title: 'Acknowledge this anomaly?', text: 'It stays on record as seen by you and no longer counts as open.' },
  { status: 'RESOLVED', button: 'Resolve', title: 'Mark this anomaly as resolved?', text: 'Use this when the cause is known and dealt with.' },
  { status: 'FALSE_POSITIVE', button: 'False alarm', title: 'Mark this as a false alarm?', text: 'The event stays on record as a detector mistake.' },
]

function Sheet({ event: e, zone, place }: { event: AnomalyEvent; zone: string; place: string }) {
  const { can } = useMe()
  const { go } = useScope()
  const navigate = useNavigate()
  const save = useSetStatus()
  const [ask, setAsk] = useState<(typeof DECISIONS)[number] | null>(null)
  const from = Date.parse(e.started_at)
  const to = e.ended_at ? Date.parse(e.ended_at) : from + STEP
  const score = scoreOf(e)
  const shares = evidenceShares(e)
  const c = e.context
  return (
    <Block title={`${words(e.anomaly_type)}, ${place.toLowerCase() === 'whole building' ? 'whole building' : place}`} note={`${dayClock(from, zone)}, for ${duration((to - from) / MIN)}`}
      aside={<Status tone={e.status === 'OPEN' ? severityTone[e.severity] : 'idle'}>{words(e.severity)} severity, {words(e.status).toLowerCase()}</Status>}>
      <div className="stack" style={{ gap: 24 }}>
        <p style={{ maxWidth: '74ch' }}>{e.zone_id ? e.explanation.summary.replace(`zone ${e.zone_id}`, place) : e.explanation.summary}</p>
        <dl className="readings">
          <Reading label="Measured" value={kw(e.observed_kw)} unit="kW" mark={<Prov kind="measured" />} />
          <Reading label="Expected" value={kw(e.expected_kw)} unit="kW" mark={<Prov kind="predicted" />} />
          <Reading label="Difference" value={signed(e.deviation_pct, 0)} unit="%" />
          <Reading label="Above the reference" value={num(e.wasted_kwh, 2)} unit="kWh" note={e.wasted_kwh == null ? 'not counted as waste' : 'estimate'} />
          {score && <Reading label="Anomaly score" value={num(score.value, 1)} note={score.threshold !== null ? `alarm above ${num(score.threshold, 1)}` : undefined} />}
        </dl>
        <div className="row">
          <button type="button" className="btn" onClick={() => { go({ moment: from }) }}>Go to this moment</button>
          <button type="button" className="btn" onClick={() => navigate(`/?building=${e.building_id}&at=${iso(from)}`)}>See the building then</button>
          {can('OPERATOR') ? DECISIONS.filter((d) => d.status !== e.status).map((d) => <button type="button" className="btn" key={d.status} onClick={() => { save.reset(); setAsk(d) }}>{d.button}</button>)
            : <span className="small soft">Operators can acknowledge or resolve events.</span>}
        </div>
        <Around event={e} zone={zone} />
        <div className="grid split-2">
          <div><h3 style={{ marginBottom: 10 }}>What set the detector off</h3>
            {shares.length ? <ul className="shares">{shares.map((s) => <li key={s.name}><span>{pointName(s.name)}</span><span className="bar"><i style={{ width: `${s.share}%` }} /></span><b>{num(s.share, 0)}%</b></li>)}</ul> : <p className="soft">A rule found this event, so there is no share of a score to show.</p>}
          </div>
          <div><h3 style={{ marginBottom: 10 }}>Conditions</h3>
            <dl className="readiness">
              <div><dt>Heating, cooling</dt><dd>{c?.hvac_state ? words(c.hvac_state) : NONE}</dd></div>
              {c?.lighting_state && <div><dt>Lights</dt><dd>{words(c.lighting_state)}</dd></div>}
              <div><dt>People</dt><dd>{c?.occupancy_count != null ? num(c.occupancy_count, 1) : 'not counted'}{c?.occupancy_source ? `, ${words(c.occupancy_source)}` : ''}</dd></div>
              <div><dt>Outside</dt><dd>{degC(c?.outdoor_temperature_degc)} °C</dd></div>
              <div><dt>Detector</dt><dd>{algorithm(e.provenance.model_version?.split('-')[0] ?? NONE)}</dd></div>
            </dl>
          </div>
        </div>
        <details><summary>All evidence</summary>
          <div className="table-wrap"><table><thead><tr><th>Factor</th><th className="n">Value</th><th>What it means</th></tr></thead><tbody>
            {e.explanation.evidence.map((x, i) => <tr key={i}><td>{pointName(x.factor)}</td><td className="n">{typeof x.value === 'number' ? num(x.value, 3) : x.value == null ? NONE : pointName(String(x.value))} {x.unit ?? ''}</td><td>{x.effect}</td></tr>)}
          </tbody></table></div>
        </details>
      </div>
      {ask && <Confirm open title={ask.title} action={ask.button} note="Note (optional)" busy={save.isPending} error={save.error} onClose={() => setAsk(null)}
        onConfirm={(note) => save.mutate({ id: e.id, status: ask.status, note }, { onSuccess: () => setAsk(null) })}><p>{ask.text}</p></Confirm>}
    </Block>
  )
}

/** The measured load around the event: the meters of the room, or the main meter. */
function Around({ event: e, zone }: { event: AnomalyEvent; zone: string }) {
  const points = usePoints(e.building_id)
  const ids = useMemo(() => {
    const all = points.data ?? []
    if (!e.zone_id) return all.filter((p) => p.point_type === 'electric_power_total' && !p.zone_id).slice(0, 1).map((p) => p.id)
    return all.filter((p) => p.zone_id === e.zone_id && ['lighting_power', 'plug_power', 'fan_power'].includes(p.point_type)).map((p) => p.id)
  }, [points.data, e.zone_id])
  const from = Date.parse(e.started_at)
  const to = e.ended_at ? Date.parse(e.ended_at) : from + STEP
  const series = useSummedSeries(ids, from - 12 * HOUR, to + 6 * HOUR, 15)
  const option = useMemo(() => {
    const w = (t: number) => toWall(t, zone)
    return {
      useUTC: true, grid, xAxis: timeAxis(), yAxis: valueAxis('kW'),
      tooltip: tooltip(plain, { valueFormatter: (v: number) => `${kw(v)} kW` }),
      series: [{ type: 'line', name: 'Measured', showSymbol: false, data: series.data?.map((p) => [w(p.t), p.v]), lineStyle: { color: colour.ink, width: 2 }, itemStyle: { color: colour.ink },
        markArea: { silent: true, itemStyle: { color: `${FILL[e.severity]}2e` }, label: { show: true, position: 'insideTop', color: plain.strong, ...textStyle }, data: [[{ name: 'Event', xAxis: w(from) }, { xAxis: w(to) }]] } }],
    }
  }, [series.data, zone, from, to, e.severity])
  if (points.data && !ids.length) return null
  if (series.error) return <Problem error={series.error} retry={series.refetch} />
  if (!series.data) return <Wait height={240} />
  return <Chart option={option} height={230} label="Measured load around the event"
    legend={<Prov kind="measured">{e.zone_id ? 'Lights, sockets and fans of the room' : 'Electricity at the main meter'}</Prov>}
    table={{ columns: ['Time', 'Measured, kW'], rows: series.data.map((p) => [dayClock(p.t, zone), kw(p.v)]) }} />
}

function Detect({ building, moment, zone, onFound }: { building: string; moment: number; zone: string; onFound: (e: AnomalyEvent[]) => void }) {
  const { can } = useMe()
  const run = useDetect()
  const [days, setDays] = useState(1)
  const [ask, setAsk] = useState(false)
  if (!can('RESEARCHER')) return <span className="small soft">Researchers can check more of the record.</span>
  const start = moment - days * DAY
  return (
    <div className="row">
      {run.data && <span className="small" role="status">{run.data.length ? `${count(run.data.length, 'event')} found, ${pct((run.data.filter((e) => e.severity !== 'LOW').length / run.data.length) * 100, 0)} above low severity` : 'Checked, nothing unusual found'}</span>}
      <button type="button" className="btn" onClick={() => { run.reset(); setAsk(true) }}>Check a period</button>
      <Confirm open={ask} title="Run the detector" action="Run the detector" busy={run.isPending} error={run.error} onClose={() => setAsk(false)}
        onConfirm={() => run.mutate({ building, start: iso(start), end: iso(moment) }, { onSuccess: (e) => { setAsk(false); onFound(e) } })}>
        <Segments label="Length of the period" value={days} onChange={setDays} options={[{ value: 1, label: '1 day' }, { value: 3, label: '3 days' }, { value: 7, label: '7 days' }]} />
        <p>{dayClock(start, zone)} to {dayClock(moment, zone)}</p>
        <p className="small soft">Events found are stored and announced to everybody. A new event of high or critical severity also starts a decision cycle; its result still needs a person’s approval unless a room is set to automatic.</p>
      </Confirm>
    </div>
  )
}

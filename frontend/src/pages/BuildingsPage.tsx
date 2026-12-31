import { useMemo, useState } from 'react'
import { openingMoment, useScope } from '@/app/scope'
import { HeatScale, Section } from '@/features/buildings/Section'
import { loadOf, useBuilding, useBuildingState, useBuildings, useCapabilities, useModels, usePoints, useRecord, useSummedSeries, zoneKind, zoneName, type ModelModule } from '@/features/buildings/queries'
import { LoadChart } from '@/features/forecasting/LoadChart'
import type { Building } from '@/shared/api/types'
import { algorithm, count, degC, kw, NONE, num, pct, pointName, words } from '@/shared/lib/format'
import { summarise } from '@/shared/lib/series'
import { DAY, STEP, day, dayClock, iso } from '@/shared/lib/time'
import { Block, Load, PageHead, Problem, Reading, Segments, Status, Tabs, Wait } from '@/shared/ui/blocks'

/** The four buildings of the record, side by side, and everything known about the chosen one. */
export function BuildingsPage() {
  const buildings = useBuildings()
  const { building } = useScope()
  return (
    <div className="page">
      <PageHead title="Buildings"><p>Choose a building. Every page then shows that one.</p></PageHead>
      <Load query={buildings} height={300}>{(all) => <div className="street">{all.map((b) => <House key={b.id} building={b} chosen={b.id === building} />)}</div>}</Load>
      <Chosen key={building} id={building} />
    </div>
  )
}

function House({ building, chosen }: { building: Building; chosen: boolean }) {
  const { moment, go } = useScope()
  const detail = useBuilding(building.id)
  const at = chosen ? moment : openingMoment(building.id)
  const state = useBuildingState(building.id, iso(at))
  return (
    <button type="button" className="house" aria-pressed={chosen} onClick={() => go({ building: building.id })}>
      <span className="house-draw" aria-hidden="true">
        {detail.data ? <Section building={detail.data} state={state.data} plain roomHeight={detail.data.zones.length > 5 ? 44 : 66} /> : <Wait height={90} />}
      </span>
      <h2>{building.name}</h2>
      <span className="small soft">{detail.data ? count(detail.data.zones.length, 'room') : ''}, {dayClock(at, building.timezone)}</span>
      <span className="small">{chosen ? <Status tone="good">Shown on every page</Status> : <span className="house-go">Show this building</span>}</span>
    </button>
  )
}

const SPANS = [{ value: 1, label: 'Day' }, { value: 7, label: 'Week' }, { value: 30, label: '30 days' }, { value: 365, label: 'Year' }]
const MODULES: { id: ModelModule; name: string }[] = [
  { id: 'forecasting', name: 'Energy forecasting' }, { id: 'occupancy-comfort', name: 'Occupancy and comfort' },
  { id: 'anomaly-detection', name: 'Anomaly detection' }, { id: 'digital-twin', name: 'Digital twin' },
]

function Chosen({ id }: { id: string }) {
  const { moment, momentIso } = useScope()
  const detail = useBuilding(id)
  const points = usePoints(id)
  const state = useBuildingState(id, momentIso)
  const record = useRecord(id)
  const [tab, setTab] = useState<'energy' | 'rooms' | 'data'>('energy')
  const [span, setSpan] = useState(7)
  const zone = detail.data?.timezone ?? 'UTC'
  const load = useMemo(() => loadOf(points.data), [points.data])
  const step = span <= 7 ? 15 : span <= 30 ? 60 : 1440
  const series = useSummedSeries(load?.ids ?? [], moment - span * DAY, moment + STEP, step)
  const sum = series.data ? summarise(series.data, step) : null

  return (
    <Tabs label="About the chosen building" value={tab} onChange={setTab} options={[{ value: 'energy', label: 'Energy' }, { value: 'rooms', label: 'Rooms' }, { value: 'data', label: 'Models and data' }]}>
      {tab === 'energy' && <Block title={`Energy of ${detail.data?.name ?? id}`} note={load?.label} aside={<Segments label="Period before the replay moment" value={span} options={SPANS} onChange={setSpan} />}>
        <div className="grid split-8-4">
          {series.error ? <Problem error={series.error} retry={series.refetch} /> : series.data ? <LoadChart measured={series.data} predicted={[]} moment={moment} zone={zone} height={280} label="Measured load in the chosen period" /> : <Wait height={310} />}
          <dl className="stack energy-facts">
            <Reading label="Energy used" value={sum ? num(sum.energy, sum.energy > 100 ? 0 : 1) : NONE} unit="kWh" note={sum && sum.coverage < 0.995 ? `${pct(sum.coverage * 100, 0)} of the period was recorded` : undefined} />
            <Reading label="Highest load" value={sum ? kw(sum.peak) : NONE} unit="kW" note={sum ? `${dayClock(sum.peakAt, zone)}${step > 15 ? `, ${step === 60 ? 'hourly' : 'daily'} mean` : ''}` : undefined} />
            <Reading label="Average load" value={sum ? kw(sum.mean) : NONE} unit="kW" />
          </dl>
        </div>
      </Block>}

      {tab === 'rooms' &&
        <Block title="Rooms" note={`Readings at ${dayClock(moment, zone)}`} aside={<HeatScale />}>
          {detail.data ? <div className="stack">
            <Load query={state} height={260}>{(s) => <>
              <Section building={detail.data} state={s} roomHeight={108} />
              <div className="table-wrap"><table>
                <thead><tr><th>Room</th><th>Use</th><th className="n">Air, °C</th><th className="n">Setpoint, °C</th><th className="n">Humidity</th><th className="n">CO₂, ppm</th><th>Occupancy</th></tr></thead>
                <tbody>{detail.data.zones.map((z) => {
                  const r = s.zones.find((q) => q.zone_id === z.id)
                  return <tr key={z.id}><td className="strong">{zoneName(z)}</td><td>{zoneKind(z)}</td><td className="n">{degC(r?.air_temperature_degc)}</td><td className="n">{degC(r?.setpoint_degc)}</td><td className="n">{r?.relative_humidity_pct != null ? pct(r.relative_humidity_pct, 0) : NONE}</td><td className="n">{num(r?.co2_ppm, 0)}</td>
                    <td>{r?.occupancy ? `${r.occupancy.presence ? (r.occupancy.count != null ? count(Math.round(r.occupancy.count), 'person', 'people') : 'occupied') : 'empty'}, ${words(r.occupancy.source)}` : 'no sensor'}</td></tr>
                })}</tbody>
              </table></div>
            </>}</Load>
          </div> : <Wait height={260} />}
        </Block>}
      {tab === 'data' && <div className="grid">
        <div className="grid split-2">
          <Block title="Models" note="As registered by each service"><Models building={id} /></Block>
          <Block title="Record">
            <dl className="readiness">
              <div><dt>Measured from</dt><dd>{record.start ? day(record.start, zone) : NONE}</dd></div>
              <div><dt>Measured until</dt><dd>{record.end ? day(record.end - STEP, zone) : NONE}</dd></div>
              <div><dt>Time zone</dt><dd>{zone.replace('_', ' ')}</dd></div>
              <div><dt>Datasets</dt><dd>{detail.data?.dataset_ids?.join(', ') || NONE}</dd></div>
              <div><dt>Signals</dt><dd>{points.data ? count(points.data.length, 'sensor or meter', 'sensors and meters') : NONE}</dd></div>
            </dl>
          </Block>
        </div>
      <Block title="What the data can and cannot say" note="From the capability list of the building’s dataset"><Capabilities dataset={detail.data?.dataset_ids?.find((d) => !d.startsWith('openmeteo'))} /></Block>
      </div>}
    </Tabs>
  )
}

function Models({ building }: { building: string }) {
  return <dl className="readiness">{MODULES.map((m) => <ModuleRow key={m.id} {...m} building={building} />)}</dl>
}

function ModuleRow({ id, name, building }: { id: ModelModule; name: string; building: string }) {
  const models = useModels(id)
  const own = models.data?.filter((m) => m.building_id === building) ?? []
  const active = own.filter((m) => m.status === 'ACTIVE')
  const stored = own.filter((m) => m.status === 'READY').length
  return (
    <div><dt>{name}</dt><dd>
      {models.error ? <Status tone="critical">List not available</Status> : !models.data ? 'Loading' : active.length ? (
        <>{active.map((m) => <div key={m.model_id}><Status tone="good">{algorithm(m.algorithm)}, in use</Status></div>)}{stored > 0 && <span className="small soft">{count(stored, 'trained alternative')}, not in use</span>}</>
      ) : <Status tone="idle">None for this building</Status>}
    </dd></div>
  )
}

const CAP = { MEASURED: 'good', SYNTHETIC: 'warning', ASSUMED: 'warning', MISSING: 'idle' } as const
function Capabilities({ dataset }: { dataset: string | undefined }) {
  const caps = useCapabilities(dataset)
  return (
    <Load query={caps} height={120}>{(c) => (
      <ul className="caps">{[...c.capabilities].sort((a, b) => a.status.localeCompare(b.status) || a.capability.localeCompare(b.capability)).map((x) => (
        <li key={x.capability}><Status tone={CAP[x.status]}>{pointName(x.capability)}</Status><span className="small soft">{words(x.status).toLowerCase()}</span></li>
      ))}</ul>
    )}</Load>
  )
}

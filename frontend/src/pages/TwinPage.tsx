import { useEffect, useMemo, useRef, useState } from 'react'
import { SCENARIOS } from '@/app/ReplayRail'
import { openingMoment, useScope } from '@/app/scope'
import { HeatScale, Section, type SimulatedRoom } from '@/features/buildings/Section'
import { useBuilding, useBuildingState, useModels, useZoneNames } from '@/features/buildings/queries'
import { metric } from '@/features/forecasting/models'
import { change, comfortWord, energyBasis, KINDS, problems, title, verdict, type Draft } from '@/features/twin/logic'
import { useRuns, useSimulate, type Run } from '@/features/twin/runs'
import { quantities, quantityLabel, TrajectoryChart, type Quantity } from '@/features/twin/TrajectoryChart'
import type { BuildingDetail, BuildingState } from '@/shared/api/types'
import { useMe } from '@/shared/auth/AuthGate'
import { algorithm, degC, kw, NONE, num, pct, words } from '@/shared/lib/format'
import { MIN, dayClock, duration } from '@/shared/lib/time'
import { Block, Empty, PageHead, Problem, Reading, Segments, Status, Wait } from '@/shared/ui/blocks'
import { Prov } from '@/shared/ui/provenance'

export function TwinPage() {
  const { building } = useScope()
  const detail = useBuilding(building)
  return (
    <div className="page">
      {detail.error ? <Problem error={detail.error} retry={() => detail.refetch()} /> : detail.data ? <Twin key={building} detail={detail.data} /> : <Wait height={520} />}
    </div>
  )
}

function Twin({ detail }: { detail: BuildingDetail }) {
  const { moment, momentIso } = useScope()
  const state = useBuildingState(detail.id, momentIso)
  const { runs, current, show, remove } = useRuns()
  const mine = runs.filter((r) => r.building === detail.id)
  const run = mine.find((r) => r.id === current) ?? null
  const all = detail.zones.map((z) => z.id)
  const [draft, setDraft] = useState<Draft>({ kind: 'HVAC_REDUCE', rooms: all.slice(0, 1), value: 50, duration: 120, offset: 0, horizon: 480 })
  const [room, setRoom] = useState(all[0]!)
  const [at, setAt] = useState(0)
  const name = useZoneNames(detail.id)
  const zone = detail.timezone

  // Start with the room that is heated or cooled most: an action in an idle room changes nothing.
  const chosenOnce = useRef(false)
  useEffect(() => {
    if (chosenOnce.current || !state.data) return
    chosenOnce.current = true
    const busiest = [...state.data.zones].sort((a, b) => (b.valve_position ?? 0) - (a.valve_position ?? 0))[0]
    if (!busiest?.valve_position) return
    setRoom(busiest.zone_id)
    setDraft((d) => ({ ...d, rooms: [busiest.zone_id] }))
  }, [state.data])

  const length = run?.result.zones?.find((z) => z.trajectory)?.trajectory?.timestamps.length ?? 0
  const step = Math.min(at, Math.max(0, length - 1))
  const simulated = useMemo(() => {
    if (!run) return undefined
    return new Map<string, SimulatedRoom>((run.result.zones ?? []).flatMap((z) => {
      const t = z.trajectory?.result_temperature_degc[step]
      const b = z.trajectory?.baseline_temperature_degc[step]
      return t === undefined || b === undefined ? [] : [[z.zone_id, { temperature: t, delta: t - b }]]
    }))
  }, [run, step])
  const acted = new Set(run ? (run.result.actions ?? []).map((a) => a.zone_id) : draft.kind === 'NONE' ? [] : draft.rooms)
  const hasTwin = state.data ? state.data.twin_model !== null : null
  const time = run ? run.start + (step + 1) * 15 * MIN : moment

  const pickRoom = (id: string) => {
    setRoom(id)
    if (!run && hasTwin) setDraft((d) => ({ ...d, rooms: d.rooms.includes(id) ? d.rooms.filter((r) => r !== id) : [...d.rooms, id] }))
  }

  return (
    <>
      <PageHead title="Digital twin" answer={run ? verdict(run.result) : hasTwin === false ? `${detail.name}, as measured` : `What if ${detail.name} were run differently?`}>
        <p>{run ? <>An estimate by the digital twin for {duration(run.draft.horizon)} from {dayClock(run.start, zone)}. Nothing was changed in the building and no saving has been measured.</>
          : hasTwin === false ? 'This building has no digital twin: its rooms can be seen here, but not simulated.' : 'Pick rooms, pick an action, press Run. The twin simulates the same hours with and without it. Nothing real is touched.'}</p>
      </PageHead>

      <div className="grid twin-top">
        <div className="block stack">
          <div className="row between">
            {run ? <Prov kind="simulated">Simulated, {dayClock(time, zone)}</Prov> : <Prov kind="measured">Measured, {dayClock(time, zone)}</Prov>}
            <HeatScale />
          </div>
          {state.error && !state.data ? <Problem error={state.error} retry={() => state.refetch()} /> : (
            <Section building={detail} state={state.data} roomHeight={detail.zones.length > 5 ? 140 : 190} selected={room} onSelect={pickRoom} simulated={simulated} acted={acted} />
          )}
          {run && length > 0 && (
            <label className="scrub"><span className="small">Move through the simulated hours</span>
              <input type="range" min={0} max={length - 1} value={step} onChange={(e) => setAt(Number(e.target.value))} aria-valuetext={dayClock(time, zone)} />
              <span className="small soft row between"><span>{dayClock(run.start, zone)}</span><span>{duration(run.draft.horizon)} later</span></span>
            </label>
          )}
          {run && <div><button type="button" className="btn" onClick={() => show(null)}>Back to the measured building</button></div>}
          {!run && hasTwin && <p className="small soft">Choose rooms in the drawing to add them to the scenario or take them out. Dotted frames mark the chosen rooms.</p>}
        </div>
        {hasTwin === false ? <RoomNow id={room} state={state.data} name={name(room)} />
          : <Bench detail={detail} draft={draft} setDraft={setDraft} moment={moment} zone={zone} onRun={() => setAt(1e6)} />}
      </div>

      {run && <Result run={run} room={room} setRoom={setRoom} step={step} setStep={setAt} zone={zone} name={name} rooms={detail.zones.map((z) => z.id)} />}

      {mine.length > 0 && (
        <div className="gap-top"><Block title="Scenarios compared" note="All simulated, kept while this page is open">
          <div className="table-wrap"><table>
            <thead><tr><th>Scenario</th><th>From</th><th className="n">Length</th><th className="n">No action, kWh</th><th className="n">Scenario, kWh</th><th className="n">Change</th><th className="n">Peak, kW</th><th>Comfort</th><th><span className="sr">Remove</span></th></tr></thead>
            <tbody>{mine.map((r) => {
              const c = comfortWord(r.result)
              return <tr key={r.id} className={r.id === run?.id ? 'chosen' : ''}>
                <td><button type="button" className="link" aria-pressed={r.id === run?.id} onClick={() => { show(r.id); setAt(1e6) }}>{r.title}</button></td>
                <td>{dayClock(r.start, zone)}</td><td className="n">{duration(r.draft.horizon)}</td><td className="n">{num(r.result.baseline.energy_kwh, 2)}</td><td className="n">{num(r.result.result.energy_kwh, 2)}</td>
                <td className="n">{r.result.actions?.length ? change(r.result) : NONE}</td><td className="n">{num(r.result.result.peak_kw, 2)}</td><td>{c ? <Status tone={c.tone}>{c.text}</Status> : NONE}</td>
                <td className="n"><button type="button" className="link" onClick={() => remove(r.id)} aria-label={`Remove ${r.title}`}>Remove</button></td>
              </tr>
            })}</tbody>
          </table></div>
        </Block></div>
      )}

      <div className="grid split-2 gap-top">
        {hasTwin !== false && <RoomNow id={room} state={state.data} name={name(room)} />}
        <TwinModel building={detail.id} state={state.data} />
      </div>
    </>
  )
}

function Bench({ detail, draft, setDraft, moment, zone, onRun }: { detail: BuildingDetail; draft: Draft; setDraft: (d: Draft) => void; moment: number; zone: string; onRun: () => void }) {
  const { can } = useMe()
  const { go } = useScope()
  const simulate = useSimulate()
  const name = useZoneNames(detail.id)
  const [strict, setStrict] = useState(false)
  const set = (part: Partial<Draft>) => setDraft({ ...draft, ...part })
  const wrong = problems(draft)
  const inside = moment >= SCENARIOS.start && moment < SCENARIOS.end
  const times = [15, 30, 60, 120, 240, 480, 720, 1440]
  const run = () => simulate.mutate({ building: detail.id, start: moment, draft, title: title(draft, name, detail.zones.length), strict }, { onSuccess: onRun })
  return (
    <Block title="Try something" note={`Starts at the replay moment, ${dayClock(moment, zone)}`}>
      {!inside ? (
        <Empty title="Scenarios cannot start here"><p>The twin may only be used from July 2019 to June 2021, so later data stays unseen for testing.</p><button type="button" className="link" onClick={() => go({ moment: openingMoment(detail.id) })}>Go to January 2021</button></Empty>
      ) : (
        <form className="stack" onSubmit={(e) => { e.preventDefault(); if (!wrong.length) run() }}>
          <div className="field"><span>1. What to do with heating and cooling</span>
            <div className="kinds" role="group" aria-label="Kind of action">{KINDS.map((k) => (
              <button key={k.value} type="button" aria-pressed={draft.kind === k.value} onClick={() => { simulate.reset(); set({ kind: k.value, value: k.value === 'SET_SETPOINT' ? 21 : 50 }) }}>{k.label}</button>
            ))}</div>
          </div>
          {draft.kind !== 'NONE' && <>
            <div className="field"><span>2. In which rooms</span>
              <div className="row">{detail.zones.map((z) => (
                <label className="check" key={z.id}><input type="checkbox" checked={draft.rooms.includes(z.id)} onChange={() => set({ rooms: draft.rooms.includes(z.id) ? draft.rooms.filter((r) => r !== z.id) : [...draft.rooms, z.id] })} />{name(z.id)}</label>
              ))}</div>
            </div>
            {draft.kind === 'HVAC_REDUCE' && <label className="field"><span>Leave running at {num(draft.value, 0)}%</span><input type="range" min={0} max={90} step={10} value={draft.value} onChange={(e) => set({ value: Number(e.target.value) })} /></label>}
            {draft.kind === 'SET_SETPOINT' && <label className="field"><span>New setpoint, °C</span><input type="number" min={15} max={30} step={0.5} required value={Number.isFinite(draft.value) ? draft.value : ''} onChange={(e) => set({ value: e.target.valueAsNumber })} /><span className="small">The twin refuses this where it has no approved model of the room’s controller.</span></label>}
            <div className="grid split-2" style={{ gap: 14 }}>
              <label className="field"><span>For</span><select value={draft.duration} onChange={(e) => set({ duration: Number(e.target.value) })}>{times.map((t) => <option key={t} value={t}>{duration(t)}</option>)}</select></label>
              <label className="field"><span>Starting</span><select value={draft.offset} onChange={(e) => set({ offset: Number(e.target.value) })}>{[0, 60, 120, 240, 480].map((t) => <option key={t} value={t}>{t ? `after ${duration(t)}` : 'at once'}</option>)}</select></label>
            </div>
          </>}
          <div className="field"><span>3. How long to simulate</span><Segments label="Simulated time" value={draft.horizon} onChange={(horizon) => set({ horizon })} options={[240, 480, 1440, 2880].map((v) => ({ value: v, label: duration(v) }))} /></div>
          <details><summary>More options</summary><label className="check"><input type="checkbox" checked={strict} onChange={() => setStrict(!strict)} />Refuse anything outside what the twin was trained on</label></details>
          {wrong.map((w) => <p key={w} className="small" role="alert">{w}</p>)}
          {can('RESEARCHER') ? <button type="submit" className="btn fill" disabled={wrong.length > 0 || simulate.isPending}>{simulate.isPending ? 'Simulating…' : 'Run the simulation'}</button>
            : <p className="small soft">Running scenarios needs the researcher role. You can look at the measured building.</p>}
          <div aria-live="polite">{simulate.error && <Problem error={simulate.error} retry={run} />}</div>
        </form>
      )}
    </Block>
  )
}

function Result({ run, room, setRoom, step, setStep, zone, name, rooms }: { run: Run; room: string; setRoom: (id: string) => void; step: number; setStep: (i: number) => void; zone: string; name: (id: string) => string; rooms: string[] }) {
  const [wanted, setQuantity] = useState<Quantity>('temperature')
  const r = run.result
  const outcome = r.zones?.find((z) => z.zone_id === room)
  const t = outcome?.trajectory
  const quantity = t && quantities(t).includes(wanted) ? wanted : 'temperature'
  const own = r.actions?.find((a) => a.zone_id === room)
  const from = run.start + (own?.start_offset_min ?? 0) * MIN
  const comfort = comfortWord(r)
  return (
    <div className="grid twin-top gap-top">
      <Block title={`${name(room)}, hour by hour`} aside={<div className="row">
        {t && <Segments label="Quantity" value={quantity} onChange={setQuantity} options={quantities(t).map((q) => ({ value: q, label: quantityLabel(q) }))} />}
        <label className="field"><span className="sr">Room</span><select value={room} onChange={(e) => setRoom(e.target.value)}>{rooms.map((z) => <option key={z} value={z}>{name(z)}</option>)}</select></label>
      </div>}>
        {t ? <TrajectoryChart trajectory={t} quantity={quantity} zone={zone} at={step} room={name(room)} onPick={setStep} acts={own ? { from, to: from + own.duration_min * MIN } : null} /> : <Empty title="The twin does not simulate this room" />}
        {outcome?.final_temp_delta_degc != null && Math.abs(outcome.final_temp_delta_degc) >= 0.05 && <p className="small soft">At the end the room is still {num(Math.abs(outcome.final_temp_delta_degc), 1)} K {outcome.final_temp_delta_degc < 0 ? 'colder' : 'warmer'} than without the action. Part of the saved energy may be needed later to make up for it.</p>}
      </Block>
      <div className="grid">
        <Block title="With and without the action" note={r.baseline.energy_kwh === null ? undefined : `Energy: ${energyBasis(r)}`}>
          {r.baseline.energy_kwh === null ? <Empty title="No energy estimate">The twin of this building models temperatures only.</Empty> : (
            <Versus rows={[['Energy', r.baseline.energy_kwh, r.result.energy_kwh, 'kWh'], ['Peak', r.baseline.peak_kw, r.result.peak_kw, 'kW']]} />
          )}
          {comfort && <p style={{ marginTop: 16 }}><Status tone={comfort.tone}>{comfort.text}</Status></p>}
          {r.comfort?.occupancy_known === false && <p className="small soft">Occupancy was not measured, so every hour counts as occupied.</p>}
        </Block>
        <Block title="How far to trust it">
          <ul className="notes">
            <li>{r.in_distribution ? 'The conditions are like those the twin was trained on.' : 'Outside the conditions the twin was trained on. Treat this as a rough guess.'}</li>
            <li>Nobody has tested these actions in the real building, so the effect is an estimate.</li>
          </ul>
          {Boolean(r.validity_notes?.length) && <details open={!r.in_distribution} style={{ marginTop: 10 }}><summary>All notes of the twin ({r.validity_notes!.length})</summary><ul className="notes">{r.validity_notes!.map((n) => <li key={n}>{n}</li>)}</ul></details>}
          {Boolean(r.assumptions?.length) && <details style={{ marginTop: 10 }}><summary>Assumptions</summary><ul className="notes">{r.assumptions!.map((a) => <li key={a.field + a.reason}>{a.reason}</li>)}</ul></details>}
          <p className="small soft" style={{ marginTop: 10 }}>Model {r.provenance.model_version}</p>
        </Block>
      </div>
    </div>
  )
}

function Versus({ rows }: { rows: [string, number | null, number | null, string][] }) {
  return (
    <div className="versus">{rows.map(([label, base, result, unit]) => {
      const top = Math.max(base ?? 0, result ?? 0) || 1
      return (
        <div key={label}><h3>{label}</h3>
          <p><span>No action</span><i style={{ width: `${((base ?? 0) / top) * 100}%` }} /><b>{num(base, 2)} {unit}</b></p>
          <p className="sim"><span>Scenario</span><i style={{ width: `${((result ?? 0) / top) * 100}%` }} /><b>{num(result, 2)} {unit}</b></p>
        </div>
      )
    })}</div>
  )
}

function RoomNow({ id, state, name }: { id: string; state: BuildingState | undefined; name: string }) {
  const s = state?.zones.find((z) => z.zone_id === id)
  const e = s?.equipment
  const rows: [string, string | null][] = [
    ['Setpoint', s?.setpoint_degc != null ? `${degC(s.setpoint_degc)} °C` : null],
    ['Heating, cooling', s?.hvac_mode ? words(s.hvac_mode) : null],
    ['Valve', s?.valve_position != null ? `${pct(s.valve_position * 100, 0)} open` : null],
    ['Cooling delivered', e?.cooling_power_kw != null ? `${kw(e.cooling_power_kw)} kW` : null],
    ['Humidity', s?.relative_humidity_pct != null ? pct(s.relative_humidity_pct, 0) : null],
    ['CO₂', s?.co2_ppm != null ? `${num(s.co2_ppm, 0)} ppm` : null],
    ['People', s?.occupancy ? (s.occupancy.count != null ? num(s.occupancy.count, 0) : s.occupancy.presence ? 'Somebody is there' : 'Empty') : null],
    ['Lights', e?.lighting_power_kw != null ? `${kw(e.lighting_power_kw)} kW` : null],
    ['Sockets', e?.plug_power_kw != null ? `${kw(e.plug_power_kw)} kW` : null],
    ['Fans', e?.fan_power_kw != null ? `${kw(e.fan_power_kw)} kW` : null],
    ['Windows', e?.window_open != null ? (e.window_open ? 'Open' : 'Closed') : null],
  ]
  return (
    <Block title={`${name}, measured`} note="At the replay moment. Choose another room in the drawing.">
      {s ? <div className="stack">
        <dl className="readings"><Reading label="Air temperature" value={degC(s.air_temperature_degc)} unit="°C" mark={<Prov kind="measured" />} /></dl>
        <dl className="readiness">{rows.filter(([, v]) => v !== null).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      </div> : <Wait height={200} />}
    </Block>
  )
}

function TwinModel({ building, state }: { building: string; state: BuildingState | undefined }) {
  const models = useModels('digital-twin')
  const m = models.data?.find((x) => x.building_id === building && x.status === 'ACTIVE')
  if (state && !state.twin_model) return <Block title="Digital twin"><Empty title="No twin for this building">The twins were fitted to the NEST units, where heating and cooling was recorded over years. This record covers a few weeks.</Empty></Block>
  return (
    <Block title="The twin itself" note="Room temperature error on the test period, July 2022 to June 2023">
      {models.error ? <Problem error={models.error} retry={() => models.refetch()} /> : m ? <div className="stack">
        <p>{algorithm(m.algorithm)}, {m.version}</p>
        <div className="table-wrap"><table><thead><tr><th>Simulated ahead</th><th className="n">Twin, K</th><th className="n">Assuming no change, K</th></tr></thead>
          <tbody>{(['1h', '6h', '24h'] as const).map((h) => <tr key={h}><td>{h.replace('h', ' h')}</td><td className="n">{num(metric(m, `test_selected_mae_${h}`), 2)}</td><td className="n">{num(metric(m, `test_persistence_mae_${h}`), 2)}</td></tr>)}</tbody></table></div>
        <p className="small soft">Mean absolute error. How rooms react to an action was never tested in the real building, so savings stay estimates.</p>
      </div> : <Wait height={180} />}
    </Block>
  )
}

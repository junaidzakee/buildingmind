import { useMemo, useState } from 'react'
import { useScope } from '@/app/scope'
import { colour } from '@/app/theme'
import { loadOf, useBuilding, useModels, usePoints, useSummedSeries } from '@/features/buildings/queries'
import { horizonText, LoadChart, nearPoints } from '@/features/forecasting/LoadChart'
import { activeModel, contenders, metric } from '@/features/forecasting/models'
import { HORIZONS, hoursBetween, useCurve, useForecast, type Horizon, type Predicted, type Target } from '@/features/forecasting/queries'
import { algorithm, count, kw, NONE, num, pct, signed } from '@/shared/lib/format'
import { errorOf, type Pair, type Sample } from '@/shared/lib/series'
import { DAY, HOUR, MIN, STEP, dayClock, duration } from '@/shared/lib/time'
import { Block, Empty, Load, PageHead, Problem, Reading, Segments, Status, Tabs, Wait } from '@/shared/ui/blocks'
import { Chart, grid, plain, textStyle, tipRows, tooltip } from '@/shared/ui/Chart'
import { Prov } from '@/shared/ui/provenance'

const RANGES = [{ value: 1, label: '1 day' }, { value: 3, label: '3 days' }, { value: 7, label: '7 days' }]

export function ForecastPage() {
  const { building, moment } = useScope()
  const detail = useBuilding(building)
  const points = usePoints(building)
  const load = useMemo(() => loadOf(points.data), [points.data])
  const zone = detail.data?.timezone ?? 'UTC'
  if (points.isPending || !detail.data) return <div className="page"><PageHead title="Forecast" /><Wait height={460} /></div>
  if (!load?.target) {
    return (
      <div className="page"><PageHead title="Forecast" />
        <Empty title={`No energy forecast for ${detail.data.name}`}>The models forecast the load at a building’s main meter. This building was measured room by room and has no main meter. Choose one of the NEST units to see forecasts.</Empty>
      </div>
    )
  }
  return <Forecasting key={building} building={building} name={detail.data.name} target={load.target} ids={load.ids} moment={moment} zone={zone} />
}

function Forecasting({ building, name, target, ids, moment, zone }: { building: string; name: string; target: Target; ids: string[]; moment: number; zone: string }) {
  const [horizon, setHorizon] = useState<Horizon>(1440)
  const [range, setRange] = useState(1)
  const [show, setShow] = useState({ measured: true, predicted: true, interval: true, later: false })
  const [tab, setTab] = useState<'chart' | 'models'>('chart')
  const [picked, setPicked] = useState<number | null>(null)
  const start = moment - range * DAY
  const end = moment + horizon * MIN
  const step = range === 7 ? 3 * HOUR : HOUR

  const now = useForecast(building, target, moment)
  const curve = useCurve(building, target, horizon, start, end, step)
  const series = useSummedSeries(ids, start, moment + DAY + STEP, 15)
  const measured = useMemo(() => series.data?.filter((p) => p.t <= moment) ?? [], [series.data, moment])
  const later = useMemo(() => series.data?.filter((p) => p.t >= moment && p.t <= Math.max(end, moment + HOUR)) ?? [], [series.data, moment, end])
  const near = useMemo(() => (now.data ? nearPoints(now.data.forecasts, Date.parse(now.data.issue_time)) : []), [now.data])
  const actual = useMemo(() => new Map(series.data?.map((p) => [p.t, p.v])), [series.data])
  const pairs = useMemo<Pair[]>(() => (curve.data ?? []).flatMap((p) => {
    const a = p.t <= moment ? actual.get(p.t) : null
    return a == null ? [] : [{ t: p.t, actual: a, predicted: p.value, lower: p.lower, upper: p.upper }]
  }), [curve.data, actual, moment])
  const toggle = (key: keyof typeof show) => (
    <label className="check"><input type="checkbox" checked={show[key]} onChange={() => setShow({ ...show, [key]: !show[key] })} />
      {{ measured: 'Measured', predicted: 'Predicted', interval: 'Interval', later: 'What happened next' }[key]}</label>
  )

  return (
    <div className="page">
      <PageHead title="Forecast" answer={now.data && <>{kw(now.data.forecasts.find((f) => f.horizon_min === 1440)?.value)} kW expected at this time tomorrow</>}>
        <p>{name}, {target === 'electric_power_gross' ? 'load before solar production' : 'electricity at the main meter'}. The model sees only what was recorded up to {dayClock(moment, zone)}.</p>
      </PageHead>

      <Tabs label="Parts of the forecast" value={tab} onChange={setTab} options={[{ value: 'chart', label: 'Forecast' }, { value: 'models', label: 'How good is it?' }]}>
      {tab === 'chart' ? <>
      <div className="controls">
        <div className="field"><span>How far ahead</span><Segments label="How far ahead" value={horizon} onChange={(h) => { setHorizon(h); setPicked(null) }} options={HORIZONS.map((h) => ({ value: h, label: h === 1440 ? '24 h' : `${h} min` }))} /></div>
        <div className="field"><span>Look back</span><Segments label="Look back" value={range} onChange={(r) => { setRange(r); setPicked(null) }} options={RANGES} /></div>
        <details className="more"><summary>Lines to show</summary><fieldset className="row field plain"><legend className="sr">Lines to show</legend>{toggle('measured')}{toggle('predicted')}{toggle('interval')}{toggle('later')}</fieldset></details>
      </div>

      <div className="grid split-forecast">
        <Block title={horizon === 1440 ? 'Measured load against the day-ahead forecast' : `Measured load against the ${horizon}-minute forecast`} note={`Every predicted point was issued ${horizonText(horizon)} before its own time`}>
          {series.error ? <Problem error={series.error} retry={series.refetch} /> : curve.error ? <Problem error={curve.error} retry={() => curve.refetch()} /> : !series.data ? <Wait height={450} /> : (
            <LoadChart measured={show.measured ? measured : []} later={show.later ? later : undefined} predicted={show.predicted ? curve.data ?? [] : []} near={show.predicted ? near : []}
              showBand={show.interval && show.predicted} moment={moment} zone={zone} height={420} until={Math.max(end, moment + HOUR)} label={`Measured and predicted load of ${name}`} onPick={setPicked} />
          )}
          <p className="small soft" role="status">{curve.isFetching ? `Asking the model for ${count(hoursBetween(start, end, step).length, 'forecast')}…` : 'Choose a point on a line to inspect it. The circles are the forecasts issued at the replay moment.'}</p>
        </Block>
        <Inspect picked={picked} moment={moment} zone={zone} curve={curve.data ?? []} near={near} actual={actual} reveal={show.later} pairs={pairs} />
      </div>

      </> : <div className="grid split-2">
        <ModelRace building={building} horizon={horizon} />
        <div className="grid">
          <ActiveModel building={building} />
          <Block title="Confidence and assumptions">
            <Load query={now} height={120}>{(f) => (
              <ul className="notes">
                {f.interval_level != null && <li>The interval is meant to hold {pct(f.interval_level * 100, 0)} of the outcomes.</li>}
                {f.assumptions?.map((a) => <li key={a.field + a.reason}>{a.reason.charAt(0).toUpperCase() + a.reason.slice(1)}.</li>)}
                <li>Inputs: {f.context_set?.toLowerCase().replaceAll('_', ', ')}. Model {f.provenance.model_version}.</li>
              </ul>
            )}</Load>
          </Block>
        </div>
      </div>}
      </Tabs>
    </div>
  )
}

function Inspect({ picked, moment, zone, curve, near, actual, reveal, pairs }: {
  picked: number | null; moment: number; zone: string; curve: Predicted[]; near: Predicted[]; actual: Map<number, Sample['v']>; reveal: boolean; pairs: Pair[]
}) {
  const t = picked ?? pairs.at(-1)?.t ?? null
  const p = [...near, ...curve].find((q) => q.t === t)
  const known = t !== null && (t <= moment || reveal) ? actual.get(t) ?? null : null
  const error = p && known !== null ? p.value - known : null
  const on = errorOf(pairs)
  return (
    <div className="grid">
      <Block title="Point" note={t === null ? undefined : dayClock(t, zone)}>
        {t === null ? <p className="soft">Choose a point on a line.</p> : (
          <dl className="stack">
            <Reading label="Predicted" value={kw(p?.value)} unit="kW" mark={<Prov kind="predicted">{p?.lower != null && p.upper != null ? `${kw(p.lower)} to ${kw(p.upper)} kW` : 'No interval'}</Prov>} note={p ? `issued ${duration((p.t - p.issued) / MIN)} earlier` : 'no forecast for this step'} />
            <Reading label="Measured" value={kw(known)} unit="kW" note={known === null ? (t > moment ? 'later than the replay moment' : 'not recorded') : error !== null ? `forecast was ${signed(error, 3)} kW off` : undefined} />
          </dl>
        )}
      </Block>
      <Block title="On this chart" note="Of the points you see, not the model’s evaluation">
        {on ? <dl className="readiness">
          <div><dt>Average error</dt><dd>{num(on.mae, 3)} kW</dd></div>
          <div><dt>Leaning</dt><dd>{Math.abs(on.bias) < 0.0005 ? 'neither way' : `${num(Math.abs(on.bias), 3)} kW too ${on.bias > 0 ? 'high' : 'low'}`}</dd></div>
          <div><dt>Inside the interval</dt><dd>{on.inside === null ? NONE : pct(on.inside * 100, 0)} of {on.n}</dd></div>
        </dl> : <p className="soft">No point has both a forecast and a measurement yet.</p>}
      </Block>
    </div>
  )
}

function ActiveModel({ building }: { building: string }) {
  const models = useModels('forecasting')
  return (
    <Block title="The model in use" note="Scored on the test period, July 2022 to June 2023">
      <Load query={models} height={200}>{(all) => {
        const m = activeModel(all, building)
        if (!m) return <Empty title="No active model for this building" />
        return <div className="stack">
          <p className="row"><Status tone="good">{algorithm(m.algorithm)}</Status><span className="small soft">{m.version}</span></p>
          <div className="table-wrap"><table>
            <thead><tr><th>Ahead</th><th className="n">MAE, kW</th><th className="n">RMSE, kW</th><th className="n">R²</th><th className="n">MAPE</th><th className="n">Inside interval</th></tr></thead>
            <tbody>{HORIZONS.map((h) => {
              const v = (k: string) => metric(m, `test_h${h}_${k}`)
              const cover = v('coverage')
              return <tr key={h}><td>{horizonText(h)}</td><td className="n">{num(v('mae'), 3)}</td><td className="n">{num(v('rmse'), 3)}</td><td className="n">{num(v('r2'), 2)}</td><td className="n">{pct(v('mape'))}</td><td className="n">{cover === null ? NONE : pct(cover * 100, 0)}</td></tr>
            })}</tbody>
          </table></div>
        </div>
      }}</Load>
    </Block>
  )
}

function ModelRace({ building, horizon }: { building: string; horizon: Horizon }) {
  const models = useModels('forecasting')
  return (
    <Block title="Models compared" note={`Average error ${horizonText(horizon)} ahead, best stored model of each kind by validation error`}>
      <Load query={models} height={360}>{(all) => {
        const rows = contenders(all, building, horizon)
        return rows.length ? <Race rows={rows} /> : <Empty title="No evaluated models are stored for this horizon" />
      }}</Load>
    </Block>
  )
}

function Race({ rows }: { rows: ReturnType<typeof contenders> }) {
  const option = useMemo(() => {
    const names = rows.map((r) => algorithm(r.model.algorithm))
    return {
      grid: { ...grid, left: 112, right: 64, top: 8 },
      xAxis: { type: 'value', min: 0, axisLabel: { color: plain.text, ...textStyle }, splitLine: { lineStyle: { color: plain.line } } },
      yAxis: { type: 'category', inverse: true, data: names, axisTick: { show: false }, axisLine: { lineStyle: { color: plain.text } }, axisLabel: { color: plain.strong, ...textStyle, fontSize: 13 } },
      tooltip: tooltip(plain, {
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(255,255,255,.05)' } },
        formatter: (p: { dataIndex: number }[]) => {
          const r = rows[p[0]!.dataIndex]!
          return tipRows(`${algorithm(r.model.algorithm)}${r.active ? ', in use' : ''}`, [
            { colour: r.active ? colour.predicted : '#7c7c86', name: 'Validation error', value: `${num(r.validation, 4)} kW` },
            { colour: colour.ink, name: 'Test error', value: r.test === null ? NONE : `${num(r.test, 4)} kW` },
          ])
        },
      }),
      series: [
        { type: 'bar', name: 'Validation', barWidth: 16, data: rows.map((r) => ({ value: r.validation, itemStyle: { color: r.active ? colour.predicted : '#5b5b64', borderRadius: [0, 2, 2, 0] } })),
          label: { show: true, position: 'right', color: plain.strong, ...textStyle, formatter: (p: { value: number }) => num(p.value, 3) } },
        { type: 'scatter', name: 'Test', symbol: 'rect', symbolSize: [3, 24], itemStyle: { color: colour.ink }, data: rows.map((r, i) => [r.test, i]), z: 5 },
      ],
    }
  }, [rows])
  const active = rows.find((r) => r.active)
  return (
    <div className="stack">
      <Chart option={option} height={rows.length * 40 + 40} label="Average error of the best stored model of each kind"
        table={{ columns: ['Model', 'Validation error, kW', 'Test error, kW', 'Status'], rows: rows.map((r) => [algorithm(r.model.algorithm), num(r.validation, 4), num(r.test, 4), r.active ? 'in use' : 'stored, not in use']) }}
        legend={<span className="small soft">Bar: validation year. Upright mark: test year. Shorter is better, in kW.</span>} />
      <p className="small">{active ? <><Prov kind="predicted">{algorithm(active.model.algorithm)}</Prov> is the only one that answers requests. The others are trained and stored, not deployed.</> : 'None of these models is in use.'}</p>
    </div>
  )
}

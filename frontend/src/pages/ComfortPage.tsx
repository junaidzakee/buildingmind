import { useMemo, useState } from 'react'
import { useSearchParams } from 'react-router'
import { useScope } from '@/app/scope'
import { colour } from '@/app/theme'
import { useBuilding, useBuildingState, usePoints, useSeriesByKey, zoneName } from '@/features/buildings/queries'
import { PmvScale } from '@/features/comfort/PmvScale'
import { useComfort, useZoneScore } from '@/features/comfort/queries'
import { Ribbon } from '@/features/comfort/Ribbon'
import { ApiError } from '@/shared/api/errors'
import type { BuildingDetail, Schemas } from '@/shared/api/types'
import { algorithm, degC, list, NONE, num, pct, words } from '@/shared/lib/format'
import type { Sample } from '@/shared/lib/series'
import { DAY, HOUR, STEP, dayClock, iso, shortDayClock, toWall } from '@/shared/lib/time'
import { Block, Empty, PageHead, Problem, Reading, Segments, Status, Tabs, Wait } from '@/shared/ui/blocks'
import { band, Chart, grid, plain, momentLine, timeAxis, tipRows, tooltip, valueAxis } from '@/shared/ui/Chart'
import { Prov } from '@/shared/ui/provenance'

type Point = Schemas['ComfortForecastPoint']

export function ComfortPage() {
  const { building } = useScope()
  const detail = useBuilding(building)
  if (detail.error) return <div className="page"><Problem error={detail.error} retry={() => detail.refetch()} /></div>
  if (!detail.data) return <div className="page"><PageHead title="Comfort" /><Wait height={420} /></div>
  return <Comfort key={building} detail={detail.data} />
}

function Comfort({ detail }: { detail: BuildingDetail }) {
  const { moment, momentIso } = useScope()
  const zone = detail.timezone
  const points = usePoints(detail.id)
  const [params] = useSearchParams()
  const asked = detail.zones.find((z) => z.id === params.get('zone'))?.id
  const [chosen, setChosen] = useState(asked ?? detail.zones[0]?.id)
  const [tab, setTab] = useState<'now' | 'room' | 'numbers'>(asked ? 'room' : 'now')
  const comfort = useComfort(detail.id, detail.zones.map((z) => z.id), momentIso)
  const state = useBuildingState(detail.id, momentIso)

  const presence = useMemo(() => detail.zones.flatMap((z) => {
    const own = points.data?.filter((p) => p.zone_id === z.id) ?? []
    const p = own.find((q) => q.point_type === 'occupancy_count') ?? own.find((q) => q.point_type === 'occupancy_presence')
    return p ? [{ key: z.id, id: p.id, counted: p.point_type === 'occupancy_count' }] : []
  }), [detail.zones, points.data])
  const measured = useSeriesByKey(presence, moment - DAY, moment + STEP, 15)
  const forecastOf = (id: string) => comfort.data?.forecasts.find((f) => f.zone_id === id)?.forecast ?? []
  const names = new Map(detail.zones.map((z) => [z.id, zoneName(z)]))
  const outside = detail.zones.filter((z) => forecastOf(z.id).some((p) => p.horizon_min === 60 && !p.within_limits))
  const noModel = comfort.error instanceof ApiError && (comfort.error.kind === 'missing' || comfort.error.kind === 'not-ready')
  const answer = comfort.data ? (outside.length ? `${list(outside.map((z) => names.get(z.id)!))} will be outside the comfort limits in an hour` : 'Every room stays within its comfort limits for the next hour') : undefined

  const feel = (
    <Block title="How it will feel" note="Predicted mean vote (PMV) in an hour, grey zone is the limit that holds for the room">
            {noModel ? <Empty title="No comfort forecast here">{comfort.error?.message}</Empty> : comfort.data ? (
              <PmvScale rows={detail.zones.map((z) => ({ zone: z.id, name: names.get(z.id)!, points: forecastOf(z.id) }))} />
            ) : comfort.error ? <Problem error={comfort.error} retry={() => comfort.refetch()} /> : <Wait height={150} />}
          </Block>
  )

  return (
    <div className="page">
      <PageHead title="Comfort" answer={answer}><p>{detail.name}, {dayClock(moment, zone)}. White is what the sensors recorded, orange is what the models expect.</p></PageHead>

      <Tabs label="Parts of comfort" value={tab} onChange={setTab} options={[{ value: 'now', label: 'All rooms' }, { value: 'room', label: 'One room' }, { value: 'numbers', label: 'Numbers' }]}>
      {tab === 'now' && <div className="grid">
      <Block title="Who is where" note="Last 24 hours and the chance that somebody is there next. Choose a room to look closer." aside={<div className="row"><Prov kind="measured">{presence.some((p) => p.counted) ? 'People counted' : 'Presence measured'}</Prov><Prov kind="predicted">{presence.some((p) => p.counted) ? 'People expected' : 'Chance of presence'}</Prov></div>}>
        {points.isPending ? <Wait height={180} /> : !presence.length ? (
          <Empty title="Nobody measured occupancy in this building">The record holds only a synthetic schedule, which is not shown as occupancy and is never predicted. Comfort forecasts need measured occupancy too, so only temperatures are available here.</Empty>
        ) : measured.error ? <Problem error={measured.error} retry={measured.refetch} /> : <>
          <Ribbon moment={moment} zone={zone} selected={chosen} onSelect={(z) => { setChosen(z); setTab('room') }}
            rows={detail.zones.map((z) => ({ zone: z.id, name: names.get(z.id)!, measured: measured.data.get(z.id) ?? [], counted: presence.find((p) => p.key === z.id)?.counted ?? false, forecast: forecastOf(z.id) }))} />
          {comfort.error && !noModel ? <Problem error={comfort.error} retry={() => comfort.refetch()} /> : null}
        </>}
      </Block>
      {feel}
      </div>}

      {tab === 'room' && <div className="grid split-8-4">
        <Block title={`Air in ${names.get(chosen ?? '') ?? 'the room'}`} aside={detail.zones.length > 1 && <Segments label="Room" value={chosen ?? ''} onChange={setChosen} options={detail.zones.map((z) => ({ value: z.id, label: /^\d+$/.test(z.code) ? z.code : names.get(z.id)! }))} />}>
          {chosen && <RoomAir key={chosen} zoneId={chosen} building={detail.id} moment={moment} zone={zone} forecast={forecastOf(chosen)} />}
        </Block>
        <div className="grid">
          {chosen && presence.some((p) => p.key === chosen) && <RoomScore zoneId={chosen} name={names.get(chosen)!} moment={moment} next={forecastOf(chosen).find((p) => p.horizon_min === 60)} />}
        </div>
      </div>}

      {tab === 'numbers' && <div className="grid split-8-4">
        <Block title="Rooms in numbers" note="Measured now, predicted in an hour">
          {state.data ? <div className="table-wrap"><table>
            <thead><tr><th>Room</th><th className="n">Now, °C</th><th className="n">In 1 h, °C</th><th className="n">Humidity now</th><th className="n">In 1 h</th><th className="n">PPD</th><th>Comfort in 1 h</th></tr></thead>
            <tbody>{detail.zones.map((z) => {
              const s = state.data.zones.find((q) => q.zone_id === z.id)
              const p = forecastOf(z.id).find((q) => q.horizon_min === 60)
              return <tr key={z.id}><td className="strong">{names.get(z.id)}</td><td className="n">{degC(s?.air_temperature_degc)}</td><td className="n">{degC(p?.air_temperature_degc)}</td>
                <td className="n">{s?.relative_humidity_pct != null ? pct(s.relative_humidity_pct, 0) : NONE}</td><td className="n">{p?.relative_humidity_pct != null ? pct(p.relative_humidity_pct, 0) : NONE}</td><td className="n">{p ? pct(p.ppd, 0) : NONE}</td>
                <td>{p ? <Status tone={p.within_limits ? 'good' : 'serious'}>{words(p.comfort_class)}</Status> : NONE}</td></tr>
            })}</tbody>
          </table></div> : state.error ? <Problem error={state.error} retry={() => state.refetch()} /> : <Wait height={180} />}
        </Block>
        <Advice rows={detail.zones.map((z) => ({ name: names.get(z.id)!, p: forecastOf(z.id).find((q) => q.horizon_min === 60) }))} models={comfort.data ? [comfort.data.occupancy_provenance.model_version, comfort.data.comfort_provenance?.model_version] : []} />
      </div>}
      </Tabs>
    </div>
  )
}

function RoomAir({ zoneId, building, moment, zone, forecast }: { zoneId: string; building: string; moment: number; zone: string; forecast: Point[] }) {
  const points = usePoints(building)
  const keys = useMemo(() => {
    const own = points.data?.filter((p) => p.zone_id === zoneId) ?? []
    return (['zone_air_temperature', 'zone_setpoint', 'indoor_humidity'] as const).flatMap((type) => {
      const p = own.find((q) => q.point_type === type)
      return p ? [{ key: type as string, id: p.id }] : []
    })
  }, [points.data, zoneId])
  const series = useSeriesByKey(keys, moment - DAY, moment + STEP, 15)
  if (points.isPending || series.isPending) return <Wait height={320} />
  if (series.error) return <Problem error={series.error} retry={series.refetch} />
  const humidity = series.data.get('indoor_humidity')
  return (
    <div className="stack">
      <AirChart unit="°C" title="Air temperature" measured={series.data.get('zone_air_temperature') ?? []} setpoint={series.data.get('zone_setpoint')} moment={moment} zone={zone}
        forecast={forecast.map((p) => ({ t: Date.parse(p.target_time), v: p.air_temperature_degc, lower: p.air_temperature_lower_degc ?? null, upper: p.air_temperature_upper_degc ?? null }))}
        allowed={forecast.find((p) => p.horizon_min === 60)?.allowed_range} height={humidity ? 260 : 340} />
      {humidity && <AirChart unit="%" title="Relative humidity" measured={humidity} moment={moment} zone={zone} height={190}
        forecast={forecast.flatMap((p) => (p.relative_humidity_pct === null ? [] : [{ t: Date.parse(p.target_time), v: p.relative_humidity_pct, lower: p.relative_humidity_lower_pct ?? null, upper: p.relative_humidity_upper_pct ?? null }]))} />}
      {forecast.some((p) => p.forecast_method === 'PERSISTENCE') && <p className="small soft">For part of these horizons the last reading is carried forward: no model beat it.</p>}
    </div>
  )
}

type Ahead = { t: number; v: number; lower: number | null; upper: number | null }
function AirChart({ title, unit, measured, setpoint, forecast, allowed, moment, zone, height }: {
  title: string; unit: string; measured: Sample[]; setpoint?: Sample[]; forecast: Ahead[]; allowed?: Schemas['TemperatureRange']; moment: number; zone: string; height: number
}) {
  const past = useMemo(() => measured.filter((p) => p.t <= moment), [measured, moment])
  const option = useMemo(() => {
    const w = (t: number) => toWall(t, zone)
    // The 24-hour point is far away; only the next hour is joined into a line.
    const soon = forecast.filter((p) => p.t <= moment + HOUR)
    const bars = forecast.filter((p) => p.lower !== null && p.upper !== null)
    const by = new Map([...past.map((p) => [w(p.t), p.t] as const), ...forecast.map((p) => [w(p.t), p.t] as const)])
    return {
      useUTC: true, grid, xAxis: timeAxis(), yAxis: valueAxis(unit),
      tooltip: tooltip(plain, { formatter: (rows: { axisValue: number }[]) => {
        const t = by.get(Number(rows[0]?.axisValue))
        if (t === undefined) return ''
        const m = past.find((p) => p.t === t)
        const f = forecast.find((p) => p.t === t)
        const s = setpoint?.find((p) => p.t === t)
        return tipRows(dayClock(t, zone), [
          ...(m ? [{ colour: colour.ink, name: 'Measured', value: `${num(m.v, 1)} ${unit}` }] : []),
          ...(s ? [{ colour: '#7c7c86', name: 'Setpoint', value: `${num(s.v, 1)} ${unit}` }] : []),
          ...(f ? [{ colour: colour.predicted, name: 'Predicted', value: `${num(f.v, 1)} ${unit}` }, ...(f.lower !== null ? [{ colour: colour.predicted, name: 'Interval', value: `${num(f.lower, 1)} to ${num(f.upper, 1)}` }] : [])] : []),
        ])
      } }),
      series: [
        ...(allowed && forecast.length && allowed.t_min_degc != null && allowed.t_max_degc != null ? [band('Comfort range', [{ t: w(moment), lower: allowed.t_min_degc, upper: allowed.t_max_degc }, { t: w(forecast.at(-1)!.t), lower: allowed.t_min_degc, upper: allowed.t_max_degc }], 'rgba(255,255,255,.07)')] : []),
        ...(setpoint ? [{ type: 'line', name: 'Setpoint', step: 'end', showSymbol: false, data: setpoint.filter((p) => p.t <= moment).map((p) => [w(p.t), p.v]), lineStyle: { color: '#7c7c86', width: 1.4 }, itemStyle: { color: '#7c7c86' } }] : []),
        { type: 'line', name: 'Measured', showSymbol: false, data: past.map((p) => [w(p.t), p.v]), lineStyle: { color: colour.ink, width: 2.2 }, itemStyle: { color: colour.ink }, markLine: momentLine(w(moment), plain, !forecast.length) },
        ...bars.map((p) => ({ type: 'line', name: 'Interval', silent: true, showSymbol: false, data: [[w(p.t), p.lower], [w(p.t), p.upper]], lineStyle: { color: colour.predicted, width: 2, opacity: 0.55 }, itemStyle: { color: colour.predicted } })),
        { type: 'line', name: 'Predicted', data: soon.map((p) => [w(p.t), p.v]), symbol: 'none', lineStyle: { color: colour.predicted, width: 2.2, type: [6, 4] }, itemStyle: { color: colour.predicted } },
        { type: 'scatter', name: 'Predicted', symbolSize: 9, data: forecast.map((p) => [w(p.t), p.v]), itemStyle: { color: colour.sheet, borderColor: colour.predicted, borderWidth: 2.4 }, z: 6 },
      ],
    }
  }, [past, setpoint, forecast, allowed, moment, zone, unit])
  return <Chart option={option} height={height} label={`${title}, measured and predicted`}
    table={{ columns: ['Time', `Measured, ${unit}`, `Predicted, ${unit}`], rows: [...past.map((p) => [shortDayClock(p.t, zone), num(p.v, 1), NONE]), ...forecast.map((p) => [shortDayClock(p.t, zone), NONE, num(p.v, 1)])] }}
    legend={<><Prov kind="measured">{title}</Prov>{forecast.length > 0 && <Prov kind="predicted">Expected</Prov>}<span className="small soft">{setpoint ? 'Grey line: setpoint' : ''}{allowed && forecast.length ? '. Grey field: comfortable range' : ''}</span></>} />
}

function RoomScore({ zoneId, name, moment, next }: { zoneId: string; name: string; moment: number; next: Point | undefined }) {
  const score = useZoneScore(zoneId, iso(moment - DAY), iso(moment))
  return (
    <Block title={`${name}, last 24 hours`} note="Worked out from measured temperature and occupancy">
      {score.data ? <dl className="readings">
        <Reading label="Comfort score" value={num(score.data.comfort_score * 100, 0)} unit="of 100" />
        <Reading label="Outside the limits" value={num(score.data.violation_zone_h, 1)} unit="h" note={score.data.assessed_h != null ? `of ${num(score.data.assessed_h, 1)} h with people` : undefined} />
        {next && <Reading label="Expected unhappy" value={next.expected_dissatisfied != null ? num(next.expected_dissatisfied, 1) : pct(next.ppd, 0)} unit={next.expected_dissatisfied != null ? 'people' : undefined} mark={<Prov kind="predicted">in an hour</Prov>} />}
      </dl> : score.error ? <Problem error={score.error} retry={() => score.refetch()} /> : <Wait height={90} />}
    </Block>
  )
}

function Advice({ rows, models }: { rows: { name: string; p: Point | undefined }[]; models: (string | null | undefined)[] }) {
  const known = rows.filter((r): r is { name: string; p: Point } => Boolean(r.p))
  return (
    <Block title="Room to move" note="How far the temperature may go before the comfort or safety limit is reached">
      {known.length ? <ul className="notes">
        {known.map(({ name, p }) => {
          const up = p.allowed_range.room_to_raise_k
          const down = p.allowed_range.room_to_lower_k
          return <li key={name}><b>{name}</b>: {p.allowed_range.position === 'INSIDE' && up != null && down != null ? `can rise ${num(up, 1)} K or fall ${num(down, 1)} K` : `is ${words(p.allowed_range.position).toLowerCase()} the range of ${degC(p.allowed_range.t_min_degc)} to ${degC(p.allowed_range.t_max_degc)} °C`}. <span className="soft">{pct(p.presence_prob * 100, 0)} chance that somebody is there.</span></li>
        })}
        <li className="soft">Models: {models.filter(Boolean).map((m) => algorithm(m!.split('-')[0]!)).join(' for occupancy, ')} for comfort. Clothing, air speed and activity are assumed, not measured.</li>
      </ul> : <p className="soft">Needs a comfort forecast, which this building does not have.</p>}
    </Block>
  )
}

import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import type { BuildingDetail, BuildingState, Zone } from '@/shared/api/types'
import { degC, num } from '@/shared/lib/format'
import { heat, inkOn, layout, storeys, type Room } from './layout'
import { zoneKind, zoneName } from './queries'

export type SimulatedRoom = { temperature: number; delta: number }

type Props = {
  building: BuildingDetail
  state: BuildingState | undefined
  night?: boolean
  roomHeight?: number
  selected?: string | null
  onSelect?: (zone: string) => void
  /** What the twin says instead of the measurement; drawn hatched in plum. */
  simulated?: Map<string, SimulatedRoom>
  /** Rooms an action of the scenario works on. */
  acted?: Set<string>
  plain?: boolean
}

function useWidth() {
  const box = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  useEffect(() => {
    const watch = new ResizeObserver(([entry]) => setWidth(Math.floor(entry!.contentRect.width)))
    if (box.current) watch.observe(box.current)
    return () => watch.disconnect()
  }, [])
  return { box, width }
}

const Person = ({ x, y, c }: { x: number; y: number; c: string }) => (
  <g fill={c}><circle cx={x} cy={y - 25} r="4" /><path d={`M${x - 5} ${y - 19}h10v10h-2.500V${y}h-5V${y - 9}H${x - 5}z`} /></g>
)

function describe(zone: Zone, state: BuildingState | undefined, sim: SimulatedRoom | undefined): string {
  const s = state?.zones.find((z) => z.zone_id === zone.id)
  const parts = [zoneName(zone)]
  if (s?.air_temperature_degc != null) parts.push(`${degC(s.air_temperature_degc)} degrees measured`)
  if (sim) parts.push(`${degC(sim.temperature)} degrees simulated`)
  if (s?.occupancy) parts.push(s.occupancy.presence ? 'occupied' : 'empty')
  return parts.join(', ')
}

/** A cut through the building, drawn from its real rooms and their readings. A schematic: sizes are not surveyed. */
export function Section({ building, state, night = false, roomHeight = 118, selected, onSelect, simulated, acted, plain }: Props) {
  const { box, width } = useWidth()
  const ink = night ? '#e9efec' : '#16211f'
  const soft = night ? '#9fb0ad' : '#5d6b68'
  const plum = night ? '#f07ba8' : '#a8316b'
  const pad = 12
  const top = plain ? 16 : 40
  const inner = Math.max(0, width - pad * 2)
  const { rooms, height } = layout(building.zones, inner, roomHeight)
  const full = top + height + 24
  const pv = state?.building?.pv_power_kw
  const perFloor = Math.max(1, ...storeys(building.zones).map((f) => f.length))
  const narrow = inner / perFloor < 104

  const room = ({ zone, x, y, w, h }: Room) => {
    const s = state?.zones.find((z) => z.zone_id === zone.id)
    const sim = simulated?.get(zone.id)
    const shown = sim?.temperature ?? s?.air_temperature_degc
    const fill = heat(shown, night)
    const text = inkOn(fill)
    // People and valves are measured at the start; in a simulated view they would pass for simulated.
    const valve = sim ? null : s?.valve_position ?? null
    const people = !sim && s?.occupancy?.presence ? Math.min(narrow ? 1 : 4, Math.max(1, Math.round(s.occupancy.count ?? 1))) : 0
    const chosen = selected === zone.id
    const pickable = onSelect
      ? {
          role: 'button', tabIndex: 0, 'aria-pressed': chosen, 'aria-label': describe(zone, state, sim), style: { cursor: 'pointer' },
          onClick: () => onSelect(zone.id),
          onKeyDown: (e: KeyboardEvent) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(zone.id) } },
        }
      : { role: 'img', 'aria-label': describe(zone, state, sim) }
    return (
      <g key={zone.id} transform={`translate(${pad + x} ${top + y})`} {...pickable}>
        <rect width={w} height={h} fill={fill} style={{ transition: 'fill .3s' }} />
        {sim && <rect width={w} height={h} fill={`url(#hatch-${night ? 'n' : 'd'})`} />}
        {!plain && <text x="10" y="21" fill={text} fontSize={narrow ? 11.5 : 13} fontWeight="500">{narrow ? zoneName(zone).replace(/^Room (?=\d{3})/, '') : zoneName(zone)}</text>}
        <text x="10" y={plain ? 28 : narrow ? 46 : 54} fill={text} fontFamily="var(--display)" fontWeight="600" fontSize={plain || narrow ? 18 : 27} style={{ fontStretch: '110%' }}>
          {shown == null ? '–' : num(shown, 1)}{!narrow && !plain && <tspan fontSize="13" dx="3">°C</tspan>}
        </text>
        {!plain && !narrow && (
          <text x="10" y="73" fill={text} fontSize="12.500">
            {sim ? `${sim.delta >= 0 ? '+' : '−'}${num(Math.abs(sim.delta), 2)} K by the scenario` : s?.setpoint_degc != null ? `set to ${degC(s.setpoint_degc)}` : zoneKind(zone)}
          </text>
        )}
        {!(plain && narrow) && Array.from({ length: people }, (_, i) => <Person key={i} x={w - 16 - i * 14} y={h - 7} c={text} />)}
        {!plain && valve !== null && (
          <g>
            <title>{`Heating or cooling valve ${Math.round(valve * 100)}% open`}</title>
            <rect x="10" y={h - 15} width={Math.min(64, w * 0.42)} height="6" fill="none" stroke={text} />
            <rect x="10" y={h - 15} width={Math.min(64, w * 0.42) * Math.min(1, valve)} height="6" fill={text} />
          </g>
        )}
        <rect width={w} height={h} fill="none" stroke={ink} strokeWidth="2" />
        {acted?.has(zone.id) && <rect x="4" y="4" width={w - 8} height={h - 8} fill="none" stroke={plum} strokeWidth="2.500" strokeDasharray="2 4" />}
        {chosen && <rect x="3" y="3" width={w - 6} height={h - 6} fill="none" stroke="#f2c200" strokeWidth="4" />}
      </g>
    )
  }

  return (
    <div ref={box} className="section-drawing">
      {width > 0 && (
        <svg width={width} height={full} role="group" aria-label={`Section of ${building.name}, room temperatures`} fontFamily="var(--body)">
          <defs>
            <pattern id={`hatch-${night ? 'n' : 'd'}`} width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="7" stroke={plum} strokeWidth="1.600" opacity=".55" />
            </pattern>
          </defs>
          <path d={`M${pad - 7} ${top}H${pad + inner + 7}`} stroke={ink} strokeWidth="6" />
          {pv != null && !plain && Array.from({ length: Math.floor(inner / 2 / 34) }, (_, i) => (
            <path key={i} d={`M${pad + inner - 30 - i * 34} ${top - 5}l22 -15`} stroke={pv > 0 ? '#c99f00' : soft} strokeWidth="4" />
          ))}
          {!plain && (
            <text x={pad} y="20" fill={soft} fontSize="13">
              {state?.weather?.outdoor_temperature_degc != null ? `Outside ${degC(state.weather.outdoor_temperature_degc)} °C` : 'Outside temperature not recorded'}
              {pv != null && !narrow ? `, solar panels ${num(pv, 2)} kW` : ''}
            </text>
          )}
          {rooms.map(room)}
          <path d={`M0 ${top + height + 3}H${width}`} stroke={ink} strokeWidth="5" />
          {Array.from({ length: Math.ceil(width / 18) }, (_, i) => <path key={i} d={`M${i * 18} ${top + height + 6}l12 12`} stroke={soft} strokeWidth="1.200" />)}
        </svg>
      )}
    </div>
  )
}

export function HeatScale({ night }: { night?: boolean }) {
  return (
    <span className="row small soft" style={{ gap: 8 }}>
      17 °C
      <span aria-hidden="true" style={{ display: 'inline-flex' }}>
        {[17, 18.5, 20, 21, 22, 23, 24, 25.5, 27].map((t) => <i key={t} style={{ width: 16, height: 10, background: heat(t, night) }} />)}
      </span>
      27 °C
    </span>
  )
}

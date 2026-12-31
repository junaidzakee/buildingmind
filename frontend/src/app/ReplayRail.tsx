import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import Popover from '@mui/material/Popover'
import { create } from 'zustand'
import { useBuildings, useRecord, useSummedSeries } from '@/features/buildings/queries'
import type { Sample } from '@/shared/lib/series'
import { DAY, HOUR, STEP, day, dayClock, fromInput, toInput, toStep, weekday } from '@/shared/lib/time'
import { ClockIcon, DownIcon, LeftIcon, PauseIcon, PlayIcon, RightIcon } from '@/shared/ui/icons'
import { openingMoment, useScope } from './scope'

export const useReplay = create<{ playing: boolean; set: (playing: boolean) => void }>((set) => ({
  playing: false, set: (playing) => set({ playing }),
}))

/** Period of the twin's training record, where scenarios and decision cycles can be run (docs/research/S4, S5). */
export const SCENARIOS = { start: Date.UTC(2019, 6, 1), end: Date.UTC(2021, 6, 1) }
const TICK = 3000
const W = 1000
const H = 34

/** Filled outline of the load; a gap in the record stays a gap. */
function area(data: Sample[], start: number, end: number, big: number): string {
  const known = data.filter((p): p is { t: number; v: number } => p.v !== null && p.t >= start && p.t <= end)
  if (!known.length) return ''
  const top = Math.max(...known.map((p) => p.v))
  const x = (t: number) => (((t - start) / (end - start)) * W).toFixed(1)
  const y = (v: number) => (H - 2 - (Math.max(0, v) / (top || 1)) * (H - 6)).toFixed(1)
  return known.map((p, i) => {
    const before = known[i - 1]
    const after = known[i + 1]
    return (!before || p.t - before.t > big ? `M${x(p.t)} ${H}` : '') + `L${x(p.t)} ${y(p.v)}` + (!after || after.t - p.t > big ? `L${x(p.t)} ${H}Z` : '')
  }).join('')
}

function Track({ data, start, end, moment, label, text, big, onSeek, marks, usable }: {
  data: Sample[]; start: number; end: number; moment: number; label: string; text: string; big: number
  onSeek: (t: number) => void; marks: { t: number; text: string }[]; usable?: { start: number; end: number }
}) {
  const box = useRef<SVGSVGElement>(null)
  const [held, setHeld] = useState<number | null>(null)
  const path = useMemo(() => area(data, start, end, big / 6), [data, start, end, big])
  const shown = held ?? moment
  const x = ((shown - start) / (end - start)) * W

  const read = (e: PointerEvent) => {
    const r = box.current!.getBoundingClientRect()
    return toStep(start + Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * (end - start - STEP))
  }
  const keys = (e: KeyboardEvent) => {
    const step = { ArrowLeft: -STEP, ArrowRight: STEP, ArrowDown: -STEP, ArrowUp: STEP, PageDown: -big, PageUp: big }[e.key]
    if (step === undefined) return
    e.preventDefault()
    onSeek(moment + step)
  }
  const pos = (t: number) => ((t - start) / (end - start)) * W
  return (
    <svg
      ref={box} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="slider" tabIndex={0} aria-label={label}
      aria-valuemin={start} aria-valuemax={end} aria-valuenow={shown} aria-valuetext={text} onKeyDown={keys}
      onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); setHeld(read(e)) }}
      onPointerMove={(e) => { if (held !== null) setHeld(read(e)) }}
      onPointerUp={(e) => { if (held !== null) { onSeek(read(e)); setHeld(null) } }}
      onPointerCancel={() => setHeld(null)}
    >
      <rect width={W} height={H} fill="#1f1f23" />
      {marks.map((m) => <line key={m.t} x1={pos(m.t)} x2={pos(m.t)} y1="0" y2={H} stroke="#2c2c31" vectorEffect="non-scaling-stroke"><title>{m.text}</title></line>)}
      <path d={path} fill="#6b6b74" />
      {usable && <line x1={Math.max(0, pos(usable.start))} x2={Math.min(W, pos(usable.end))} y1={H - 1} y2={H - 1} stroke="#f0843f" strokeWidth="2" vectorEffect="non-scaling-stroke"><title>Scenarios and decisions can be run here</title></line>}
      <line x1={x} x2={x} y1="0" y2={H} stroke="#8b5cf6" strokeWidth="3" vectorEffect="non-scaling-stroke" />
    </svg>
  )
}

/** The moment every page shows: one step back or forward, play, or choose any point of the record. */
export function MomentBar() {
  const { building, moment, go } = useScope()
  const { data: buildings } = useBuildings()
  const zone = buildings?.find((b) => b.id === building)?.timezone ?? 'UTC'
  const record = useRecord(building)
  const { playing, set } = useReplay()
  const [anchor, setAnchor] = useState<HTMLElement | null>(null)

  const start = record.start ?? moment - 3 * DAY
  const end = record.end ?? moment + 4 * DAY
  const week = Math.floor((moment - start) / (7 * DAY))
  const weekStart = start + week * 7 * DAY
  const hourly = useSummedSeries(record.load?.ids ?? [], weekStart, weekStart + 7 * DAY, 60)

  const seek = (t: number) => go({ moment: Math.min(end - STEP, Math.max(start, t)) })
  const seekRef = useRef(seek)
  seekRef.current = seek
  const momentRef = useRef(moment)
  momentRef.current = moment

  useEffect(() => {
    if (!playing) return
    const timer = setInterval(() => {
      if (momentRef.current + STEP >= end) set(false)
      else seekRef.current(momentRef.current + STEP)
    }, TICK)
    return () => clearInterval(timer)
  }, [playing, end, set])

  const years = useMemo(() => {
    const out: { t: number; text: string }[] = []
    for (let y = 2019; y < 2026; y++) for (const m of [0, 6]) {
      const t = Date.UTC(y, m, 1)
      if (t > start && t < end) out.push({ t, text: day(t, zone) })
    }
    return out
  }, [start, end, zone])
  const days = Array.from({ length: 6 }, (_, i) => ({ t: weekStart + (i + 1) * DAY, text: day(weekStart + (i + 1) * DAY, zone) }))
  const now = `${weekday(moment, zone)} ${dayClock(moment, zone)}`

  return (
    <section className="moment-bar" aria-label="Replay of the measured record">
      <button type="button" className="tool" onClick={() => seek(moment - HOUR)} aria-label="Back one hour" title="Back one hour"><LeftIcon /></button>
      <button type="button" className="moment" onClick={(e) => setAnchor(e.currentTarget)} aria-haspopup="dialog" title="Choose another moment"><ClockIcon /><span><span className="sr">Showing </span>{now}</span><DownIcon /></button>
      <button type="button" className="tool" onClick={() => seek(moment + HOUR)} aria-label="Forward one hour" title="Forward one hour"><RightIcon /></button>
      <button type="button" className="tool play" aria-pressed={playing} onClick={() => set(!playing)} aria-label={playing ? 'Pause' : 'Play'} title={playing ? 'Pause' : 'Play the record, 15 minutes every 3 seconds'}>{playing ? <PauseIcon /> : <PlayIcon />}</button>
      <Popover open={Boolean(anchor)} anchorEl={anchor} onClose={() => setAnchor(null)} anchorOrigin={{ vertical: 'bottom', horizontal: 'center' }} transformOrigin={{ vertical: 'top', horizontal: 'center' }}
        slotProps={{ paper: { role: 'dialog', 'aria-label': 'Choose a moment', className: 'moment-panel' } }}>
        <div className="stack">
          <div><h2>Which moment do you want to see?</h2><p className="small soft">The dashboard replays recorded data from {day(start, zone)} to {day(end - STEP, zone)}. Every page follows the moment you choose.</p></div>
          <form key={moment} className="moment-form" onSubmit={(e) => {
            e.preventDefault()
            const t = fromInput(String(new FormData(e.currentTarget).get('at')), zone)
            if (Number.isFinite(t)) { seek(t); setAnchor(null) }
          }}>
            <label className="field"><span>Date and time ({zone.replace('_', ' ')})</span>
              <input name="at" type="datetime-local" step={900} defaultValue={toInput(moment, zone)} min={toInput(start, zone)} max={toInput(end - STEP, zone)} required />
            </label>
            <button className="btn fill" type="submit">Go</button>
          </form>
          <div className="track"><span>This week. Drag the marker.</span>
            <Track data={hourly.data ?? []} start={weekStart} end={weekStart + 7 * DAY} moment={moment} label="Replay moment in this week" text={now} big={DAY} onSeek={seek} marks={days} />
          </div>
          <div className="track"><span>The whole record{building === 'b-robod' ? '' : '. The orange line marks where scenarios and decisions can run'}</span>
            <Track data={record.daily} start={start} end={end} moment={moment} label="Replay moment in the whole record" text={now} big={30 * DAY} onSeek={seek} marks={years} usable={building === 'b-robod' ? undefined : SCENARIOS} />
          </div>
          <div className="row">
            <button type="button" className="btn" onClick={() => seek(moment - DAY)}>One day back</button>
            <button type="button" className="btn" onClick={() => seek(moment + DAY)}>One day on</button>
            <button type="button" className="link" onClick={() => seek(openingMoment(building))}>Back to the start moment</button>
          </div>
        </div>
      </Popover>
    </section>
  )
}

import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import Popover from '@mui/material/Popover'
import { create } from 'zustand'
import { useBuildings, useRecord, useSummedSeries } from '@/features/buildings/queries'
import type { Sample } from '@/shared/lib/series'
import { DAY, HOUR, STEP, day, dayClock, fromInput, toInput, toStep, weekday } from '@/shared/lib/time'
import { useScope } from './scope'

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
      <rect width={W} height={H} fill="#182628" />
      {marks.map((m) => <line key={m.t} x1={pos(m.t)} x2={pos(m.t)} y1="0" y2={H} stroke="#2c3b3c" vectorEffect="non-scaling-stroke"><title>{m.text}</title></line>)}
      <path d={path} fill="#5f7774" />
      {usable && <line x1={Math.max(0, pos(usable.start))} x2={Math.min(W, pos(usable.end))} y1={H - 1} y2={H - 1} stroke="#f2c200" strokeWidth="2" vectorEffect="non-scaling-stroke"><title>Scenarios and decisions can be run here</title></line>}
      <line x1={x} x2={x} y1="0" y2={H} stroke="#f2c200" strokeWidth="3" vectorEffect="non-scaling-stroke" />
    </svg>
  )
}

/** The transport of the whole app: the measured record, and the moment every page shows. */
export function ReplayRail() {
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
    <section className="rail" aria-label="Replay of the measured record">
      <div className="rail-now">
        <div>
          <span className="label">Replaying recorded data</span><br />
          <button type="button" className="moment" onClick={(e) => setAnchor(e.currentTarget)} aria-haspopup="dialog">{now}</button>
        </div>
        <div className="rail-steps">
          <button type="button" className="far" onClick={() => seek(moment - DAY)} aria-label="Back one day">−1 d</button>
          <button type="button" onClick={() => seek(moment - HOUR)} aria-label="Back one hour">−1 h</button>
          <button type="button" className="play" aria-pressed={playing} onClick={() => set(!playing)}>{playing ? 'Pause' : 'Play'}</button>
          <button type="button" onClick={() => seek(moment + HOUR)} aria-label="Forward one hour">+1 h</button>
          <button type="button" className="far" onClick={() => seek(moment + DAY)} aria-label="Forward one day">+1 d</button>
        </div>
      </div>
      <div className="rail-tracks">
        <div className="track record"><span>Record</span>
          <Track data={record.daily} start={start} end={end} moment={moment} label="Replay moment in the whole record" text={now} big={30 * DAY} onSeek={seek} marks={years} usable={building === 'b-robod' ? undefined : SCENARIOS} />
        </div>
        <div className="track"><span>Week</span>
          <Track data={hourly.data ?? []} start={weekStart} end={weekStart + 7 * DAY} moment={moment} label="Replay moment in this week" text={now} big={DAY} onSeek={seek} marks={days} />
        </div>
      </div>
      <Popover open={Boolean(anchor)} anchorEl={anchor} onClose={() => setAnchor(null)} anchorOrigin={{ vertical: 'top', horizontal: 'left' }} transformOrigin={{ vertical: 'bottom', horizontal: 'left' }}>
        <form className="stack" style={{ padding: 18, width: 290 }} onSubmit={(e) => {
          e.preventDefault()
          const t = fromInput(String(new FormData(e.currentTarget).get('at')), zone)
          if (Number.isFinite(t)) { seek(t); setAnchor(null) }
        }}>
          <label className="field"><span>Go to ({zone.replace('_', ' ')} time)</span>
            <input name="at" type="datetime-local" step={900} defaultValue={toInput(moment, zone)} min={toInput(start, zone)} max={toInput(end - STEP, zone)} required autoFocus />
          </label>
          <p className="small soft">The record runs from {day(start, zone)} to {day(end - STEP, zone)}.</p>
          <button className="btn fill" type="submit">Go to this moment</button>
        </form>
      </Popover>
    </section>
  )
}

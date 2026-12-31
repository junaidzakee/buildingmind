import { useEffect, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { create } from 'zustand'
import { api, unwrap } from '@/shared/api/client'
import { config } from '@/shared/config'

export type Activity = { id: string; type: string; time: string; building: string | null; text: string; to: string }

type Envelope = { id: string; type: string; time: string; data: Record<string, unknown> }

type Store = { items: Activity[]; unread: number; add: (a: Activity) => void; read: () => void }
export const useActivity = create<Store>((set) => ({
  items: [], unread: 0,
  add: (a) => set((s) => (s.items.some((i) => i.id === a.id) ? s : { items: [a, ...s.items].slice(0, 60), unread: s.unread + 1 })),
  read: () => set({ unread: 0 }),
}))

const text = (v: unknown) => (typeof v === 'string' ? v : '')
const saving = (v: unknown) => (typeof v === 'number' ? `${v.toFixed(1)}%` : 'an unknown share')

/** Event of the backend to a line for people; events nobody needs to read are left out. */
export function describe(e: Envelope): Activity | null {
  const kind = e.type.replace('ai.buildingmind.', '').replace('.v1', '')
  const building = text(e.data.building_id) || null
  const base = { id: e.id, type: kind, time: e.time, building }
  switch (kind) {
    case 'anomaly.detected':
      return { ...base, text: `Anomaly found, severity ${text(e.data.severity).toLowerCase() || 'unknown'}`, to: '/anomalies' }
    case 'recommendation.created':
      return { ...base, text: `Recommendation, ${saving(e.data.expected_saving_pct)} expected${e.data.requires_approval ? ', waits for approval' : ''}`, to: '/decisions' }
    case 'action.applied':
      return { ...base, text: 'Action applied in simulation', to: '/decisions' }
    case 'outcome.evaluated':
      return { ...base, text: 'Outcome of an action was checked', to: '/decisions' }
    case 'model.activated':
      return { ...base, text: 'A model was activated', to: '/buildings' }
    default:
      return null
  }
}

const TOUCHES: Record<string, string[]> = {
  'anomaly.detected': ['anomalies'], 'recommendation.created': ['cycles', 'recommendations'], 'action.applied': ['cycles', 'recommendations'],
  'outcome.evaluated': ['cycles', 'recommendations'], 'model.activated': ['models'], 'job.updated': ['experiments', 'job'],
}

export type Link = 'connecting' | 'open' | 'lost'

/** Server-sent events: a fresh single-use ticket for every connection, and lists reloaded after a gap. */
export function useEventStream(): Link {
  const client = useQueryClient()
  const add = useActivity((s) => s.add)
  const [link, setLink] = useState<Link>('connecting')

  useEffect(() => {
    let source: EventSource | null = null
    let timer: ReturnType<typeof setTimeout> | undefined
    let stopped = false
    let failures = 0

    const again = () => {
      source?.close()
      if (stopped) return
      setLink('lost')
      failures += 1
      timer = setTimeout(connect, Math.min(30_000, 1500 * 2 ** failures))
    }
    async function connect() {
      try {
        const { ticket } = unwrap(await api.POST('/events/ticket'))
        if (stopped) return
        source = new EventSource(`${config.apiUrl}/events/stream?ticket=${encodeURIComponent(ticket)}`)
        source.onopen = () => {
          setLink('open')
          if (failures) for (const key of ['anomalies', 'cycles', 'recommendations']) void client.invalidateQueries({ queryKey: [key] })
          failures = 0
        }
        source.onmessage = (m) => {
          const event = JSON.parse(m.data as string) as Envelope
          const kind = event.type.replace('ai.buildingmind.', '').replace('.v1', '')
          for (const key of TOUCHES[kind] ?? []) void client.invalidateQueries({ queryKey: [key] })
          const line = describe(event)
          if (line) add(line)
        }
        source.onerror = again
      } catch {
        again()
      }
    }
    void connect()
    return () => {
      stopped = true
      clearTimeout(timer)
      source?.close()
    }
  }, [client, add])
  return link
}

import type { AnomalyEvent } from '@/shared/api/types'

export type Filter = { severities: AnomalyEvent['severity'][]; status: string; type: string; room: string; text: string }

export function filterEvents(events: AnomalyEvent[], f: Filter, room: (id: string) => string): AnomalyEvent[] {
  const text = f.text.trim().toLowerCase()
  return events.filter((e) =>
    f.severities.includes(e.severity) && (!f.status || e.status === f.status) && (!f.type || e.anomaly_type === f.type) &&
    (!f.room || e.zone_id === f.room) && (!text || `${e.explanation.summary} ${e.zone_id ? room(e.zone_id) : ''}`.toLowerCase().includes(text)))
}

/** Score and alarm threshold, as the detector wrote them into the evidence. */
export function scoreOf(e: AnomalyEvent): { value: number; threshold: number | null } | null {
  const found = e.explanation.evidence.find((x) => x.factor === 'anomaly_score')
  if (typeof found?.value !== 'number') return null
  const threshold = /threshold (\d+(?:\.\d+)?)/.exec(found.effect)?.[1]
  return { value: found.value, threshold: threshold ? Number(threshold) : null }
}

/** Shares of the score by input ("34% of the anomaly score; ..."). */
export function evidenceShares(e: AnomalyEvent): { name: string; share: number }[] {
  return e.explanation.evidence.flatMap((x) => {
    const share = /^(\d+(?:\.\d+)?)% of the anomaly score/.exec(x.effect)?.[1]
    return share ? [{ name: x.factor, share: Number(share) }] : []
  }).sort((a, b) => b.share - a.share)
}

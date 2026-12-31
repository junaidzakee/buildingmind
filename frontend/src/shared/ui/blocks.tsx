import type { ReactNode } from 'react'
import { ApiError, explain } from '@/shared/api/errors'
import { NONE } from '@/shared/lib/format'

export function Block({ title, note, aside, children, id }: { title: string; note?: ReactNode; aside?: ReactNode; children: ReactNode; id?: string }) {
  return (
    <section className="block" id={id} aria-label={title}>
      <div className="block-head">
        <div>
          <h2>{title}</h2>
          {note && <p className="block-note">{note}</p>}
        </div>
        {aside}
      </div>
      {children}
    </section>
  )
}

export function PageHead({ title, children }: { title: ReactNode; children?: ReactNode }) {
  return (
    <header className="page-head">
      <h1>{title}</h1>
      {children && <div className="lead">{children}</div>}
    </header>
  )
}

export function Reading({ label, value, unit, mark, note }: { label: string; value: string; unit?: string; mark?: ReactNode; note?: ReactNode }) {
  return (
    <div className="reading">
      <dt>{label}</dt>
      <dd className="figure-value">{value}{unit && value !== NONE && <small>{unit}</small>}</dd>
      {mark && <dd>{mark}</dd>}
      {note && <dd className="small soft">{note}</dd>}
    </div>
  )
}

export function Wait({ height = 120, label = 'Loading' }: { height?: number; label?: string }) {
  return <div className="wait" style={{ height }} role="status"><span className="sr">{label}</span></div>
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="state"><h3>{title}</h3>{children && <div className="small soft">{children}</div>}</div>
}

const TITLES: Partial<Record<ApiError['kind'], string>> = {
  missing: 'This building does not have the data for that',
  'not-ready': 'No model is active for this building',
  forbidden: 'Your role does not allow this',
  invalid: 'The request was refused',
  down: 'This service is not answering',
}

/** A refusal is information, an outage can be tried again. Both say why. */
export function Problem({ error, retry }: { error: unknown; retry?: () => void }) {
  const kind = error instanceof ApiError ? error.kind : 'other'
  const calm = kind === 'missing' || kind === 'not-ready' || kind === 'forbidden'
  return (
    <div className={`state ${calm ? '' : 'error'}`} role={calm ? undefined : 'alert'}>
      <h3>{TITLES[kind] ?? 'That did not work'}</h3>
      <p className="small">{explain(error)}</p>
      {!calm && retry && <div><button className="btn" type="button" onClick={retry}>Try again</button></div>}
    </div>
  )
}

type Query<T> = { data: T | undefined; error: unknown; isPending: boolean; isFetching?: boolean; refetch: () => unknown }

/** Loading, refusal and data of one query. */
export function Load<T>({ query, height, children }: { query: Query<T>; height?: number; children: (data: T) => ReactNode }) {
  if (query.data !== undefined) return <>{children(query.data)}</>
  if (query.error) return <Problem error={query.error} retry={() => query.refetch()} />
  return <Wait height={height} />
}

export function Segments<T extends string | number>({ label, value, options, onChange }: {
  label: string; value: T; options: { value: T; label: string; disabled?: boolean }[]; onChange: (value: T) => void
}) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" aria-pressed={o.value === value} disabled={o.disabled} onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  )
}

export type Tone = 'good' | 'warning' | 'serious' | 'critical' | 'idle' | 'simulated' | 'predicted'
export const Status = ({ tone, children }: { tone: Tone; children: ReactNode }) => <span className={`status ${tone}`}>{children}</span>

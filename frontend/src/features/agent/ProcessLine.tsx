import type { Cycle } from '@/shared/api/types'
import { stages } from './logic'

const SAY = { done: 'done', now: 'in progress', waiting: 'not yet', stopped: 'stopped here', skipped: 'not needed' }

/** Observation to verification, as far as this cycle really got. */
export function ProcessLine({ cycle }: { cycle: Cycle }) {
  return (
    <ol className="process">
      {stages(cycle).map((s) => (
        <li key={s.name} className={s.state}>
          <span className="node" aria-hidden="true" />
          <h3>{s.name}<span className="sr">, {SAY[s.state]}</span></h3>
          <p>{s.text}</p>
        </li>
      ))}
    </ol>
  )
}

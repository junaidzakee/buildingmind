export type Provenance = 'measured' | 'predicted' | 'simulated'

const DASH: Record<Provenance, string | undefined> = { measured: undefined, predicted: '6 3', simulated: '1.5 3' }
const LABEL: Record<Provenance, string> = { measured: 'Measured', predicted: 'Predicted', simulated: 'Simulated' }

/** The mark every value wears: solid white measured, dashed orange predicted, dotted teal simulated. */
export function Prov({ kind, children }: { kind: Provenance; children?: React.ReactNode }) {
  return (
    <span className={`prov ${kind}`}>
      <svg viewBox="0 0 24 10" aria-hidden="true">
        <line x1="0" y1="5" x2="24" y2="5" stroke="currentColor" strokeWidth={kind === 'simulated' ? 3 : 2.2} strokeDasharray={DASH[kind]} />
      </svg>
      {children ?? LABEL[kind]}
    </span>
  )
}

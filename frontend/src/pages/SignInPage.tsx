import { Wait } from '@/shared/ui/blocks'

type Props = { state: 'checking' } | { state: 'ready'; problem?: string | null; action?: string; onSignIn: () => unknown }

/** The door: what this is, and one button. */
export function SignInPage(props: Props) {
  return (
    <div className="door stage">
      <svg className="door-art" viewBox="0 0 800 420" preserveAspectRatio="xMidYMax slice" aria-hidden="true">
        <g fill="none" stroke="#3b4d4e" strokeWidth="2">
          <path d="M0 372h800M90 372V180l130-62 130 62v192M90 246h260M90 310h260M220 180v66M175 246v64M262 246v64M430 372V236h300v136M430 304h300M530 236v68M630 236v68M580 304v68" />
          <path d="M0 382l14 14M40 382l14 14M80 382l14 14M120 382l14 14M160 382l14 14M200 382l14 14M240 382l14 14M280 382l14 14M320 382l14 14M360 382l14 14M400 382l14 14M440 382l14 14M480 382l14 14M520 382l14 14M560 382l14 14M600 382l14 14M640 382l14 14M680 382l14 14M720 382l14 14M760 382l14 14" />
        </g>
        <path d="M0 210c60-10 90-60 150-52s90 70 160 58 70-70 90-62" fill="none" stroke="#e9efec" strokeWidth="3" />
        <path d="M400 154c50 14 80 66 140 60s90-70 150-58 80 40 110 36" fill="none" stroke="#86a6ff" strokeWidth="3" strokeDasharray="12 7" />
        <path d="M400 40v350" stroke="#f2c200" strokeWidth="4" />
      </svg>
      <main className="door-text">
        <h1>BuildingMind</h1>
        <p>Four real buildings, replayed from their measured record: what they used, what the models expected, and what the digital twin says could be done about it.</p>
        {props.state === 'checking' ? <Wait height={44} label="Checking your session" /> : (
          <>
            {props.problem && <p role="alert" className="door-problem">{props.problem}</p>}
            <div><button type="button" className="btn fill" onClick={() => void props.onSignIn()}>{props.action ?? 'Sign in'}</button></div>
          </>
        )}
      </main>
    </div>
  )
}

import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router'
import { SCENARIOS } from '@/app/ReplayRail'
import { openingMoment, useScope } from '@/app/scope'
import { SCORING, weeks } from '@/features/agent/comparisons'
import { actionText, cycleStatus, languageModel, plain, recommendationStatus, risk, tidy } from '@/features/agent/logic'
import { ProcessLine } from '@/features/agent/ProcessLine'
import { isMoving, useCycles, useDecide, useExperiments, usePending, usePolicy, useSavePolicy, useStartCycle } from '@/features/agent/queries'
import { useBuilding, useZoneNames } from '@/features/buildings/queries'
import type { AgentPolicy, Cycle, Recommendation } from '@/shared/api/types'
import { useMe } from '@/shared/auth/AuthGate'
import { count, degC, list, NONE, num, pct, words } from '@/shared/lib/format'
import { MIN, day, dayClock, duration } from '@/shared/lib/time'
import { Block, Empty, Load, PageHead, Reading, Status, Tabs, Wait } from '@/shared/ui/blocks'
import { Confirm } from '@/shared/ui/Confirm'
import { Prov } from '@/shared/ui/provenance'

export function DecisionsPage() {
  const { building } = useScope()
  const [params, setParams] = useSearchParams()
  const detail = useBuilding(building)
  const zone = detail.data?.timezone ?? 'UTC'
  const cycles = useCycles(building)
  const pending = usePending(building)
  const [tab, setTab] = useState<'cycles' | 'compare' | 'rules'>('cycles')
  const [filter, setFilter] = useState({ policy: '', result: '', text: '' })
  const shown = useMemo(() => (cycles.data ?? []).filter((c) =>
    (!filter.policy || c.policy === filter.policy) && (!filter.result || cycleStatus(c).text === filter.result) &&
    (!filter.text || `${c.recommendation?.rationale ?? ''} ${c.no_action_reason ?? ''} ${c.steps.map((s) => s.summary).join(' ')}`.toLowerCase().includes(filter.text.toLowerCase()))), [cycles.data, filter])
  const cycle = cycles.data?.find((c) => c.cycle_id === params.get('cycle')) ?? shown[0]
  const select = (id: string) => setParams((p) => { const n = new URLSearchParams(p); n.set('cycle', id); return n }, { replace: true, preventScrollReset: true })
  const waiting = pending.data?.length ?? 0
  const results = [...new Set(cycles.data?.map((c) => cycleStatus(c).text))]

  return (
    <div className="page">
      <PageHead title="Decisions" answer={pending.data ? (waiting ? `${count(waiting, 'recommendation')} ${waiting === 1 ? 'waits' : 'wait'} for your decision` : 'Nothing is waiting for a decision') : undefined}>
        <p>The agent recommends, a person approves. Approved actions are applied in the simulation only, never in a real building.</p>
      </PageHead>

      {pending.data?.map((r) => <Approval key={r.id} rec={r} cycle={cycles.data?.find((c) => c.cycle_id === r.cycle_id || c.recommendation?.id === r.id)} zone={zone} building={building} />)}

      <Tabs label="Parts of decisions" value={tab} onChange={setTab} options={[{ value: 'cycles', label: 'All decisions' }, { value: 'compare', label: 'Which method saves most?' }, { value: 'rules', label: 'Safety rules' }]}>
      {tab === 'compare' ? <Comparison building={building} /> : tab === 'rules' ? <PolicyPanel key={building} building={building} /> : <div className="grid split-list">
        <div className="grid">
          <StartCycle building={building} zone={zone} onStarted={select} />
          <Block title={cycles.data ? count(shown.length, 'decision cycle') : 'Decision cycles'}>
            <Load query={cycles} height={320}>{(all) => all.length ? (
              <div className="stack">
                <div className="grid split-2" style={{ gap: 10 }}>
                  <label className="field"><span>Decided by</span><select value={filter.policy} onChange={(e) => setFilter({ ...filter, policy: e.target.value })}><option value="">Any</option>{['AGENTIC', 'OPTIMISATION', 'RULE_BASED'].map((p) => <option key={p} value={p}>{words(p)}</option>)}</select></label>
                  <label className="field"><span>Result</span><select value={filter.result} onChange={(e) => setFilter({ ...filter, result: e.target.value })}><option value="">Any</option>{results.map((r) => <option key={r}>{r}</option>)}</select></label>
                </div>
                <label className="field"><span>Search</span><input type="search" value={filter.text} placeholder="setpoint" onChange={(e) => setFilter({ ...filter, text: e.target.value })} /></label>
                {shown.length ? <ul className="event-list" tabIndex={0} aria-label="Decision cycles">{shown.map((c) => {
                  const s = cycleStatus(c)
                  return <li key={c.cycle_id}><button type="button" aria-pressed={c.cycle_id === cycle?.cycle_id} onClick={() => select(c.cycle_id)}>
                    <Status tone={s.tone}>{s.text}</Status><span className="small">{words(c.policy)}{c.recommendation ? `, ${num(c.recommendation.expected_saving_pct, 1)}% expected` : ''}</span>
                    <span className="small soft">About {c.simulation_time ? dayClock(c.simulation_time, zone) : 'an unknown moment'}</span>
                  </button></li>
                })}</ul> : <Empty title="No cycle matches"><button type="button" className="link" onClick={() => setFilter({ policy: '', result: '', text: '' })}>Clear the filters</button></Empty>}
              </div>
            ) : <Empty title="No decision cycle yet">None has been run for this building.</Empty>}</Load>
          </Block>
        </div>
        {cycle ? <CycleSheet key={cycle.cycle_id} cycle={cycle} zone={zone} building={building} /> : cycles.data ? (
          <Block title="How a decision is made"><Empty title="Observation, analysis, recommendation, human approval, execution, verification">Every cycle goes through these six steps and stops where it has to. Start one to follow it here.</Empty></Block>
        ) : <Wait height={480} />}
      </div>}
      </Tabs>
    </div>
  )
}

function Actions({ rec, building }: { rec: Recommendation; building: string }) {
  const name = useZoneNames(building)
  return <ul className="actions">{rec.actions.map((a, i) => <li key={i}><b>{name(a.zone_id)}</b><span>{actionText(a)}</span></li>)}</ul>
}

function Expected({ rec }: { rec: Recommendation }) {
  const s = rec.expected_savings
  return (
    <dl className="readings">
      <Reading label="Expected saving" value={num(rec.expected_saving_pct, 1)} unit="%" mark={<Prov kind="simulated" />} />
      {s && <Reading label="Energy" value={num(s.energy_kwh, 2)} unit="kWh" mark={<Prov kind="simulated" />} />}
      {s?.cost != null && <Reading label="Money" value={num(s.cost, 2)} unit={s.currency ?? ''} note="with assumed efficiency and price" />}
    </dl>
  )
}

/** The minutes a recommendation still waits, by the real clock. */
function useMinutesLeft(until: string | null | undefined): number | null {
  const [now, setNow] = useState(Date.now)
  useEffect(() => { const t = setInterval(() => setNow(Date.now()), 15_000); return () => clearInterval(t) }, [])
  return until ? Math.max(0, Math.ceil((Date.parse(until) - now) / MIN)) : null
}

function Approval({ rec, cycle, zone, building }: { rec: Recommendation; cycle: Cycle | undefined; zone: string; building: string }) {
  const { can } = useMe()
  const name = useZoneNames(building)
  const decide = useDecide()
  const left = useMinutesLeft(rec.expires_at)
  const [ask, setAsk] = useState<'APPROVED' | 'REJECTED' | null>(null)
  const llm = cycle && languageModel(cycle)
  return (
    <section className="approval" aria-label="Recommendation waiting for approval">
      <div className="approval-main">
        <p className="row"><Status tone="warning">Not applied, waits for approval</Status><span className="small">{left === null ? '' : left ? `Expires in ${duration(left)}` : 'Expired'}{cycle?.simulation_time ? `. About ${dayClock(cycle.simulation_time, zone)}` : ''}</span></p>
        <Actions rec={rec} building={building} />
        <p style={{ maxWidth: '70ch' }}>{plain(rec.rationale, name)}</p>
        <p className="small soft">{llm ? `Explained by ${llm}. All numbers come from the models.` : 'Written without a language model.'}</p>
      </div>
      <div className="stack">
        <Expected rec={rec} />
        {cycle && <ul className="stack" style={{ gap: 6 }}>{risk(cycle).map((r) => <li key={r.text}><Status tone={r.tone}>{tidy(r.text)}</Status></li>)}</ul>}
        {can('OPERATOR') ? <div className="row">
          <button type="button" className="btn fill" onClick={() => { decide.reset(); setAsk('APPROVED') }}>Approve</button>
          <button type="button" className="btn" onClick={() => { decide.reset(); setAsk('REJECTED') }}>Reject</button>
        </div> : <p className="small soft">Only an operator can approve or reject.</p>}
      </div>
      {ask && <Confirm open title={ask === 'APPROVED' ? 'Approve this recommendation?' : 'Reject this recommendation?'} action={ask === 'APPROVED' ? 'Approve and apply in simulation' : 'Reject'} note="Note for the record (optional)"
        busy={decide.isPending} error={decide.error} onClose={() => setAsk(null)} onConfirm={(note) => decide.mutate({ id: rec.id, decision: ask, note }, { onSuccess: () => setAsk(null) })}>
        <Actions rec={rec} building={building} />
        <p>{ask === 'APPROVED' ? 'The server checks the safety rules once more. If they allow it, the action is applied in the simulation and checked afterwards. No real equipment is touched.' : 'Nothing will be applied. The recommendation stays on record as rejected by you.'}</p>
      </Confirm>}
    </section>
  )
}

function CycleSheet({ cycle: c, zone, building }: { cycle: Cycle; zone: string; building: string }) {
  const { go } = useScope()
  const name = useZoneNames(building)
  const s = cycleStatus(c)
  const rec = c.recommendation
  const o = c.outcome
  const llm = languageModel(c)
  return (
    <Block title={`${words(c.policy)}, about ${c.simulation_time ? dayClock(c.simulation_time, zone) : 'an unknown moment'}`} note={`${words(c.scope ?? 'HVAC')}. Ran ${c.started_at ? dayClock(c.started_at, zone) : NONE}${c.response_time_ms ? `, took ${num(c.response_time_ms / 1000, 1)} s` : ''}`} aside={<Status tone={s.tone}>{s.text}</Status>}>
      <div className="stack" style={{ gap: 28 }}>
        <ProcessLine cycle={c} />
        {isMoving(c) && <p className="small soft" role="status">This cycle is still working. The page follows it.</p>}
        {c.fallback_reason && <p className="state"><b>The agent fell back to the optimiser.</b><span className="small">{tidy(c.fallback_reason)}</span></p>}
        {rec ? <>
          <div className="grid split-2">
            <div className="stack"><h3>{rec.status === 'APPLIED' || rec.status === 'REVERTED' ? 'Action applied in simulation' : 'Proposed action'}</h3>
              <Actions rec={rec} building={building} />
              <Status tone={recommendationStatus(rec.status).tone}>{recommendationStatus(rec.status).text}</Status>
            </div>
            <div className="stack"><h3>Risk</h3><ul className="stack" style={{ gap: 6 }}>{risk(c).map((r) => <li key={r.text}><Status tone={r.tone}>{tidy(r.text)}</Status></li>)}</ul></div>
          </div>
          <div className="grid split-2">
            <div className="stack"><h3>Expected before</h3><Expected rec={rec} /></div>
            <div className="stack"><h3>Checked after</h3>
              {o ? <dl className="readings">
                <Reading label={o.evaluated_with === 'MEASURED' ? 'Saving, from measured lighting' : 'Saving in the twin'} value={num(o.realised_saving_pct, 1)} unit="%" mark={<Prov kind="simulated">{o.evaluated_with === 'MEASURED' ? 'Estimate' : 'Simulated'}</Prov>} />
                <Reading label="Outside comfort limits" value={num(o.comfort_violation_zone_h, 2)} unit="room-hours" />
                <Reading label="Worth doing" value={o.unnecessary ? 'No' : 'Yes'} />
              </dl> : <p className="soft">{rec.status === 'PENDING' ? 'Nothing to check before a decision is taken.' : rec.status === 'APPLIED' || rec.status === 'REVERTED' ? 'No check is stored for this cycle.' : 'Nothing was applied, so there is nothing to check.'}</p>}
            </div>
          </div>
          <div className="stack"><h3>Reasoning</h3><p style={{ maxWidth: '74ch' }}>{plain(rec.rationale, name)}</p>
            <p className="small soft">{llm ? `Written by ${llm}. It chooses between simulated options and explains them; it does not calculate the numbers.` : 'No language model took part in this decision.'}</p>
            {rec.expected_savings && <details><summary>How energy and money were worked out</summary><p className="small">{rec.expected_savings.basis}</p></details>}
          </div>
        </> : <div className="stack"><h3>Why nothing was recommended</h3><p>{c.no_action_reason ? plain(c.no_action_reason, name) : isMoving(c) ? 'Not decided yet.' : 'The cycle ended without a recommendation.'}</p>{llm && <p className="small soft">Language model: {llm}</p>}</div>}
        <details><summary>Every step ({c.steps.length})</summary>
          <ol className="trace">{c.steps.map((x, i) => (
            <li key={i}><b>{x.node.replaceAll('_', ' ').replace('.', ', ')}</b><span>{plain(x.summary, name)}{x.error && <span className="status critical">{x.error.detail ?? x.error.title}</span>}</span>
              <span className="small soft">{x.llm ? x.llm.model : ''}{x.duration_ms != null ? ` ${num(x.duration_ms / 1000, 1)} s` : ''}</span></li>
          ))}</ol>
        </details>
        {c.simulation_time && <div><button type="button" className="btn" onClick={() => go({ moment: Date.parse(c.simulation_time!) })}>Go to this moment</button></div>}
      </div>
    </Block>
  )
}

const SCOPES: { value: NonNullable<Cycle['scope']>; policies: Cycle['policy'][] }[] = [
  { value: 'HVAC', policies: ['OPTIMISATION', 'AGENTIC', 'RULE_BASED'] },
  { value: 'HVAC_SCHEDULE', policies: ['OPTIMISATION', 'AGENTIC'] },
  { value: 'LIGHTING', policies: ['RULE_BASED', 'AGENTIC'] },
]

function StartCycle({ building, zone, onStarted }: { building: string; zone: string; onStarted: (id: string) => void }) {
  const { can } = useMe()
  const { moment, momentIso, go } = useScope()
  const policyOf = usePolicy(building)
  const start = useStartCycle()
  const rooms = building === 'b-robod'
  const [scope, setScope] = useState<NonNullable<Cycle['scope']>>(rooms ? 'LIGHTING' : 'HVAC')
  const allowed = SCOPES.find((s) => s.value === scope)!.policies
  const [chosen, setPolicy] = useState<Cycle['policy']>('OPTIMISATION')
  const policy = allowed.includes(chosen) ? chosen : allowed[0]!
  const [ask, setAsk] = useState(false)
  const inside = scope === 'LIGHTING' || (moment >= SCENARIOS.start && moment < SCENARIOS.end)
  const stopped = policyOf.data?.kill_switch
  const auto = policyOf.data?.zones.some((z) => z.autonomy_mode === 'AUTO_WITHIN_LIMITS')
  return (
    <Block title="Ask for a decision" note={`About the replay moment, ${dayClock(moment, zone)}`}>
      {!can('OPERATOR') ? <p className="small soft">Operators can start a decision cycle. You can follow the ones below.</p> : (
        <form className="stack" onSubmit={(e) => { e.preventDefault(); start.reset(); setAsk(true) }}>
          <label className="field"><span>What about</span><select value={scope} onChange={(e) => setScope(e.target.value as typeof scope)}>{SCOPES.map((s) => <option key={s.value} value={s.value}>{words(s.value)}</option>)}</select></label>
          <label className="field"><span>Who decides</span><select value={policy} onChange={(e) => setPolicy(e.target.value as Cycle['policy'])}>{allowed.map((p) => <option key={p} value={p}>{words(p)}</option>)}</select></label>
          {!inside && <p className="small">Heating and cooling can only be decided from July 2019 to June 2021. <button type="button" className="link" onClick={() => go({ moment: openingMoment(building) })}>Go to a moment that works</button></p>}
          {stopped && <Status tone="critical">The kill switch is on</Status>}
          <button className="btn fill" type="submit" disabled={!inside || stopped !== false}>Start</button>
        </form>
      )}
      <Confirm open={ask} title="Start a decision cycle?" action="Start the cycle" busy={start.isPending} error={start.error} onClose={() => setAsk(false)}
        onConfirm={() => start.mutate({ building, policy, scope, at: momentIso }, { onSuccess: (r) => { setAsk(false); onStarted(r.cycle_id) } })}>
        <p>{words(policy)}: {words(scope).toLowerCase()}, about {dayClock(moment, zone)}.</p>
        <p>{auto ? 'A room of this building is set to automatic, so a safe action there is applied in the simulation without asking.' : 'If something is worth doing, it will wait for approval. Nothing is applied by starting.'}</p>
        {policy === 'AGENTIC' && <p className="small soft">This sends the readings to the language model set up on the server and uses some of its daily allowance.</p>}
      </Confirm>
    </Block>
  )
}

function Comparison({ building }: { building: string }) {
  const experiments = useExperiments()
  const [key, setKey] = useState('')
  return (
    <Block title="How the three ways of deciding compare" note="Whole weeks replayed in the digital twin. Simulated savings, not measured ones.">
      <Load query={experiments} height={260}>{(all) => {
        const found = weeks(all, building)
        const w = found.find((x) => x.key === key) ?? found.find((x) => x.metrics.some((m) => m.policy === 'AGENTIC')) ?? found[0]
        if (!w) return <Empty title="No comparison for this building">None has been run with the present scoring.</Empty>
        const top = Math.max(...w.metrics.map((m) => m.energy_savings_pct), 1)
        const last = (iso: string) => day(Date.parse(iso) - 1, 'UTC')
        const missing = (['RULE_BASED', 'OPTIMISATION', 'AGENTIC'] as const).filter((p) => !w.metrics.some((m) => m.policy === p))
        return (
          <div className="stack">
            <label className="field" style={{ maxWidth: 320 }}><span>Week</span><select value={w.key} onChange={(e) => setKey(e.target.value)}>{found.map((x) => <option key={x.key} value={x.key}>{day(x.start, 'UTC')} to {last(x.end)}{x.metrics.some((m) => m.policy === 'AGENTIC') ? ', with the AI agent' : ''}</option>)}</select></label>
            <div className="table-wrap"><table className="compare">
              <thead><tr><th>Decided by</th><th>Energy saved</th><th className="n">Money saved</th><th className="n">Added discomfort, room-hours</th><th className="n">Right decisions</th></tr></thead>
              <tbody>{w.metrics.map((m) => <tr key={m.policy}>
                <td><b>{words(m.policy)}</b>{m.llm_model && <span className="small soft"><br />{m.llm_model}</span>}</td>
                <td><span className="saved"><i style={{ width: `${Math.max(0, m.energy_savings_pct / top) * 100}%` }} /><b>{pct(m.energy_savings_pct, 1)}</b></span></td>
                <td className="n">{m.cost_savings != null ? `${num(m.cost_savings, 2)} ${w.result.currency ?? ''}` : 'not worked out'}</td><td className="n">{num(m.added_comfort_violation_zone_h, 1)}</td><td className="n">{pct(m.decision_accuracy_pct, 0)}</td>
              </tr>)}</tbody>
            </table></div>
            {missing.length > 0 && <p className="small soft">{list(missing.map(words))} {missing.length === 1 ? 'was' : 'were'} not run for this week.</p>}
            <details><summary>How it was scored</summary><ul className="notes"><li>{w.result.days_used ?? NONE} days used, scoring version {SCORING}.</li>{w.result.cost_basis && <li>{w.result.cost_basis}</li>}{w.result.notes?.map((n) => <li key={n}>{n}</li>)}</ul></details>
          </div>
        )
      }}</Load>
    </Block>
  )
}

const MODES = ['OFF', 'RECOMMEND', 'AUTO_WITHIN_LIMITS'] as const

function PolicyPanel({ building }: { building: string }) {
  const { can } = useMe()
  const policy = usePolicy(building)
  const save = useSavePolicy()
  const name = useZoneNames(building)
  const [next, setNext] = useState<{ policy: AgentPolicy; title: string; text: string; danger: boolean } | null>(null)
  const ask = (p: AgentPolicy, title: string, text: string, danger = false) => { save.reset(); setNext({ policy: p, title, text, danger }) }
  return (
    <Block title="Rules the agent must keep" note="Checked by the server before any action, whoever approved it">
      <Load query={policy} height={260}>{(p) => (
        <div className="stack">
          <div className="row between">
            <Status tone={p.kill_switch ? 'critical' : 'good'}>{p.kill_switch ? 'Kill switch on: no cycle can start' : 'Kill switch off'}</Status>
            {can('ADMIN') && <button type="button" className="btn" onClick={() => p.kill_switch
              ? ask({ ...p, kill_switch: false }, 'Release the kill switch?', 'Decision cycles can start again and approved actions can be applied in the simulation.', true)
              : ask({ ...p, kill_switch: true }, 'Stop all decisions?', 'No new cycle can start and nothing more is applied in this building until an administrator releases it.', true)}>{p.kill_switch ? 'Release' : 'Stop all decisions'}</button>}
          </div>
          <div className="table-wrap"><table><thead><tr><th>Room</th><th>Mode</th><th className="n">Never outside, °C</th></tr></thead>
            <tbody>{p.zones.map((z) => <tr key={z.zone_id}><td>{name(z.zone_id)}</td>
              <td>{can('OPERATOR') ? <label className="field"><span className="sr">Mode of {name(z.zone_id)}</span><select value={z.autonomy_mode} onChange={(e) => {
                const mode = e.target.value as (typeof MODES)[number]
                ask({ ...p, zones: p.zones.map((q) => (q.zone_id === z.zone_id ? { ...q, autonomy_mode: mode } : q)) }, `${name(z.zone_id)}: ${words(mode).toLowerCase()}?`,
                  mode === 'AUTO_WITHIN_LIMITS' ? 'Actions within the limits will be applied in the simulation without asking a person first.' : mode === 'OFF' ? 'The agent will no longer act in this room.' : 'Every action in this room will wait for a person.', mode === 'AUTO_WITHIN_LIMITS')
              }}>{MODES.map((m) => <option key={m} value={m}>{words(m)}</option>)}</select></label> : words(z.autonomy_mode)}</td>
              <td className="n">{degC(z.hard_t_min_degc)} to {degC(z.hard_t_max_degc)}</td></tr>)}</tbody></table></div>
          <ul className="notes">
            {p.max_concurrent_actions != null && <li>At most {count(p.max_concurrent_actions, 'action')} at the same time.</li>}
            {p.recommendation_ttl_min != null && <li>A recommendation expires after {duration(p.recommendation_ttl_min)} without an answer.</li>}
            {p.unnecessary_action_threshold_pct != null && <li>An expected saving below {pct(p.unnecessary_action_threshold_pct, 0)} is not worth an action.</li>}
            <li>Allowed: {[...new Set(p.zones.flatMap((z) => z.allowed_actions ?? []))].filter((a) => a !== 'NO_ACTION').map((a) => words(a).toLowerCase()).join(', ')}.</li>
          </ul>
        </div>
      )}</Load>
      {next && <Confirm open title={next.title} action="Change the rule" danger={next.danger} busy={save.isPending} error={save.error} onClose={() => setNext(null)} onConfirm={() => save.mutate(next.policy, { onSuccess: () => setNext(null) })}><p>{next.text}</p></Confirm>}
    </Block>
  )
}

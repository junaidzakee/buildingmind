# S5: agentic AI and energy optimisation

Research title: *Agentic AI-Based Autonomous Energy Optimization for Smart Buildings*.

Question: can an agentic AI observe building conditions, reason with prediction and simulation tools, select
energy-saving actions and evaluate their expected impact while satisfying comfort constraints?

Interfaces: `contracts/openapi/optimization.v1.yaml`, `agentic-ai.v1.yaml`, `backend-internal.v1.yaml`, `backend.v1.yaml`.
Architecture: `docs/architecture/ARCHITECTURE.md` section 6.

## 1. From the specification to the code

| Specification | Where |
| --- | --- |
| Energy Agent | node `reason.energy`: measured load against S1's forecast of it, and S1's forecast ahead |
| Occupancy Agent | node `reason.occupancy`: S2's occupancy now and ahead, S2's comfort limits |
| Anomaly Agent | node `reason.anomaly`: S3's open anomalies |
| Digital Twin Agent | nodes `observe` and `simulate`: S4's building state and what-if batches |
| Decision/Optimisation Agent | `triage`, `plan`, `validate_comfort`, `optimise`, `decide`, `explain`, `guard`, `act`, `evaluate` |
| min J = αE + βC + γD, Tmin <= T <= Tmax | `ml-services/optimization` |
| Genetic algorithm | `DIFFERENTIAL_EVOLUTION` (evolutionary: population, mutation, crossover, selection) |
| Particle swarm | `PSO` |
| Linear / mixed-integer optimisation | `MILP` on a linearised twin, solved with HiGHS (SciPy) |
| DQN, PPO | `optimization.rl`, an investigation; not used by live decisions |
| Baseline 1, baseline 2, proposed | policies `RULE_BASED`, `OPTIMISATION`, `AGENTIC` |

## 2. What limits any result here (known before the first run)

1. **Everything is simulated.** No building was controlled. A saving is a difference between two runs of the digital twin,
   never a measured saving.
2. **The twin understates how fast a room reacts** (S4 research doc 13.22): in a simulated reference building two hours
   without HVAC cooled the rooms by 0.39 K, the twin said 0.08 K. Probing the twin before writing these rules showed what
   that means for optimisation: one hour without HVAC lowers the energy of a 4-hour window by about a quarter in every
   season, with a temperature change of 0.02 to 0.05 K. In the twin, less HVAC is almost free. An optimiser will therefore
   use the largest reduction it is allowed. Two rules follow: temperature changes are multiplied by a **safety factor of
   5** (0.39 / 0.08) before any limit or deviation is judged, and `HVAC_REDUCE` never goes below 0.5 by default.
3. Scenarios can only start in July 2019 to June 2021, the period the twin was fitted on.
4. Every policy sees the measured weather of the hours ahead, because the twin replays it. This helps all policies equally.
5. DFAB has no occupancy measurement; only a synthetic schedule exists. SolAce has measured presence, not counts.

## 3. Definitions (fixed on 2026-12-30, before any comparison was run)

**Decision.** At time t: which zones to act on for the next 60 minutes. The twin simulates 4 hours from t, so three hours
after the action are included.

**Objective**, for one candidate, each part between 0 and 1:

- E = energy with the actions / energy without, limited to 0..1.
- C = zone-hours outside S2's PMV limits (within ±0.5 while occupied or possibly occupied) / simulated zone-hours.
- D = deviation from the desired conditions: the mean over the acted zones of the largest change of temperature the
  actions cause x 5 / 2 K, limited to 0..1. The desired conditions are those the building's own control delivers.

Default weights: α 0.6, β 0.3, γ 0.1.

**Feasible**: no added comfort violation; the start, weather and actions lie in the twin's training range; and with the
temperature change x 5 every acted zone stays within S2's band and within the hard limits. Where a zone is outside a limit
already without the action, the action may not take it further out by more than 0.1 K.

**Act** only if the expected saving is at least 2% (the building's `unnecessary_action_threshold_pct`).

**Policies**

- `RULE_BASED`: if a zone's occupancy is below 5, `HVAC_REDUCE` to 0.5 for 60 minutes. Presence "nobody" is 0 people. Someone
  present without a count is not known to be fewer than 5, so the rule does not fire. DFAB uses the synthetic schedule, and
  the result says so. No simulation, comfort check or saving threshold decides; that is what makes it the baseline.
- `OPTIMISATION`: the optimiser over all zones and allowed actions, then the 2% rule and the safety guard. No findings, no LLM.
- `AGENTIC`: the full graph of ARCHITECTURE section 6.

The safety guard (kill switch, action catalogue, hard temperature limits, training range of the twin) has the last word
for all three. All three have the same action catalogue: `HVAC_REDUCE`, 0.5 to 1 in steps of 0.1 for SolAce (2 zones) and of 0.5 for DFAB
(7 zones, so that all 128 combinations can be checked).

**Comparison.** Buildings SolAce and DFAB; four weeks, one per season, chosen as the first Monday-to-Sunday weeks from
the middle of a season in which both buildings have complete measurements: 2020-08-17, 2020-11-23, 2021-02-08 and
2021-05-10. One decision per hour from 00:00 to 20:00 UTC. All actions of a day are then simulated together over the whole
24 hours: that run gives the energy, peak and comfort of the policy, so energy made up later in the day counts.
At a decision the agent sees the measured state, not the effect of its own earlier actions; that effect appears only in
the 24-hour run.

| Metric | Definition |
| --- | --- |
| Energy, saving % | sum over the days; against the same days without actions |
| Comfort violations | zone-hours outside the limits (baseline given beside it) |
| Peak demand | highest modelled HVAC power of any day |
| Unnecessary actions | actions whose own effect on the day's energy (day with minus day without this action) is below 2% of the energy of its 4-hour window |
| Decision accuracy | share of decisions whose J is within α x 2% of the best of an exhaustive search; an infeasible action is wrong |
| Response time | wall-clock time from the start of a cycle to its decision |

The agentic row is filled only by runs with real Claude calls. Runs without a key are not reported as agentic.

**DQN and PPO.** One decision is one episode; the reward is -J, and -1 for an infeasible action. SolAce, 9 actions
(three levels per zone). Trained on decision times of July 2019 to June 2020, compared on the four weeks above with
exhaustive search, always 0.5, never acting and the rule. Five seeds, mean and range reported.

**Details fixed on the same day, also before the first comparison run**

- An *action* is one decision, whichever zones it covers. Unnecessary actions are counted per decision.
- The exhaustive reference uses the same steps as the optimiser: 0.1 for two zones, 0.5 for seven.
- `AGENTIC` looks for an action (triage) when the HVAC runs and at least one holds: an open anomaly, load above the upper
  bound of S1's forecast, a zone S2 expects to be empty within the hour, or, where S2 has no prediction, a zone that is not
  known to be occupied. Otherwise the cycle ends without an action and without a call to Claude.
- If no candidate keeps comfort, no policy but the rule acts.
- In DFAB the rule fires when the synthetic count of the building is below 5.
- The realised saving of an action is the energy it saves over the whole day, as a share of its 4-hour window's energy.
- S2 is asked as of 15 minutes before the decision, the newest measurement a live system would have.
- Text for the operator (`explain`) is not written in experiment runs. It comes after the decision and cannot change it.
- S3's stored anomalies for these buildings begin in 2022, so in the four weeks the Anomaly Agent finds none. The agentic
  row therefore does not show what anomalies add.
- An experiment fails, and reports nothing, if a module is unavailable or if more than 5% of the agentic decisions fell back
  to the optimiser because Claude could not be used.

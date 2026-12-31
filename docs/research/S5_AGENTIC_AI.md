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

The agentic row is filled only by runs with real calls to a language model. Runs without a key are not reported as agentic.

**DQN and PPO.** One decision is one episode; the reward is -J, and -1 for an infeasible action. SolAce, 9 actions
(three levels per zone). Trained on decision times of July 2019 to June 2020, compared on the four weeks above with
exhaustive search, always 0.5, never acting and the rule. Five seeds, mean and range reported.

**Details fixed on the same day, also before the first comparison run**

- An *action* is one decision, whichever zones it covers. Unnecessary actions are counted per decision.
- The exhaustive reference uses the same steps as the optimiser: 0.1 for two zones, 0.5 for seven.
- `AGENTIC` looks for an action (triage) when the HVAC runs and at least one holds: an open anomaly, load above the upper
  bound of S1's forecast, a zone S2 expects to be empty within the hour, or, where S2 has no prediction, a zone that is not
  known to be occupied. Otherwise the cycle ends without an action and without a call to the language model.
- If no candidate keeps comfort, no policy but the rule acts.
- In DFAB the rule fires when the synthetic count of the building is below 5.
- The realised saving of an action is the energy it saves over the whole day, as a share of its 4-hour window's energy.
- S2 is asked as of 15 minutes before the decision, the newest measurement a live system would have.
- Text for the operator (`explain`) is not written in experiment runs. It comes after the decision and cannot change it.
- S3's stored anomalies for these buildings begin in 2022, so in the four weeks the Anomaly Agent finds none. The agentic
  row therefore does not show what anomalies add.
- An experiment fails, and reports nothing, if a module is unavailable or if more than 5% of the agentic decisions fell back
  to the optimiser because the language model could not be used.

**Changed after the first run**

- The two runs of the week of 2021-05-10 stopped with an error and gave no result: contrary to what is said above, that week
  is not complete. At 10:00 and 12:00 UTC on 2021-05-14 the twin has too little measured history to start, in both buildings.
  The runner checked only the start of each day. It now checks every decision time before any policy runs, and leaves the
  whole day out for all policies (`days_skipped`). Both runs were repeated. The other six runs had no such time, so their
  results stand. No result of that week had been seen.

**Changed before any agentic run**

- The agent can use Gemini as well as Claude (2026-12-30), because a free key is available for Gemini. Prompts, answer schema and
  checks are the same. An agentic result is a result of the model that gave it, so `llm_model` is stored with it and is named
  wherever the result is shown; results of two models are never added up.
- At a per-minute limit the Gemini calls wait and repeat, and this waiting is part of the measured response time.

## 3b. Cost, schedules and lighting (2026-12-31; rules written before any result, two later changes are marked)

These add to the comparison of section 4 and change nothing in it: its catalogue stays `HVAC_REDUCE` for one hour.

**Cost.** Cost = heat / COP x price. The twin's energy is heat (section 2), so electricity needs an assumed coefficient of
performance: **3.0** (`BM_HVAC_COP`), a common value for a heat pump, not measured in these buildings. Price: ElCom's for the
building and year, category **H4-standard** (`BM_TARIFF_CATEGORY`; a household of 4,500 kWh a year); the buildings' real contract
is not known. Every cost is shown with this basis. Without a stored price there is no cost. ROBOD has none, so none is invented.

**Schedule** (`scope: HVAC_SCHEDULE`). An operating schedule for the 24 hours from the decision: 4-hour blocks per zone, in each of
which heating and cooling stay as they are or are kept at 50 to 75%. One simulation covers the whole day; the comfort, temperature
and training-range rules of section 3 apply to it, with the band of a full room (20 to 26 degC) for every zone and hour, because nobody knows a day ahead who will be
there. (The first version used the band of the start. At midnight that is the band of an empty room, 16 to 30 degC, which also passed
schedules for hours in which somebody was there. Found and corrected on development days, before any test day.) Solver: `MILP`, which
now builds the plan block by block when every combined answer was infeasible (also changed on development days). `SCHEDULE_SHIFT` (moving a
timetable by minutes) stays unsupported: DFAB's setpoints change at irregular hours, so there is no timetable to move, and SolAce's twin
cannot simulate setpoints. Outcome of a replayed day: simulated again with only the hours in which heating or cooling was measured
as running in the zone (as in scoring 2).

**Lighting** (`scope: LIGHTING`, `LIGHTING_OFF`). Only where lighting power and occupancy are measured: ROBOD. Nothing is simulated.
At a decision a room's lights go off for the next hour if nobody was measured in it in the last complete 15 minutes and its lights
used more than 0.01 kW then. `RULE_BASED` stops there; `AGENTIC` also asks the occupancy model and leaves the room alone unless the
probability of anyone being there in the next hour is below 50%. If somebody enters, the lights come back and nothing more is
saved; that 15-minute step counts as 0.25 zone-hours in the dark. Expected saving: the lighting power of that step for an hour.
Realised saving: the measured lighting energy of the steps before anyone entered. Evaluated on ROBOD's validation days only
(2021-09-27 to 10-01 and 10-25 to 11-17), one decision per hour. The occupancy models were chosen on these days, so the result of
`AGENTIC` is slightly favourable to it. The test period and the reserved week from 2021-12-20 are not used.

## 4. Results

### 4.1 The three policies (2026-12-30, simulated)

27 days for each building: four weeks without 2021-05-14, 567 decisions per policy. Repeat the table with
`python3 tests/e2e/compare-policies.py table`; the runs are jobs of type `agentic-ai.experiment`. These are the results of scoring 2,
which counts an action only where heating or cooling was measured as running (rule and reason below).

| Building | Policy | HVAC energy, kWh | Saving | Added comfort violation, zone-h | Peak, kW | Actions | Unnecessary | Decision accuracy | Response, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SolAce | no action | 777.3 | | (88.5 already there) | 3.51 | | | | |
| SolAce | `RULE_BASED` | 585.5 | 24.7% | 4.50 | 3.51 | 460 | 109 | 84.3% | 0.79 |
| SolAce | `OPTIMISATION` | 553.0 | 28.9% | 4.50 | 3.51 | 473 | 93 | 100% | 2.26 |
| SolAce | `AGENTIC` | February week only, see below | | | | | | | |
| DFAB | no action | 1378.7 | | (1461.75 already there) | 7.25 | | | | |
| DFAB | `RULE_BASED` | 1088.2 | 21.1% | 71.25 | 7.25 | 409 | 81 | 75.8% | 2.07 |
| DFAB | `OPTIMISATION` | 1036.9 | 24.8% | 75.75 | 7.25 | 487 | 78 | 99.5% | 13.38 |
| DFAB | `AGENTIC` | not run | | | | | | | |

Saving per week, rule / optimiser:

| Building | 2020-08-17 | 2020-11-23 | 2021-02-08 | 2021-05-10 |
| --- | --- | --- | --- | --- |
| SolAce | 38.9 / 41.1% | 35.8 / 41.6% | 11.5 / 14.9% | 16.7 / 23.1% |
| DFAB | 35.0 / 37.4% | 26.7 / 30.8% | 7.9 / 11.8% | 25.6 / 33.5% |

The first scoring, which also credited actions while heating and cooling were off, gave (rule / optimiser) 26.7 / 30.9% in SolAce
and 24.1 / 29.7% in DFAB; per week 38.9 / 41.1, 37.3 / 43.1, 13.5 / 17.1 and 35.6 / 41.5% in SolAce and 35.7 / 38.3, 32.4 / 37.7,
9.9 / 17.4 and 36.0 / 42.9% in DFAB. These numbers are replaced and should not be quoted as results.

What this shows, and what it does not:

- In the twin the optimiser saves more than the rule in all eight weeks, by 2 to 8 percentage points. It does so partly by
  acting more often, and in DFAB it adds slightly more comfort violation than the rule.
- **The size of the savings is not to be believed for a real building.** Section 2, item 2: in the twin less HVAC is almost
  free. The comparison between policies says more than the percentages.
- Added comfort violation is not zero although each single decision had to add none: hourly reductions add up over a day, and
  a decision does not see its predecessors' effect. Most of it is in DFAB.
- The optimiser's accuracy of about 100% says that it finds the optimum of the twin it is judged with. It does not say that the
  decisions are right in a building.
- The highest peak is unchanged in both buildings, because no policy lowered it in the February week, which has the highest
  demand. In DFAB the peak of the August and November weeks rose (3.26 to 3.28 kW, 3.40 to 3.67 kW, optimiser).
- Many actions are unnecessary, most of them in the May week (SolAce 83 of the optimiser's 109, DFAB 66 of 110): rule and
  optimiser act although little or no heating or cooling runs. The optimiser compares percentages, and a few percent of almost
  nothing passes its 2% threshold. Actions with nothing running at all: rule 104 and optimiser 91 in SolAce, 59 and 55 in DFAB.
- The saving expected at a decision (4 hours) and the action's own effect over the day still differ in SolAce's February week (mean
  error 26 to 35 percentage points; 69 to 74 with the first scoring). In the other weeks it is at most 7.
- Without actions the 24-hour run is not the meter either. Its energy against hourly meter readings (absolute values): SolAce 126 / 132,
  274 / 238, 352 / 197 and 25 / 20 kWh, DFAB 361 / 312, 389 / 446, 570 / 473 and 59 / 48 kWh for the four weeks. SolAce in February
  is far too high, so its result is the least reliable.
- Response times were measured with four days running at once on one laptop and one twin, so they are upper values.
- `AGENTIC` has one week with scoring 2 and the present agent (next table), so it has no row over 27 days. The first agentic day and
  the first agentic week further below used the first scoring and the agent before its change; do not compare them with these tables.

**Agentic week with the present agent (2026-12-31, simulated, scoring 2).** SolAce, 2021-02-08 to 02-15, all seven days; Gemini
`gemini-3.5-flash-lite` on the free tier; 147 decisions, 1 of them fell back to the optimiser (service overloaded). Experiment
`ea810490`; the rule and the optimiser are their runs of 2026-12-30 on the same week (`831700ff`).

| Policy | HVAC energy, kWh | Saving | Added comfort violation, zone-h | Actions | Unnecessary | Decision accuracy | Response, s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no action | 352.3 | | | | | | |
| `RULE_BASED` | 311.9 | 11.5% | 1.25 | 66 | 6 | 83.7% | 0.68 |
| `OPTIMISATION` | 299.6 | 14.9% | 1.25 | 75 | 6 | 100% | 2.22 |
| `AGENTIC` | 301.8 | 14.3% | 1.25 | 67 | 1 | 94.6% | 10.24 |

The agent saves more than the rule and 2.1 kWh less than the optimiser, with the same added comfort violation. It acts less often and
almost never without need (1 action against 6). This is close to the optimiser by design, because the optimiser makes nearly all
energy choices of the agent in a comparison ("the optimiser searches every zone" below); it is no evidence that the language model
saves energy. It is one week, one building and one run, in the week in which the twin is furthest from the meter.
An earlier attempt on the same day gave no result: Google could not be reached in the first 40 seconds, so 21 of 147 decisions
fell back and the experiment failed by the rule of section 3. It was repeated without any change.

**First agentic day (2026-12-30, simulated, first scoring).** SolAce, 2020-08-17, the first day of the first week; Gemini `gemini-3.5-flash-lite`
on the free tier; 21 decisions, none of them fell back to the optimiser.

| Policy | HVAC energy, kWh | Saving | Added comfort violation, zone-h | Actions | Decision accuracy | Response, s |
| --- | --- | --- | --- | --- | --- | --- |
| no action | 17.3 | | | | | |
| `RULE_BASED` | 9.5 | 45.0% | 0 | 21 | 100% | 0.36 |
| `OPTIMISATION` | 9.5 | 45.0% | 0 | 21 | 100% | 1.00 |
| `AGENTIC` | 9.5 | 45.0% | 0 | 21 | 100% | 13.11 |

All three acted at every hour and reached the same result, so this day cannot tell them apart; it shows only that the agent works
with a real language model and is slower. The first live decision showed two things to watch: `gemini-3.8-flash` and
`gemini-3.6-flash` were overloaded (HTTP 503 or no answer), and the model once called two empty rooms occupied in its assessment.
Such a sentence changes no number, because the twin and the optimiser use the measured data.

**First agentic week (2026-12-30, simulated, first scoring).** SolAce, 2021-02-08 to 02-15, all seven days; the same model; 147 decisions, 2 of
them fell back to the optimiser. This week was chosen before any agentic result of it was seen, because the policies can differ
there: acting is not always best. The rows of the rule and the optimiser are their earlier runs on the same week.

| Policy | HVAC energy, kWh | Saving | Added comfort violation, zone-h | Actions | Decision accuracy | Response, s |
| --- | --- | --- | --- | --- | --- | --- |
| no action | 352.3 | | | | | |
| `RULE_BASED` | 304.6 | 13.5% | 1.25 | 66 | 83.7% | 0.83 |
| `OPTIMISATION` | 292.1 | 17.1% | 1.25 | 75 | 100% | 2.60 |
| `AGENTIC` | 310.9 | 11.7% | 1.00 | 56 | 82.3% | 13.96 |

**The agent did worse than the optimiser and the rule in energy.** It added slightly less comfort violation and is the slowest. To
find the reason, the week was repeated once with the agent's workflow but the optimiser as planner (no language model; a diagnosis,
not stored as a result): 300.4 kWh, 14.7%, 67 actions. So the gap to the optimiser of 18.8 kWh has two parts:

- 8.3 kWh from the triage step. It stops when heating and cooling are off at the moment of the decision (35 of 147 decisions).
  **This part is not a real loss; see "Heating that is already off" below.**
- 10.5 kWh from planning with the language model. The optimiser then varies only the zones and action types that the model named,
  so a poor proposal limits it. Which proposals cost most is not known, since an experiment does not store them.

One week, one building and one run of a small model; answers of a language model vary between runs.

**Heating that is already off (found 2026-12-30, after the first agentic week).** The 24-hour run that scores every policy starts at
midnight, and in it the twin can have heating on at hours when it was measured as off. An action at such an hour is then credited
with energy that was not in use at that moment. In the February week heating and cooling were off at 35 of the 147 decision times. Reducing both
zones to 0.5 for an hour at each of them saves 0.34 kWh in total when the twin starts from the measured state of that hour, but the
24-hour run credits 38.9 kWh (each hour alone, so the sum counts some energy more than once). This favours a policy that acts
at such hours. It is a likely reason for the large difference between expected saving and own effect in that week, and it means that:

- the first scoring gave savings that were too high for all policies, in seven of the eight weeks (all but SolAce in August);
- the agent is right to do nothing at those hours, although the score counts it as a loss;
- a triage that also looks at the next 4 hours was tried and taken out again: it scored more only through this effect.

**Scoring 2, written down on 2026-12-30 before anything was scored with it.** An action counts in a zone only if heating or cooling was
measured as running there during the hour of the action: the building's meter above 0.05 kW and the zone's valve more than 5% open,
in at least one of its four 15-minute steps. What is not measured counts as running. The other parts of an action are left out of
the 24-hour run, and an action of which nothing counts has an own effect of 0, so it is unnecessary. The rule is the same for every
policy, and the policies' decisions do not change. Decision accuracy keeps its definition: it judges the decision against the
twin's 4-hour run, which starts from the measured state. All policies are scored again on all four weeks; results of the first
scoring are not mixed with these. What this does not repair: the 24-hour run without actions also differs from the meter.

**Changed after the first agentic week: the optimiser searches every zone.** Before, it varied only the zones that the language model
named, and the cycle ended if no proposal was usable. Now the proposals are starting points; for a zone that is named the model's
action type and duration hold, and every other zone gets `HVAC_REDUCE`. Developed on days outside the four test weeks, with a
stand-in that always names a single zone: 2020-12-14 to 16 and 2021-01-11 to 13 in SolAce and 2020-12-14 in DFAB gave exactly the
optimiser's result (47.2, 59.6 and 45.0 kWh). In a comparison the catalogue has one action type and one duration, so the language
model can now hardly change the energy result there: a tie with the optimiser is by design and no evidence of the model's
skill. In live use it still chooses action type and duration, and explains.

**Signed meter (found 2026-12-30).** DFAB has one meter for heating (positive) and cooling (negative). The agent took cooling for "off",
so its triage would have ended every summer cycle in DFAB. It now uses the magnitude. No agentic run of DFAB had been made.

**Failed repeats before the valid run of 2026-12-31.** The February week was repeated twice on 2026-12-30 and both runs failed by the rule of
section 3 (more than 5% fallbacks): 9 of 147 decisions, reason not recorded at that time, then 34 of 147, of which 30 at a rate limit
and 4 because the service was overloaded. The free key allows 500 requests a day for `gemini-3.5-flash-lite`, and they were used
up. The reason of every fallback is now logged and named in the error. The table of the first agentic week is the agent before the change.

### 4.2 DQN and PPO (2026-12-30, simulated)

SolAce, nine actions, five seeds; mean (lowest to highest). Trained on 1,744 decisions of July 2019 to June 2020 (2,562 asked;
at the other 818 the twin has too little measured history), compared on 586 of 588 decisions of the four weeks. Job type
`optimization.rl`. The test uses single decision times, so 2021-05-14 stays in except for its two missing hours.

| Method | Mean reward (higher is better) | Decision accuracy | Infeasible | Saving in 4 hours |
| --- | --- | --- | --- | --- |
| Exhaustive search | -0.566 | 100% | 0% | 9.3% |
| Never acting | -0.620 | 16.2% | 0% | 0% |
| DQN | -0.631 (-0.639 to -0.619) | 66.5% (58.4 to 79.2) | 14.9% | 9.4% |
| Always 0.5 | -0.633 | 83.3% | 16.6% | 10.7% |
| PPO | -0.634 (-0.635 to -0.634) | 78.6% (76.8 to 80.0) | 16.6% | 10.4% |
| Rule | -0.637 | 71.5% | 16.2% | 9.8% |

Neither learned method is worth using here. PPO learned to act almost always (99.8% of decisions), which is hardly different
from always choosing 0.5. DQN varies much between seeds. Both choose an action that breaks comfort or the training range in about
one decision in seven, so on average their reward is below never acting. Search asks the twin directly, needs no training and never
picks an infeasible action, so the live system keeps the optimiser. The methods were not tuned further, because the four weeks
would then no longer be a fair test.

### 4.3 Schedules and lighting (2026-12-31)

**Schedules, eight development days, not a test result.** Decision at 00:00 UTC, policy `OPTIMISATION`, saving of the day's heat:

| Building, day | Blocks | Expected % | Counting only hours in which HVAC ran % |
| --- | --- | --- | --- |
| SolAce 2020-12-14 | 7 | 19.1 | 19.1 |
| SolAce 2020-12-15 | 7 | 29.4 | 29.4 |
| SolAce 2021-01-11 | 11 | 41.2 | 31.4 |
| SolAce 2021-01-12 | 9 | 32.2 | 29.5 |
| SolAce 2021-02-16 | 5 | 18.0 | 14.6 |
| SolAce 2021-02-17 | 8 | 28.7 | 23.5 |
| DFAB 2020-12-14 | 7 | 8.6 | 6.8 |
| DFAB 2020-12-15 | 14 | 7.1 | 4.8 |

No day adds comfort violations in the twin. These savings are optimistic: keeping 50% of the heat all day cooled SolAce's office by only 0.5 K
in the twin, less than a real room would show, and the safety factor of 5 was derived for the first hours, not for a day. The schedule was changed
twice on these days (band and solver, section 3b), so they do not measure it independently. The test weeks were not used. They are not comparable
with section 4.1, whose policies act for one hour at a time.

**Lighting, ROBOD's 23 validation days** (550 building-hours, 681.4 kWh of measured lighting; rooms 1 to 3 have only the first 5 days):

| Policy | Saved kWh | Saving % | Switched off (room-hours decided) | Somebody entered within the hour | Zone-hours in the dark |
| --- | --- | --- | --- | --- | --- |
| `RULE_BASED` | 109.2 | 16.0 | 472 | 45 | 11.25 |
| `AGENTIC` | 94.1 | 13.8 | 406 | 16 | 4.0 |

Asking the occupancy model first cuts the times somebody finds the room dark by about two thirds (45 to 16) and gives up 2.2 points of saving. Neither is
better in every respect. No language model is involved in the choice; it only words the explanation of a live cycle. The savings use measured power and
occupancy, but the lights were never really switched off. Energy only: no price is stored for ROBOD.

**Money saved in the comparison of section 4.1** (four weeks per building; same simulated energy, so just as optimistic; COP 3 assumed, ElCom
H4-standard 0.1927 CHF/kWh in 2020 and 0.1853 in 2021):

| Building | `RULE_BASED` CHF | `OPTIMISATION` CHF | `AGENTIC` CHF |
| --- | --- | --- | --- |
| SolAce, 27 days | 12.21 | 14.26 | not run for all four weeks |
| SolAce, week 2021-02-08 | 2.50 | 3.25 | 3.12 |
| DFAB, 27 days | 18.50 | 21.73 | not run |

Derived from the stored energy of each week: (energy without actions - energy) / 3 x price of the year.

### 4.4 Open

- The agentic row for the other three weeks in SolAce and all four in DFAB: about 990 decisions, each with at most one
  call to the language model. The free Gemini key allows 500 calls a day.
- The optimiser and the rule act at hours when nothing runs; a check as in the agent's triage would avoid it.
- `GET /internal/telemetry/series` is in the contract but not built; the agent takes the measured state from the digital twin.

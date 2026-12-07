# S3 — Context-aware, explainable energy anomaly and waste detection: method and evaluation

Status: service `anomaly-detection` 0.1.0. All numbers below come from models stored in `ml.model` (module `anomaly-detection`), trained and evaluated on 2026-12-07. Figures are drawn from those stored metrics by `anomaly.experiments figures`.

**Labelled and unlabelled results are kept apart throughout.**
- **Labelled:** only the LBNL fan-coil-unit fault dataset (`lbnl-fdd-fcu`) has anomaly labels. It is a **simulation**: one fault per run, labelled per run, not per step. Its results measure detection of simulated HVAC faults (section 4).
- **Unlabelled:** NEST DFAB, UMAR and SolAce, and ROBOD, are real buildings with **no anomaly labels**. For them we report alarm rates, events, estimated waste, baseline error and detector agreement. No precision, recall or accuracy is reported, because none can be measured (section 5).
- No anomaly labels were invented, and no synthetic anomalies were injected into the real data. The synthetic faults in `tests/` exist only to test the code.

## 1. Scope

| Part | What | Data |
| --- | --- | --- |
| Detectors | Statistical threshold, Isolation Forest, One-Class SVM, dense autoencoder, LSTM autoencoder | All buildings; LBNL FCU |
| Context awareness | Context baseline (expected load from weather, time, occupancy or schedule) plus context features. Compared against energy-only features, and on LBNL against two ablation sets that separate context from HVAC channels | All |
| Waste and HVAC checks | Rules: empty-room load, simultaneous heating and cooling, setpoint not met with a saturated valve, heating or cooling against the season, implausible readings, frozen readings | Only where the signals exist (table in section 2.4) |
| Events | Grouping, type, severity, waste estimate, plain-language explanation with evidence | All |
| Service | `POST /v1/anomalies/detect`, `GET /v1/anomalies`, `GET/PATCH /v1/anomalies/{id}`, models, train, evaluate, jobs; event `ai.buildingmind.anomaly.detected.v1` | Contract `anomaly-detection.v1.yaml` (unchanged) |

## 2. Method

### 2.1 Scopes and signals

A **scope** is the unit one detector watches:
- **Building scope (NEST units):** the building load plus the other building meters, weather, building-wide occupancy and a summary of the zones (mean temperature, valve opening, setpoint error, zones with an unmet setpoint).
- **Zone scope (ROBOD rooms):** the room's load (lighting + plug + fan + cooling), the room's own measured occupancy and its HVAC state. ROBOD has no building meter, so it has five zone scopes and no building scope.

The building load is the first available of `electric_power_gross`, `electric_power_total`, `hvac_power`, `heating_power`, `cooling_power`:
- SolAce: gross consumption. Its `electric_power_total` is net of PV and stays as a second input.
- DFAB and UMAR: `electric_power_total`. On DFAB this is net of PV (about 30% of values are negative, per the dataset mapping), and there is no gross meter.

Data rules:
- Several meters of one type are summed only where every meter reports, so a missing meter never looks like a drop in load.
- Quality ≥ 3 values are missing.
- Synthetic occupancy (the NEST schedule, quality 2) is used **only as context**, labelled `SYNTHETIC_SCHEDULE`. It never counts as measured occupancy and never drives the empty-room rule.

### 2.2 Features and context baseline

| Feature set | Inputs |
| --- | --- |
| `ENERGY_ONLY` (`context_aware: false`) | Each meter: value, 15-min change, 1-h mean, 1-h standard deviation |
| `CONTEXT` (default) | The above, plus each meter's **residual against the context baseline**, weather, local calendar, occupancy or schedule, and HVAC state (zone and supply temperatures, valves, damper, fan, window, setpoint error) |
| `CONTEXT_NO_HVAC` (ablation only) | `ENERGY_ONLY` plus the residual, weather, calendar, occupancy and schedule; **no HVAC state** |
| `HVAC_NO_CONTEXT` (ablation only) | `ENERGY_ONLY` plus HVAC state; **no residual, weather, calendar, occupancy or schedule** |

`CONTEXT` adds two different things at once: context (what the building does not control) and extra HVAC sensor channels. The two ablation sets separate them on the labelled benchmark (section 4.1). They are experiments only: the API serves `CONTEXT` and `ENERGY_ONLY`, and the ablation sets are never selection candidates.

**Context baseline.** One gradient-boosted regressor per meter. It is fitted on training rows only, from inputs the building does not control: weather (outdoor temperature, humidity, solar irradiance, dew point, where present), local time, occupancy or schedule, setpoints and equipment mode.
- HVAC state (valves, temperatures) is **deliberately not** a baseline input. Otherwise the baseline would learn the faulty HVAC behaviour and explain HVAC waste away.
- Its prediction is the event's `expected_kw`.
- When `BM_FORECASTING_URL` (and a token) are set and S1 covers every step of the window, S1 `/v1/expected-consumption` replaces it for the building scope.
- `explanation.expected_from` always names the source. An S1 failure is stated as evidence in the event.
- No service-account tokens exist yet, so the stack uses the own baseline.

**Scaling.** Robust scaling (median; IQR floored at half the standard deviation), clipped to ±50. The floor matters for sparse signals such as coil power, which is zero most of the time. Without it most non-zero rows hit the clip, scores tie, and the threshold detector never fires; a regression test covers this.

### 2.3 Detectors

| Detector | Score (higher = more anomalous) | Settings (defaults; all CPU) |
| --- | --- | --- |
| Threshold | Largest absolute robust z: of the residuals (context) or of the levels (energy-only) | — |
| Isolation Forest | −`score_samples` | 200 trees, up to 4,096 samples per tree |
| One-Class SVM | −`decision_function` | RBF, ν = 0.05, fitted on at most 8,000 training rows (O(n²)) |
| Autoencoder (PyTorch) | Mean squared reconstruction error | Dense, bottleneck 4, 20 epochs, at most 60k rows |
| LSTM autoencoder (PyTorch) | Reconstruction error of the last step of a 4-h sequence (16 steps) | Hidden 16, 8 epochs, at most 30k sequences; a step without 16 complete preceding steps is not scored |

Every detector:
- is fitted on **training rows only**;
- gets its **alarm threshold** from the (1 − alarm rate) quantile of its **validation** scores (default alarm rate 1%);
- is seeded with 42;
- stores network weights as numpy arrays, so model files need only numpy, scikit-learn and this package (tested).

The test split is read only by `evaluate`.

### 2.4 Rules (waste, HVAC, sensors)

Rules use only signals the scope really has; a rule whose inputs are missing never fires.

| Rule | Type | Condition | Min. duration | Fires on |
| --- | --- | --- | --- | --- |
| `empty_load` | EMPTY_ROOM_LOAD | Measured occupancy 0 and load above the 95th percentile of training empty-room load | 30 min | ROBOD rooms, SolAce |
| `simultaneous_heat_cool` | HVAC_INEFFICIENCY | Heating and cooling both > 0.1 kW, or a heating and a cooling valve both > 5% | 1 h | UMAR, SolAce, LBNL |
| `setpoint_unmet` | HVAC_INEFFICIENCY | A zone's valve ≥ 95% open and its temperature > 1.5 K from setpoint (LBNL: outside the heating–cooling deadband by 1.5 K), and **no setpoint change in the last 2 h** (recovery after a setback is not flagged unless the zone is still off setpoint 4 h after the change) | 2 h | NEST units, ROBOD rooms 3–5, LBNL |
| `season_mismatch` | HVAC_INEFFICIENCY | Heating at ≥ 22 °C outdoors, or cooling at ≤ 10 °C | 1 h | UMAR, SolAce, ROBOD (cooling only), LBNL; not DFAB |
| `negative_or_implausible` | SENSOR_FAULT | A meter that cannot be negative reads < −0.05 kW, or zone temperature is outside 5–40 °C | 15 min | All (signed and net meters excluded) |
| `flatline` | SENSOR_FAULT | A meter repeats the same value above 0.1 kW for ≥ 6 h | 6 h | All |

A valve counts as a heating or cooling valve only where its point type says so (`heating_valve_position`, `cooling_valve_position`). NEST's `valve_position` is a zone valve whose medium the mapping does not state; on DFAB the same valves heat and cool (its `hvac_power` is signed). So these valves feed `setpoint_unmet` and the HVAC-state features, but never the heating/cooling rules. DFAB has no heating or cooling meter either, so heating or cooling against the season cannot be checked there.

### 2.5 Events, severity, waste and explanation

**Grouping.** Flagged steps with at most one unflagged step between them form one event. A rule event overlapping a detector event of the same type is not reported twice; the rule becomes evidence of the detector event. Events must start inside the requested window (two days before it are loaded as history).

**Type.** The first that applies:
1. SENSOR_FAULT (a sensor rule fired);
2. HVAC_INEFFICIENCY (an HVAC rule fired);
3. EMPTY_ROOM_LOAD (measured occupancy zero for most of the event and load above expected);
4. UNEXPECTED_CONSUMPTION (load above expected);
5. OTHER (load at or below expected: unusual, not waste).

**Severity.** E_day is the mean daily *absolute* energy of the scope in training, which gives net-of-PV and signed meters a meaningful scale:

| Severity | Condition |
| --- | --- |
| CRITICAL | Waste ≥ 50% of E_day, or \|deviation\| ≥ 100% for ≥ 4 h |
| HIGH | Waste ≥ 20% of E_day, or \|deviation\| ≥ 50% for ≥ 1 h, or an HVAC fault lasting ≥ 24 h |
| MEDIUM | Waste ≥ 5% of E_day, or \|deviation\| ≥ 25% for ≥ 30 min, or ≥ 2 h |
| LOW | Otherwise |

SENSOR_FAULT is HIGH from 24 h, otherwise MEDIUM. A deviation percentage is given only when the expected load is clearly positive (at least a quarter of the mean absolute load). Otherwise the summary states the difference in kW, since a percentage against a near-zero or negative net load is meaningless. A single 15-min step stays LOW unless its waste is large: at a 1% alarm rate such blips are expected false alarms.

**Waste (kWh).** Energy above a reference, never negative. The reference is:
- the scope's median empty-room load, for EMPTY_ROOM_LOAD;
- the expected load, for UNEXPECTED_CONSUMPTION and HVAC_INEFFICIENCY;
- none for SENSOR_FAULT and OTHER.

**Explanation.** A summary sentence with the numbers, and evidence:
- the detector score against its threshold;
- observed and expected load;
- occupancy with its source;
- empty-room reference load;
- the rules that fired;
- the three features contributing most to the score, each with its share and its robust-SD distance from the training median.

Contributions are per-feature squared reconstruction errors (autoencoders), absolute robust z (threshold), or absolute scaled values (Isolation Forest, One-Class SVM; an approximation, not an exact attribution).

**Storage.** Each incident is stored once in `anom.event`. A detection that overlaps or touches an OPEN or ACKNOWLEDGED event of the same building, zone and model is the same incident when it has the same type, or when both are detector events. (One model's detector events on one scope never overlap within a window, so an overlap across windows is one run cut by a window boundary.)
- The stored event keeps its id and status and is updated to the merged incident: the union of the spans; the stored waste plus the new detection's waste outside the stored span; duration-weighted observed and expected load; the highest-priority type; and a severity re-rated on the merged event, never lowered.
- If a detection bridges several stored events, the later ones are closed as RESOLVED with a note naming the event they were merged into.
- Events a user has closed (RESOLVED, FALSE_POSITIVE) are never reopened or extended: a fault that continues after one becomes a new OPEN event.
- Re-running a window returns the stored events, and nothing is announced twice. Each new event is written once to the outbox as `ai.buildingmind.anomaly.detected.v1`, with the values known then; `GET` returns the current values. `PATCH` moves an event OPEN → ACKNOWLEDGED → RESOLVED or FALSE_POSITIVE; FALSE_POSITIVE is the feedback a future labelled evaluation can use.

**Model choice in `detect`.**
- `context_aware` defaults to `true`, as the contract states.
- `detector: null` uses the building's ACTIVE anomaly model when its feature set matches `context_aware`; otherwise the newest model of the active detector with the requested feature set.
- A named detector uses the newest READY or ACTIVE model of that detector with the requested `context_aware` setting.
- Windows over 7 days run as a job in 7-day chunks.

No building model is activated by the experiments. Activation is an operator decision; section 6 gives our recommendation.

## 3. Splits

| Data | Train | Validation (threshold, selection) | Test (scored once) |
| --- | --- | --- | --- |
| NEST DFAB, UMAR, SolAce | 2019-07-01 – 2021-07-01 | 2021-07-01 – 2022-07-01 | 2022-07-01 – 2023-07-01 |
| ROBOD | 2021-09-06 – 09-24 | 2021-09-24 – 11-19 | 2021-11-30 – 12-23 (semester break) |
| LBNL FCU (2018, simulated) | ISO weeks with week mod 5 ∈ {0, 1, 2} | week mod 5 = 3 | week mod 5 = 4 |

- **LBNL folds** have a 4-hour purge at every fold change, so 1-h features and 4-h LSTM sequences never cross folds. All runs share one simulated calendar and weather, so the same weeks are used for every run.
- **Rows** (15-min steps): NEST about 70k training, 35k validation and 35k test steps per unit. LBNL 20,543 training, 6,390 validation and 6,390 test steps per run.

## 4. LABELLED results — LBNL fan-coil unit (simulated)

**Setup.**
- 49 runs: one fault-free and 48 with one fault each (18 fault types, several severities).
- Load = coil thermal power, computed from water flow and temperatures: heating + cooling, kW = flow (m³/s) × 1000 × 4.186 × ΔT.
- No electricity, fan power or occupancy is in the data.
- Detectors are fitted on **fault-free training weeks only** (one-class; no fault label is used in training). The threshold is set at 1% of fault-free validation steps.

**Selection** was by mean per-run ROC AUC on validation weeks: each fault run against the fault-free run, on the same weeks. The context-aware autoencoder was selected (validation 0.706), recorded as `selected_on_validation` **before** test was scored. Test weeks were then scored once for all ten candidates. Ten ablation models (section 4.1) were trained and scored the same way; they are not selection candidates.

### 4.1 All detectors, test weeks

| Detector | Features | Val. mean run AUC | **Test mean run AUC** | Test median run AUC | Test mean AP | Runs with AUC ≥ 0.7 (of 48) | False alarms (fault-free steps) | Fault-free days with ≥ 1 h alarms | Mean row recall | Mean day detection |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | Context | 0.579 | 0.580 | 0.547 | 0.620 | 8 | 2.0% | 9 / 70 | 0.180 | 0.458 |
| Threshold | Energy only | 0.590 | 0.580 | 0.502 | 0.592 | 11 | 1.7% | 11 / 70 | 0.132 | 0.344 |
| Isolation Forest | Context | 0.705 | 0.699 | 0.598 | 0.700 | 21 | 1.4% | 7 / 70 | 0.184 | 0.406 |
| Isolation Forest | Energy only | 0.667 | 0.660 | **0.696** | 0.650 | **23** | 1.6% | 13 / 70 | 0.148 | 0.373 |
| One-Class SVM | Context | 0.695 | 0.691 | 0.608 | 0.705 | 18 | 1.5% | 10 / 70 | 0.285 | 0.501 |
| One-Class SVM | Energy only | 0.544 | 0.556 | 0.543 | 0.591 | 3 | 1.5% | 9 / 70 | 0.146 | 0.367 |
| **Autoencoder** (selected) | **Context** | **0.706** | **0.704** | 0.619 | **0.715** | 19 | 1.3% | 10 / 70 | **0.326** | **0.503** |
| Autoencoder | Energy only | 0.535 | 0.526 | 0.548 | 0.587 | 8 | 1.3% | 6 / 70 | 0.149 | 0.355 |
| LSTM autoencoder | Context | 0.689 | 0.686 | 0.598 | 0.695 | 17 | 1.4% | 8 / 70 | 0.257 | 0.463 |
| LSTM autoencoder | Energy only | 0.571 | 0.569 | 0.531 | 0.598 | 8 | 1.7% | 9 / 70 | 0.150 | 0.365 |

Notes on the metrics:
- AUC and AP are per fault run (that run's test steps against the fault-free run's test steps, so prevalence is 50%), averaged over the 48 runs.
- Row recall and day detection use the validation threshold.
- A day counts as detected with ≥ 1 h of alarms.
- The fault-free column is the false-alarm side of day detection: 6–13 of 70 fault-free test days (9–19%) also have ≥ 1 h of alarms. **Day detection near those values is not detection.**

![LBNL detectors](figures/s3/s3_lbnl_detectors.png)

**What the labelled benchmark shows:**
1. **The `CONTEXT` gain comes from the HVAC-state channels, not from context.** `CONTEXT` adds two things at once: context (residual against the weather-and-schedule baseline, weather, calendar, schedule) and extra HVAC sensor channels (zone, supply and mixed air temperatures, valves, damper, air flows). The ablation separates them (mean run AUC, test; validation in brackets):

   | Detector | Energy only | Context, no HVAC state | HVAC state, no context | Context-aware (both) |
   | --- | --- | --- | --- | --- |
   | Isolation Forest | 0.660 (0.667) | 0.629 (0.628) | **0.727** (0.732) | 0.699 (0.705) |
   | One-Class SVM | 0.556 (0.544) | 0.604 (0.608) | 0.690 (0.692) | **0.691** (0.695) |
   | Autoencoder | 0.526 (0.535) | 0.580 (0.576) | **0.713** (0.717) | 0.704 (0.706) |
   | LSTM autoencoder | 0.569 (0.571) | 0.573 (0.574) | **0.703** (0.707) | 0.686 (0.689) |
   | Threshold | 0.580 (0.590) | 0.580 (0.579) | 0.580 (0.590) | 0.580 (0.579) |

   - HVAC state alone gives the gain, +0.07 to +0.19 over energy only for the learned detectors. Adding context to it changes AUC by −0.03 to +0.00.
   - Context without HVAC state adds +0.00 to +0.05 for three detectors and **lowers** Isolation Forest (−0.03).
   - The threshold detector watches only the residual (with context) or the level (without), so it ignores the extra channels.
   - **So the labelled benchmark is not evidence that context awareness (weather, schedule, occupancy) improves fault detection.** It shows that HVAC-state channels do. The LBNL unit has no occupancy data, and its faults are HVAC faults, which act on exactly those channels. Context earns its place in the service for other reasons: it gives the expected load, the deviation and the waste estimate of each event (section 2.5).
   - `HVAC_NO_CONTEXT` would have the best validation AUC (Isolation Forest 0.732). It was added after test had been scored and is not served by the API, so it is reported as an ablation, not selected.

![LBNL ablation](figures/s3/s3_lbnl_ablation.png)

2. **The learned detectors are close.** The context-aware autoencoder, Isolation Forest, One-Class SVM and LSTM autoencoder are within 0.02 mean AUC of each other on test (0.686–0.704). With one split and one seed this difference is not shown to be meaningful. The threshold detector is clearly weaker (0.58).
3. **The LSTM autoencoder does not beat the dense autoencoder** here (0.686 vs 0.704), at more than twice the training time (32 s vs 13 s).
4. **Selection transferred.** Validation and test AUCs differ by at most 0.012 for every candidate. The validation-selected model has the best test mean AUC and AP among the served sets, but not the best median AUC or the most runs above 0.7; energy-only Isolation Forest leads on those two. Selection used the validation weeks of the same 48 fault runs as test, so performance on unseen fault types is not measured.
5. **Reproducible.** Re-running the benchmark from scratch gave identical metrics and thresholds for all ten served-set models (seeded fits).

### 4.2 By fault (selected model)

![LBNL by fault](figures/s3/s3_lbnl_fault_families.png)

| Group | Test AUC (selected model) | Reading |
| --- | --- | --- |
| Control reversed (heating, cooling); heating valve leak; valves stuck at 20–100% | 0.92–1.00 | Detected |
| Outdoor damper stuck at 50–100%; cooling valve leak; cooling valve stuck closed | 0.69–0.98 | Partly detected |
| Unstable control, fan outlet blockage, room-temperature sensor bias, outdoor-air blockage, damper stuck at 0–30%, damper leak, heating valve stuck closed | 0.51–0.67 | Weak |
| Filter restriction; coil fouling (air and water side, all severities) | 0.50–0.55 | **Not detected** (chance) |

- **Fouling and filter faults change coil heat-transfer efficiency.** Their effect on the signals available here (coil power, temperatures, valves) is small within a week. They would need longer-horizon degradation tracking, or the fan power or pressure data this dataset does not include. This is reported as a limitation, not tuned away.
- **Severity against detection** (Spearman, per fault type with ≥ 3 graded severities, row recall against magnitude): mean 0.67 over 8 types. Detection tends to rise with fault magnitude, but the groups are tiny (3–4 runs) and one type (cooling water-side fouling) is −1.0 at chance level.

### 4.3 Rules on the labelled data

The deterministic rules (grouped as in the service, with their minimum durations) fire on 14.7% of faulty test steps and on 2.2% of fault-free test steps (mean over runs; the same for every candidate, since rules use no model).

| Rule | Faulty steps flagged | Fault-free steps flagged |
| --- | --- | --- |
| `season_mismatch` | 9.1% | 2.2% |
| `simultaneous_heat_cool` | 10.1% | 0.0% |
| `setpoint_unmet` | 4.5% | 0.0% |

- All fault-free rule alarms come from `season_mismatch`.
- By fault: highest on reversed heating control (49% of steps) and stuck or leaking heating valves (37–38%); near zero on fouling, filter, sensor-bias and damper-leak faults (1–4%).
- The setpoint-change exclusion added to `setpoint_unmet` (section 7) lowered combined rule recall from 15.1% to 14.7% and did not change fault-free alarms.

## 5. UNLABELLED results — real buildings (NEST, ROBOD)

**What can be said without labels:**
- whether the alarm rate set on validation holds on test;
- what events are produced (type, severity, estimated waste);
- how well the context baseline predicts load;
- whether detectors agree.

None of these is accuracy. Every event below is a **candidate** for operator review, not a confirmed anomaly.

### 5.1 Context baseline (validation)

| Building | Load | Mean load (kW) | Baseline MAE (kW) |
| --- | --- | --- | --- |
| SolAce | Gross consumption | 0.215 | 0.054 |
| UMAR | Electric, total | 0.214 | 0.101 |
| DFAB | Electric, **net of PV** | 0.004 | 0.353 |
| ROBOD rooms 1–5 | Room load | 1.9–10.6 | 0.80–6.32 |

DFAB's net load averages near zero because PV export offsets consumption. With no gross meter, waste estimates on DFAB are relative to a PV-affected baseline (section 8).

The baseline residuals the detectors train on are in-sample. On LBNL the baseline's training MAE is 0.056 kW against 0.077 kW on validation; on DFAB 0.210 against 0.353 (partly drift); SolAce and UMAR show no gap. The validation threshold absorbs this for the alarm rate, but the "robust SD from the training median" in explanations is larger than it would be with out-of-fold residuals (section 8).

### 5.2 Alarm rate on test (threshold set to 1% on validation)

![Alarm rates](figures/s3/s3_buildings_alarm_rate.png)

- **SolAce:** 0.35–1.35% on test, close to the nominal 1%.
- **DFAB and UMAR:** 0.30–2.72%.
- **ROBOD:** 2.6–3.4% for most detectors. Its test weeks are the semester break, so a distribution shift is expected (rooms cooled while nearly empty, see 5.3). Isolation Forest stays at 0.74–1.22%.

Higher test alarm rates mean either a real change in operation or drift. Without labels the two cannot be separated.

### 5.3 Events on test

Selected rows; all 40 models are in `ml.model`. "Detector" and "rule" events are separate counts; their sum is the total. Severity is LOW/MEDIUM/HIGH/CRITICAL.

| Building (test period) | Detector, features | Events | Detector / rule events | Unexpected consumption | Empty-room load | HVAC inefficiency | Sensor fault | Other | Severity L/M/H/C | Estimated waste (kWh) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SolAce (1 year) | Autoencoder, context | 386 | 113 / 273 | 33 | 147 | 169 | 17 | 20 | 68/252/56/10 | 97 |
| SolAce | Isolation Forest, context | 399 | 140 / 259 | 17 | 139 | 220 | 19 | 4 | 93/232/64/10 | 99 |
| UMAR (1 year) | Autoencoder, context | 235 | 137 / 98 | 59 | — | 141 | 1 | 34 | 88/123/23/1 | 46 |
| UMAR | Isolation Forest, context | 520 | 438 / 82 | 97 | — | 222 | 8 | 193 | 319/166/34/1 | 78 |
| DFAB (1 year) | Autoencoder, context | 218 | 208 / 10 | 119 | — | 64 | 0 | 35 | 182/26/9/1 | 103 |
| DFAB | Isolation Forest, context | 446 | 436 / 10 | 165 | — | 266 | 0 | 15 | 364/61/20/1 | 226 |
| ROBOD (23 days, 5 rooms) | Autoencoder, context | 81 | 22 / 59 | 6 | 66 | — | — | 9 | 6/53/21/1 | 1,282 |
| ROBOD | Isolation Forest, context | 78 | 30 / 48 | 3 | 67 | — | — | 8 | 18/43/16/1 | 1,049 |

What the events show:
- **HVAC inefficiency on NEST** comes mostly from `setpoint_unmet` (valve ≥ 95% open with the zone > 1.5 K from setpoint for ≥ 2 h, not within 2 h of a setpoint change). Detector events are typed HVAC when a rule fires inside them. On DFAB the condition lasts weeks at a time (18 runs covering about 124 days of the test year): a persistent state, not short faults. Without labels we cannot say how many are real faults.
- **Empty-room load on SolAce** means "both monitored rooms showed no presence". The flat has other rooms, so these are weaker than ROBOD's room-level events.
- **ROBOD** produces 64–69 empty-room events in 23 test days (semester break), with about 1,050–1,330 kWh above the rooms' usual empty load. Rule events are identical across detectors, and most detectors flag largely the same steps (mean Jaccard 0.50–0.61; Isolation Forest 0.11–0.21 is the exception). This is the most consistent unlabelled signal in the data: rooms cooled and ventilated while empty. It is still unconfirmed.
- **Sensor faults** are rare after the rule fixes in section 7. Before them, net-of-PV and signed meters, and meters idling at 0.001 kW, produced several hundred false sensor-fault events per year.

### 5.4 Operator load: detector events against rule events

Detector alarms are bounded by the 1% alarm rate set on validation. **Rules have no alarm budget**: they fire whenever their condition holds. Their load per building (test; range over the ten models, per week):

| Building | Detector events / week | Rule events / week | Rule events by rule (test period) |
| --- | --- | --- | --- |
| SolAce (52 weeks) | 1.0–3.3 | 5.0–5.7 | `setpoint_unmet` 108–139, `empty_load` 135–137, `negative_or_implausible` 8–15, `season_mismatch` 4 |
| UMAR (52 weeks) | 1.5–12.3 | 1.6–2.3 | `setpoint_unmet` 82–117, `flatline` 0–1 |
| DFAB (52 weeks) | 0.9–9.1 | 0.1–0.3 | `setpoint_unmet` 6–13 |
| ROBOD (3.3 weeks, 5 rooms) | 5.5–10.3 | 14–19 | `empty_load` 46–61 |

- On SolAce and ROBOD, rule events outnumber detector events. Choosing a detector does not change them.
- Their false-positive rate is unknown on the real buildings. On the labelled LBNL unit, rules flag 2.2% of fault-free steps, all from `season_mismatch`; `setpoint_unmet` and `simultaneous_heat_cool` flag none (4.3).
- Rule events of 2 h or more are at least MEDIUM by the duration rule, so they also dominate the MEDIUM count.

### 5.5 Agreement between detectors (test)

Mean Jaccard overlap of flagged test steps with the other nine models of the same building:
- NEST: 0.03–0.41 (DFAB 0.03–0.27, UMAR 0.07–0.35, SolAce 0.18–0.41);
- ROBOD: 0.11–0.61.

**The detectors mostly flag different steps.** On unlabelled data the choice of detector changes which events an operator sees. This is why the selection below uses the labelled benchmark rather than agreement.

## 6. Recommendation (not applied)

For the real buildings we recommend:
- the **context-aware autoencoder** as ACTIVE model. It was selected on validation among the served sets and is the best of them on the labelled test (0.704). Its labelled advantage comes from the HVAC-state channels (4.1), not from context; context is kept because it supplies each event's expected load, deviation and waste estimate;
- **rule events reviewed per rule before they are relied on.** They have no alarm budget and dominate the event count on SolAce and ROBOD (5.4). A building's operator should confirm a sample of `setpoint_unmet` and `empty_load` events and mark the rest FALSE_POSITIVE, which is the path to real labels;
- operator review of all events, with FALSE_POSITIVE feedback recorded through `PATCH`.

Isolation Forest (context) is a close alternative on the labelled test (0.699) and cheaper to train.

Activation is left to the operator (`POST /v1/models/{id}/activate`). The experiments activate nothing.

## 7. Fixes made during evaluation

Found on the real data before results were recorded. Models were retrained after each change; earlier models are RETIRED.

1. **Sparse signals saturated the scaling.** The robust scale is now floored at half the standard deviation (section 2.2).
2. **Valid negative values were called sensor faults.** NEST `electric_power_total` is net of PV, and DFAB `hvac_power` is signed (cooling negative), as their mappings state. The negative check now applies only to meters that cannot be negative.
3. **Idle meters were called frozen.** UMAR's heating and cooling meters read 0.001 kW for days when off. Flatline now needs a value above 0.1 kW.
4. **SolAce load** is now gross consumption. Net power mixes in PV generation, and waste is about consumption.
5. **Single 15-min blips were rated MEDIUM** from a percentage deviation on a tiny load. Deviation-based MEDIUM now needs ≥ 30 min.
6. **Signed HVAC power** is read by magnitude for the HVAC state shown in event context.

The first independent code review then found seven issues, all fixed before the final retraining. Five have dedicated regression tests; the concurrency lock (4) and the benchmark rule grouping (7) were verified by code review only, with no dedicated test:
1. Scoring rediscovered meters from the window's data, so a missing meter could crash a request or put a different meter in place of the model's. Scoring now uses exactly the model's scopes and meters, and refuses a window without them.
2. An omitted `context_aware` overrode the ACTIVE model.
3. Overlapping windows and 7-day chunks could report one incident twice. An overlapping event of the same building, zone, type and model is now the same stored event, extended, and is not announced again.
4. Concurrent detections could race. Storage now takes a per-(building, model) transaction lock.
5. A secondary meter with too little training data (e.g. installed later) failed training as a retried job. It is now left out; other fit errors are 400 VALIDATION_FAILED.
6. When S1 provides the expected value, the event now says that the flags still come from this module.
7. The benchmark grouped rule runs differently from the service. It is now the same.

A check of the final container on real DFAB data then showed a summary of "535% higher than expected (1.66 kW observed vs −0.38 kW expected)". On the net-of-PV load, both the percentage and the waste share against a near-zero mean were meaningless. Percentages are now given only against a clearly positive expected load, and E_day uses absolute energy (section 2.5). The 40 building models were retrained once more; the DFAB rows of 5.3 changed slightly.

**Second code review (8 findings) and final review (4 major findings).** All fixed with regression tests (59 S3 tests in total):
1. A merged incident kept the waste and severity of its first part. Merges now combine span, waste, loads, type and severity (2.5).
2. The valve-based heat/cool rules read a column that building data never produced. Heating and cooling valves now come only from point types that name the medium; NEST's mode-agnostic `valve_position` feeds `setpoint_unmet` only (2.4).
3. Detections were merged into events a user had closed. Closed events are never extended; a continuing fault is a new OPEN event.
4. Two concurrent status changes could both succeed. The update is now conditional on the status read (409 CONFLICT otherwise).
5. Outdoor humidity was never loaded for the buildings. It is now a baseline input.
6. A detection bridging two stored events extended only one. All are merged; the later ones are closed as RESOLVED with a note.
7. One incident typed differently in two windows became two events. Overlapping detector events of one model and scope are one incident.
8. The benchmark compared runs by position without checking timestamps. It now refuses runs whose timestamps differ.
9. (Final review) `context_aware` omitted had stopped following the contract's `default: true`. It follows the contract again: the ACTIVE model is used when its feature set matches, else the newest model of the active detector with context.
10. (Final review) The context benefit claimed on LBNL was confounded with extra HVAC channels. The ablation in 4.1 separates them; the claim is corrected.
11. (Final review) Rule events had no measured load. Rule events are now counted per rule (5.4), and `setpoint_unmet` ignores the 2 h after a setpoint change. A stricter variant, which also required no progress towards the setpoint in the last hour, was tried and **rejected**: sensor noise split long runs into more events (test runs of ≥ 2 h: SolAce 150 → 204, DFAB 18 → 35), which is worse for an operator. The adopted exclusion changed runs to SolAce 150, UMAR 131 (from 168), DFAB 18.

All 60 models (20 LBNL, of which 10 are ablation models, and 40 buildings) were retrained and re-evaluated with the final code; earlier models are RETIRED. The served LBNL results are identical to the earlier run; only the rule recall changed (4.3). The building results changed through the humidity input, the valve and rule fixes; section 5 shows the final values.

## 8. Limitations (S3)

1. **The only labels are simulated, run-level and from one fan-coil unit.**
   - Every step of a fault run counts as faulty, even when the fault has no effect at that time. This lowers recall and AUC for seasonal faults.
   - No real-building accuracy is known.
2. **Coil fouling and filter faults are not detected** (AUC ≈ 0.5).
3. **No precision or recall on NEST or ROBOD.** Events are candidates. FALSE_POSITIVE feedback through the API is the path to real labels.
4. **DFAB has no gross meter.** Its load is net of PV, so its baseline and waste are PV-affected.
5. **SolAce "empty"** means both monitored rooms were empty, not the whole flat.
6. **`setpoint_unmet` cannot tell a slow recovery from a fault.** It ignores the 2 h after a setpoint change only. Many HVAC events may be normal operation, and on DFAB the condition holds for weeks.
7. **The ROBOD test period is the semester break,** with only 18 training days. Its test alarm rates exceed the nominal rate.
8. **Feature contributions for Isolation Forest and One-Class SVM are approximate.** They use absolute scaled values, not SHAP.
9. **One split and one seed.** Differences of about 0.02 AUC between the learned detectors are not shown to be significant.
10. **S1 expected consumption is wired but not used in the stack,** because there are no service-account tokens. The own context baseline is used and named in every event.
11. **The outbox announcement of an event carries the values known when it was first found.** Later windows can extend it, raise its waste and severity; consumers read the current values with `GET /v1/anomalies/{id}`. The event contract has no update event.
12. **Rules have no alarm budget** and their real-building false-positive rate is unknown (5.4).
13. **The context-aware gain on the labelled data comes from HVAC channels** (4.1). No labelled data tests the value of occupancy or weather context for detection.
14. **Detectors train on in-sample baseline residuals** (5.1). Out-of-fold residuals would give a truer "normal" for the residual features and the explanations.
15. **Not built yet:** degradation tracking for slow faults; SHAP explanations; per-building alarm-rate tuning; CI.

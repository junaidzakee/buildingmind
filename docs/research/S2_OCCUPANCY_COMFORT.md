# S2 — Occupancy and thermal comfort: method and evaluation

Status: service `occupancy-comfort` 0.5.0, contract 1.4.0. Version 0.5.0 marks gap-filled presence (`current.measured`) and adds the energy-study additions and the one-time test scoring (sections 13 and 14, scored on 2026-12-26); section 16 lists what is complete. Version 0.4.0 adds the comfort forecast (`/v1/comfort/forecast`), the allowed temperature range, and occupied limits for zones that are likely occupied but have a predicted count of 0; results are in section 11. Version 0.3.0 added holiday and temperature inputs, LSTM and GRU, count methods and the count serving rule; results are in section 9. Version 0.2.0 changed what responses say about themselves (filled inputs, end of the data and real lead time, occupied-hour violations), not any prediction or PMV value. The numbers in sections 3 to 5 come from models stored in `ml.model`, retrained and evaluated on 2026-12-07 after the PR #2 review fixes (section 7).

## 1. Scope

| Part | What | Data |
| --- | --- | --- |
| Occupancy prediction | Zone presence probability and, where counts are measured, people count; 15, 30, 60 and 1440 min ahead | ROBOD (5 rooms, measured counts), NEST SolAce (2 zones, measured presence) |
| Thermal comfort | PMV/PPD (ISO 7730:2005 or ASHRAE 55-2023), adaptive model (EN 16798-1), comfort class and score | Calculation; validated on ASHRAE Global Thermal Comfort Database II |
| Learned comfort class | Classifier of occupant thermal sensation | ASHRAE DB II, 106,171 records with air temperature and a sensation vote, from 809 buildings |
| Constraints and scores | Occupancy-dependent comfort limits; zone comfort score over a window | Any zone with temperature, and occupancy if available |

Synthetic occupancy (the NEST schedule, quality 2) is never read. Only measured points (`occupancy_count`, `occupancy_presence`) are used, and only measured values (quality 0) are targets.

**Presence means "anyone in the zone during the 15-minute step".** Where a count exists at a step, presence is count > 0; elsewhere it is the presence series > 0. The datasets resample counts with max and binary presence with mean, so both read the same way. For example, a ROBOD room occupied for 5 of 15 minutes is present, with a count of at least 1. The prediction, constraints and zone score all use this one definition (`features.occupied`).

## 2. Occupancy: method

- **Direct multi-horizon model per building, pooled over its zones.** A zone indicator tells the zones apart.
- **Inputs known at the issue time:**
  - presence and count now and over the last 45 minutes
  - rolling means over 1 hour and 24 hours
  - the value at the target's time of day yesterday and last week
  - the calendar at the target time, in local time
  - `WITH_SENSORS` adds CO2, Wi-Fi devices, plug and lighting power now, and their change over the last hour
  - `CALENDAR_HOLIDAYS` adds public holidays and the season, `WITH_TEMPERATURE` indoor and outdoor temperature up to the issue time, `CALENDAR_HOLIDAYS_TEMPERATURE` both (Phase 2)
- **Algorithms:** logistic or ridge regression, random forest, XGBoost, and since Phase 2 LSTM and GRU. A presence classifier is always fitted, plus a count regressor where counts are measured.
  - XGBoost early-stops on the last 15% of the training rows, with labels purged and a one-day embargo, then is refit on all training rows. This is the S1 review fix.
- **Count interval:** 5–95% quantiles of validation residuals; the lower bound is clipped at zero.
- **Protocol** (the same as S1 after its review):
  - fit on train only
  - validation for model selection and interval calibration
  - test only in a final evaluation
  - a row belongs to a split only if its issue time and target time are both inside it
- **Baselines:**
  - persistence (occupancy now)
  - same time yesterday
  - training-period profile (mean by zone, weekday or weekend, and time of day)
- **Rows each baseline is scored on:**
  - The model and persistence are scored on all rows.
  - Yesterday and profile are scored on the rows where they exist. Yesterday is missing on Mondays (no weekend data) and after gaps; the profile is missing for slots never seen in training.
  - The model is also scored on exactly those rows (`…_on_<baseline>_rows`), so every comparison uses the same rows.
- **Model selection rule, fixed before looking at test:** the lowest mean validation Brier score over the four horizons.

### ROBOD split (changed in this step)

ROBOD has data on weekdays in three blocks:

- 2021-09-07 to 10-01: all rooms
- 10-25 to 11-17: rooms 4 and 5 only
- 12-09 to 12-23: all rooms

The original split (validation 11-15 to 12-01) gave rooms 1–3 no validation data at all, and rooms 4–5 only about 3 days. The new split uses local midnights:

| Split | Dates | Data |
| --- | --- | --- |
| Train | 09-07 to 09-24 | 13 days, all rooms |
| Validation | 09-27 to 11-19 | 5 days for all rooms, plus 18 days for rooms 4–5 |
| Test | 12-09 to 12-23 | Unchanged |

The new split is recorded in `contracts/dataset-mappings/robod.yaml`.

## 3. Occupancy: results

### ROBOD (Brier score; lower is better. Count MAE in people)

Active model: random forest, `CALENDAR_LAGS`. It had the lowest mean validation Brier score (0.0486; random forest with sensors 0.0487, linear 0.0531, XGBoost with sensors 0.0555).

| Test (Dec 2021) | Model | Persistence | Yesterday (model on its rows) | Profile |
| --- | --- | --- | --- | --- |
| h15 presence Brier | **0.023** | 0.024 | 0.098 (0.024) | 0.131 |
| h60 presence Brier | **0.063** | 0.074 | 0.098 (0.062) | 0.133 |
| h1440 presence Brier | **0.075** | 0.098 | 0.098 | 0.129 |
| h15 count MAE | 0.430 | **0.278** | 0.858 (0.436) | 1.837 |
| h60 count MAE | 1.031 | **0.819** | 0.858 (1.070) | 1.853 |
| h1440 count MAE | 1.117 | **0.858** | 0.858 | 1.733 |

At 1 day ahead, "yesterday" is the same value as persistence. Yesterday is missing for 1,380 of 5,220 test rows (Mondays).

- **Presence:**
  - All six ROBOD models beat persistence on test Brier at 60 min (0.050–0.063 vs 0.074) and 1 day (0.073–0.082 vs 0.098).
  - At 15 min only linear `CALENDAR_LAGS` (0.021) and the two random forests (0.023) beat persistence (0.024).
  - Day-ahead ROC AUC is 0.93–0.96.
  - The active model is not the best on test at 60 min (0.063 vs XGBoost with sensors 0.050). Selection stays on validation.
- **Counts:** no count model beats persistence on test MAE at any horizon (closest: XGBoost `CALENDAR_LAGS` at 60 min, 0.884 vs 0.819).
  - On RMSE, five of six models beat persistence at 60 min (2.33–2.69 vs 2.80). The active random forest does not (2.87).
  - The test weeks are the semester break: occupied share 0.32 on test against 0.53 on validation.
- **Count intervals:** test coverage is 92–96% across models (nominal 90%). They are wide: 1.8–1.9 people at 15 min and 4.6–5.4 people day-ahead.
- **Sensor ablation:** sensors give no consistent gain.
  - Mean validation Brier with calendar-and-lags vs sensors: RF 0.0486 → 0.0487, XGBoost 0.0561 → 0.0555, linear 0.0531 → 0.0550.
  - Test h60 Brier is mixed: RF 0.063 → 0.057, XGBoost 0.055 → 0.050, linear 0.054 → 0.060.

### NEST SolAce (presence only; four years, two zones)

Active model: random forest, `CALENDAR_LAGS`. It had the lowest mean validation Brier (0.0488; XGBoost 0.0491, linear 0.0548).

| Test (Jul 2022 – Jun 2023), Brier | linear | random forest (active) | XGBoost | Persistence | Profile |
| --- | --- | --- | --- | --- | --- |
| h15 | **0.048** | **0.048** | 0.052 | 0.059 | 0.128 |
| h60 | **0.075** | 0.076 | 0.077 | 0.108 | 0.128 |
| h1440 | **0.098** | 0.105 | 0.107 | 0.175 | 0.128 |

- **Models vs baselines:** all three models beat every baseline on test Brier at every horizon. Day-ahead ROC AUC is 0.88–0.89.
- **The selected model is not the best on test day-ahead** (0.105 vs linear 0.098). The occupied share rose from 11.3% (validation year) to 18.9% (test year). Selection stays on validation as declared; this is reported, not re-picked.
- **F1 at threshold 0.5 is below persistence** at 60 min (0.64–0.69 vs 0.72) and day-ahead (0.48–0.53 vs 0.54). Probabilities are not recalibrated for the busier test year.

## 4. Thermal comfort: method

- **PMV and PPD:**
  - ISO 7730:2005 by default; ASHRAE 55-2023 on request (with the SET cooling effect for elevated air speed).
  - Both use relative air speed and the dynamic clothing correction the standards prescribe (`pythermalcomfort` 4.8.1).
- **Comfort class:** COLD < −1.5 ≤ COOL < −0.5 ≤ ACCEPTABLE ≤ 0.5 < WARM ≤ 1.5 < HOT.
- **Score:** max(0, 1 − |PMV|/3).
- **`within_limits`:** |PMV| ≤ 0.5 (the project decision). For the adaptive model (EN 16798-1), the operative temperature is inside the category II band. The outdoor temperature stands in for the running mean, and this is listed as an assumption.
- **Missing inputs get documented defaults,** each listed in `assumptions`:
  - mean radiant temperature = air temperature
  - relative humidity 50% (the reason says whether the dataset has a humidity sensor)
  - air speed 0.1 m/s
  - metabolic rate 1.2 met
  - clothing from the outdoor temperature (Schiavon and Lee 2013), or 0.7 clo if the outdoor temperature is unknown
- **Inputs outside the ISO applicability range** are computed and flagged.
- **Constraints** (`occupancy/constraints.py`):

  | Occupancy | Strictness | PMV band | Soft band | Hard band |
  | --- | --- | --- | --- | --- |
  | ≥ 20 people, or unknown | OCCUPIED_HIGH | ±0.5 | 20–26 °C | 18–28 °C |
  | Fewer people | OCCUPIED_LOW | ±0.5 | 19–27 °C | 18–28 °C |
  | Empty | UNOCCUPIED | ±1.0 (nominal) | 16–30 °C | 16–30 °C |

  When no count is given, the service uses the measured value at the requested time. Otherwise it uses the forecast issued last before that time (`issued_at` is the forecast's issue time), else the strictest band.
- **Zone score:** ISO PMV at each 15-min step with a temperature, except steps known to be unoccupied.
  - Steps with unknown occupancy are scored as occupied, as the constraints treat unknown occupancy. A zone without occupancy data has every step scored.
  - `violation_zone_h` counts the hours with |PMV| > 0.5.
  - `assessed_h` is the hours scored, and `unknown_occupancy_h` the part of them with unknown occupancy.
  - With nothing to assess, `assessed_h` is 0 and `mean_pmv` is null. The score of 1 is then not a result.

## 5. Thermal comfort: validation on ASHRAE DB II

Survey records are split by source building, so no building's records appear in two splits (60/20/20 by a fixed hash):

| Split | Records |
| --- | --- |
| Train | 63,327 |
| Validation | 23,789 |
| Test | 19,055 |

### Our PMV against the database's recorded PMV

On records with all inputs:

| Convention | Mean absolute difference | Median |
| --- | --- | --- |
| ISO with relative air speed only (no clothing correction) | 0.047 | 0.004 |
| Ours (ISO, relative air speed + dynamic clothing) | 0.109 | 0.058 |

So the database applied relative air speed but not the dynamic clothing correction. We keep the correction the standards prescribe, and the difference is explained.

### PMV against occupants' votes

- The mean absolute error between PMV and the sensation vote is 1.07 on validation and 1.14 on test.
- PMV is biased cool: −0.11 on validation, −0.35 on test.

### Learned comfort class (fitted on training buildings)

| Validation buildings | PMV class | Random forest | XGBoost | Logistic |
| --- | --- | --- | --- | --- |
| Accuracy | **0.334** | 0.306 | 0.301 | 0.253 |
| Macro F1 | 0.271 | **0.296** | **0.296** | 0.257 |
| Balanced accuracy | 0.264 | 0.340 | **0.350** | 0.318 |
| ACCEPTABLE recall | **0.489** | 0.281 | 0.238 | 0.163 |

| Test buildings | PMV class | Random forest | XGBoost |
| --- | --- | --- | --- |
| Accuracy | **0.304** | 0.299 | 0.292 |
| Macro F1 | 0.257 | **0.287** | 0.286 |

- **Decision, taken on validation:** the learned class would replace the PMV class only if it beat it on both macro F1 and accuracy. It does not.
  - It trades accuracy and recall of ACCEPTABLE (the commonest vote) for better balance across classes. For control, that would flag comfortable rooms as uncomfortable.
  - The models stay READY as research results, and served comfort classes come from PMV.
- **Bug found and fixed during evaluation:** the survey-to-request conversion dropped radiant temperature, metabolic rate and clothing, which were replaced by defaults. The three models trained that way were retired and retrained, and a regression test now covers this.

## 6. Limitations (S2)

1. **ROBOD is small and short:** 13 training days, rooms 1–3 have only 5 validation days, and the test weeks are the semester break. There are no Singapore public holidays in the calendar; Deepavali, 2021-11-04, is in the validation data.
2. **The active count model does not beat persistence on MAE** on ROBOD test. Phase 2 found one that does on validation, except at 15 and 30 min; it is not active, and on test it did not beat persistence either (sections 9 and 14). Static count intervals over-cover (92–96%) and are wide.
3. **SolAce occupancy changed between years.** Presence probabilities are not recalibrated (tried in Phase 2, no gain on validation); F1 at 0.5 is below persistence at 60 min and day-ahead.
4. **Defaults drive PMV when inputs are missing,** especially met, clothing and air speed. Most building data lack them, so served PMV relies on those defaults. Section 10 measures how much.
5. **The adaptive model uses the outdoor temperature as the running mean** and applies only to spaces without mechanical cooling.
6. **The comfort class is the PMV class.** The learned class did not meet the activation rule.
7. **Current presence can be gap-filled.** On SolAce, "current" presence may be a gap-filled value (quality 1) but is labelled MEASURED_PRESENCE. Targets use measured values only. *(Since 2026-12-26, `current.measured` is false in that case, and `comfort/constraints` gives a filled empty step the limits of unknown occupancy, not the empty-zone limits. The zone score counts every filled step as unknown occupancy: it is scored and reported in `unknown_occupancy_h`; only a measured empty step is left out.)*

   Effect on SolAce's zone scores for the validation year (2021-07-01 to 2022-07-01 UTC), for information only. The scores rise although more hours are outside the limit, because the added hours are milder on average:

   | Zone | | Score | Hours outside | Mean PMV | Hours scored | Unknown hours |
   | --- | --- | --- | --- | --- | --- | --- |
   | `z-solace-living` | before | 0.7116 | 1,328.75 | −0.841 | 1,615 | 0 |
   | | after | 0.7225 | 1,377.75 | −0.808 | 1,755 | 173 |
   | `z-solace-office` | before | 0.7402 | 267.5 | −0.740 | 355.25 | 0 |
   | | after | 0.7611 | 361.5 | −0.683 | 524.5 | 173 |

   The energy study and the test results do not use this function and are unchanged.
8. **Single split and seed** for the served models. SolAce's main comparisons were repeated over four origins and three seeds (section 9); ROBOD is too short for that.
9. **The comfort-class model is trained by CLI** (`occupancy.experiments comfort`). The job API's `TrainRequest` requires a `building_id`, which survey data lack.
10. ~~Not done yet: service-account tokens for backend → S2 calls.~~ *(Built on 2026-12-26; see section 16.)*

## 7. Review fixes (PR #2)

An independent review of PR #2 found nine issues, all fixed with regression tests. Each new test fails on the reviewed code.

1. **Presence definition.** Presence was "presence mean > 0.5", which contradicts ROBOD's max-resampled count (count 1, presence false). It is now "anyone present", with the count deciding where it exists. This changes the presence targets, so all occupancy models were retrained (section 3).
2. **Sensors fixed at training.** Prediction re-derived the sensor list from the requested zones' last 8 days. It could refuse a zone without sensors, or drop columns. The model now keeps its training sensor list.
3. **No empty forecasts.** A zone accepted on its count, with a gap in its presence series, got an empty forecast. Prediction now uses the same presence definition as the features, and checks that every zone has a feature row.
4. **Too few counts.** With too few measured counts, training crashed. The count model is now skipped and `fit_h<h>_count_skipped` is recorded; presence is still modelled.
5. **Zones the model never saw.** Such zones were predicted with an all-zero zone indicator. They now get 409 MODEL_NOT_READY.
6. **Issue time stored.** Stored predictions recorded the request time as `issued_at`. They now record the forecast's issue time, and the constraints use the forecast issued last before the target.
7. **Zone score steps.** The zone score ignored counts when the presence series was empty, and dropped steps with unknown occupancy. It now uses one definition; unknown steps are scored and reported.
8. **Nothing assessed.** A score of 1 with nothing assessed looked like perfect comfort. `assessed_h` and `unknown_occupancy_h` were added to the contract (additive).
9. **Baseline rows.** Gappy baselines were scored on fewer rows than the model. They are now compared on their own rows (section 2).

**Found while retraining:** model files saved the profile baseline as pandas tables. With the training environment's pyarrow these could not be loaded in the service image, which has no pyarrow. The profile is now stored as plain Python data, and a test checks that a model file references only libraries the image installs.

## 8. Evaluation protocol for Phases 2 to 5

Fixed on 2026-12-25, before any Phase 2 to 5 model was trained or scored. A later change to these rules is added below with its date and reason; the text here is not rewritten.

### Disclosure

- The ROBOD and SolAce **test periods have already been scored** for the earlier models (section 3). They are not unseen data, and test results of later models must be read with that in mind.
- All new choices (inputs, algorithm, hyperparameters, which model is served) use training and validation data only.
- Each finally chosen model is scored on test **once**.

### Hypotheses

| | Hypothesis | Known today |
| --- | --- | --- |
| H1 | Presence models beat persistence on Brier score | Holds on SolAce at every reported horizon; on ROBOD at 60 min and 1 day, but not for every model at 15 min (section 3) |
| H2 | A count model can beat persistence on MAE | **Fails** on ROBOD: no model does, at any reported horizon |
| H3 | LSTM or GRU beats the best classical presence model on SolAce | Not tested |
| H4 | Temperature and holidays improve presence prediction | Not tested |
| H5 | Control using predicted occupancy uses less HVAC energy than control using current occupancy, **at equal comfort**, in simulation | Not tested |

### Metrics

| Part | Primary | Also reported |
| --- | --- | --- |
| Presence | Brier score | F1, ROC AUC |
| Counts | MAE | RMSE, interval coverage and width |
| Control | HVAC energy (kWh) and saving (%) | Occupied hours with \|PMV\| > 0.5, person-hours of discomfort, peak load, number of HVAC changes |

### Choosing models

- **Presence:** the existing rule, the lowest mean validation Brier score over the four horizons (15, 30, 60, 1440 min).
- **Counts:** a count model is served only if it beats persistence on validation MAE. Otherwise persistence is served, and this document says so.

The service does not apply the count rule yet: today it serves the active model's count.

### Uncertainty

- **SolAce:** as S1's rolling-origin backtest (`forecasting/backtest.py`): 4 rolling origins inside the validation year, seeds 42, 43 and 44, and Diebold-Mariano tests with Holm correction. The test year is never loaded. S2 implements this itself; it does not import S1 code.
- **ROBOD:** too short for rolling origins. Uncertainty comes from blocks of whole days, never from single 15-minute rows, which depend on their neighbours. **This evidence is weak** (23 validation days, only 5 of them with all rooms), and every ROBOD conclusion says so.

### Details that would otherwise be open

- "Beats" always compares both sides on the same rows. For counts it means the mean validation MAE over the four horizons, per building, as for presence.
- H3 compares the best deep model with the best classical one, both chosen on validation.
- H4 uses only weather known at the issue time. A run with observed future weather may be reported as an upper bound, never as the result.
- H5 counts as "equal comfort" only if the control using predicted occupancy has no more occupied hours with \|PMV\| > 0.5 and no more person-hours of discomfort than the control using current occupancy. A saving with worse comfort does not support H5.

### Negative results

Results that contradict a hypothesis, or show no difference, are reported in this document like any other. They are never dropped.

### Addition of 2026-12-25: exploratory check before Phase 2

Added before any Phase 2 model was trained. The rules above are unchanged.

Before Phase 2, an exploratory check on ROBOD training and validation data compared count objectives (XGBoost, 300 trees, `CALENDAR_LAGS`, one seed, data resampled directly from the source files). Test data were not read. Validation MAE in people:

| Horizon | Persistence | Mean, level (the current objective) | Poisson | Median, level | Median, change |
| --- | --- | --- | --- | --- | --- |
| 15 min | 0.374 | 0.568 | 0.527 | 0.435 | 0.398 |
| 30 min | 0.607 | 0.786 | 0.724 | 0.661 | 0.622 |
| 60 min | 0.970 | 1.021 | 0.914 | 0.926 | 0.878 |
| 1 day | 1.638 | 1.462 | 1.371 | 1.347 | 1.361 |
| Mean | 0.897 | 0.959 | 0.884 | 0.842 | 0.815 |

These numbers suggested the design of the Phase 2 count models, so validation results for it are slightly optimistic.

Since this date, `occupancy.experiments` scores validation only. Scoring on test needs `--final-test` with one model id, and is refused for a model that already has test results.

### Addition of 2026-12-25: details fixed during Phase 2

The rules above are unchanged. Everything here was fixed before the run it applies to.

- **Backtest horizons:** 15 min, 60 min and 1 day, to save computing time. The 30-minute horizon has validation scores but no significance test.
- **Backtest comparisons:** the best deep against the best classical model (H3); `CALENDAR_LAGS` against each new feature set, for the best classical algorithm (H4); the chosen model against persistence. Holm correction covers all 15 tests together.
- **The count rule is now applied by the service:** a model that does not beat persistence is stored with persistence as the served count (`count_method` in the response).
- **Recalibration of SolAce probabilities** was tried because the test year is known to be busier: zones were occupied 11.3% of the time in the validation year and 18.9% in the test year. **That knowledge comes from the test period** (scored before Phase 2), so this step was not motivated by training and validation data alone. Its rule: a logistic regression (intercept and slope on the logit) per horizon, both zones together, refitted at the start of each UTC day on the previous 56 days of out-of-fold predictions whose target step had ended. With under 28 days of history the probability is left as it is. It is judged on the backtest folds only, and adopted only if it lowers the Brier score at 2 or more of the 3 horizons and makes none clearly worse (Diebold-Mariano p < 0.05).

### Addition of 2026-12-26: rules for the comfort forecast (Phase 3)

Fixed before any Phase 3 model was trained or scored. The rules above are unchanged.

**Hypotheses**

| | Hypothesis | Comparison that decides it |
| --- | --- | --- |
| H6 | A forecast of future PMV beats "conditions stay the same" | The chosen model against persistence |
| H7 | HVAC state improves that forecast | `HISTORY_HVAC` against `HISTORY` |
| H8 | Predicted occupancy improves that forecast | `HISTORY_HVAC_OCCUPANCY_PREDICTED` against `HISTORY_HVAC_OCCUPANCY` |

**Metrics.** Primary: the mean absolute PMV error on occupied steps. Also reported: temperature error, humidity error, and how often the forecast is right about \|PMV\| > 0.5. PMV hides large temperature errors when conditions are far from the limit, so the temperature error is always shown beside it.

**Choosing.** The lowest mean validation PMV error on occupied steps over the four horizons, per building. The forecast is served only if it beats persistence on that number; otherwise persistence is served and labelled.

**Disclosure**

> Before Phase 3, an exploratory check used ROBOD training and validation data, resampled directly from the source files, with one seed. Test data were not read. Mean absolute PMV error on occupied validation steps:
>
> | Horizon | Persistence | Boosting, history only | + HVAC state and occupancy | + true future occupancy (upper bound) |
> |---|---|---|---|---|
> | 15 min | 0.024 | 0.021 | 0.021 | 0.021 |
> | 30 min | 0.039 | 0.034 | 0.034 | 0.034 |
> | 60 min | 0.062 | 0.048 | 0.050 | 0.049 |
> | 1 day | 0.115 | 0.118 | 0.120 | 0.119 |
>
> On this small dataset the forecast helped up to one hour, and HVAC state and occupancy added nothing, not even with perfect knowledge of future occupancy. SolAce has not been checked.

Before these rules were written, persistence alone was also scored on the validation periods of both buildings, to settle the definition of the measured PMV below. SolAce persistence: 0.039, 0.062, 0.099 and 0.239 at the four horizons. No model was trained.

**Details that would otherwise be open**

- **What is forecast:** the change in zone temperature, and in relative humidity where it is measured, from the issue step to the target step. One model per building, horizon and quantity, pooled over the zones, fitted on all training rows, occupied or not.
- **Occupied step:** someone was measured present at the target step. Rows need a measured temperature (and humidity, where the building has it) at the issue and at the target step. All models and persistence are scored on the same rows.
- **PMV of a forecast** uses the outdoor temperature at the issue time for clothing, for the model and for persistence alike. **The measured PMV** uses the outdoor temperature at the target time, as the zone score does. So part of every error is weather no method here knows. This definition reproduces the persistence column above.
- **Other PMV inputs** are the service's defaults (section 4). On SolAce, humidity is the default 50% in both the forecast and the measured PMV, so SolAce errors contain no humidity error.
- **Input groups** are added one at a time: `HISTORY`, `HISTORY_HVAC`, `HISTORY_HVAC_OCCUPANCY` (measured occupancy now and over the last hour), `HISTORY_HVAC_OCCUPANCY_PREDICTED` (S2's own forecast for the target step). A run with the true future occupancy is an upper bound; it can be neither chosen nor served.
- **Predicted occupancy as an input** is always made by an occupancy model fitted only on rows whose target lies before the block it predicts. The training period is cut into blocks of about three months; the first has no predictions and its values are missing. The occupancy model is the one Phase 2 chose. A building with fewer than 28 days of data before the first such block is too short, and the group is skipped there.
- **Algorithms:** ridge, random forest and XGBoost with the service's default settings, seed 42. There is no tuning.
- **SolAce evidence:** the rolling-origin backtest above (4 origins, seeds 42 to 44 where the algorithm is random), with the algorithm of the chosen model and all four horizons. Diebold-Mariano tests on daily mean PMV error over occupied steps; Holm correction over all 12 tests (H6 to H8, four horizons each). A hypothesis is **supported** only if the mean error over the horizons is lower and at least one horizon is significantly better (p < 0.05 after Holm) and none significantly worse.
- **ROBOD evidence:** whole validation days are resampled. It is weak, and is called weak.
- **A forecast is not a what-if.** The models learn from past operation, in which HVAC reacts to temperature. They say nothing about what a setpoint change would do; that is S4's task.

### Addition of 2026-12-26: design of the energy study (Phase 4)

Fixed before any simulation result of Phase 4 exists. The rules above are unchanged, H5 included.

**Disclosure**

> Before Phase 4, a rough prototype was run outside the repository on ROBOD: 61 complete room-days from the validation period, a two-node room model, setpoint 26 degC, air speed 0.2 m/s, constant efficiency, sensible cooling only, one parameter set per room type. Test-period occupancy and weather were not used. The same review also printed whole-file averages of ROBOD's cooling meter, which include December; no choice was based on them. Results for the medium-weight room:
>
> | Strategy | Energy, kWh | Occupied hours too warm |
> | --- | --- | --- |
> | Always on | 727 | 0.0 |
> | Timetable, 08:00 to 18:00 | 447 | 50.8 |
> | Rule: 5 people or more | 336 | 173.8 |
> | Current occupancy | 507 | 0.8 |
> | S2 forecast, 30 min ahead | 520 | 0.5 |
> | S2 forecast, 60 min ahead | 541 | 0.2 |
> | Perfect, 30 min ahead | 520 | 0.0 |
>
> Occupancy information saved about 30% against always on. Forecasting did not save energy against current occupancy: it used slightly more, because it cools before people arrive, and it slightly reduced the time too warm. Perfect forecasts showed the same. ROBOD's occupied periods are long (median about 10 hours), which leaves little to anticipate.

Also seen before this design was written: occupancy statistics, outdoor weather ranges and ROBOD's cooling meter, training and validation days only for the first two, training days only for the meter.

**Hypotheses.** H5 stays as written, and may well fail on ROBOD. Added:

| | Hypothesis |
| --- | --- |
| H9 | Control using occupancy information (current or predicted) uses less energy than a fixed setpoint, at equal comfort |
| H10 | The benefit of forecasting over current occupancy grows when the room or its equipment reacts more slowly |
| H11 | Anticipating departures (easing off before the room empties) saves energy without breaking the comfort limit |

**Data**

- **ROBOD:** validation days with complete occupancy and outdoor temperature: 5 for rooms 1 to 3, 23 for rooms 4 and 5; 61 room-days on 23 dates. Gaps split them into separate periods.
- **SolAce:** the validation year. Only days on which presence was measured all day (288) are scored; the other days are simulated but not scored. Settings are chosen on the last training year (2020-07-01 to 2021-07-01).
- **Warm-up, not scored:** the first day of each ROBOD period repeated 5 times; the 14 days before each SolAce period.

**Room model.** The conductances of the simple hourly method of ISO 13790 (5R1C), with one addition: a heat capacity for air and furniture. Without it the air would follow every control step at once, which matters for a study of switching. Time step 5 min, implicit. All quantities per m² of floor.

| Parameter | Value | Source |
| --- | --- | --- |
| Internal surfaces | 4.5 m²/m², 3.45 W/m²K to the air; 9.1 W/m²K to the mass | ISO 13790, as implemented in RC_BuildingSimulator (ETH Zurich) |
| Heat capacity light / medium / heavy | 110 / 165 / 260 kJ/m²K; mass area 2.5 / 2.5 / 3.0 m²/m² | ISO 13790, 12.3.1.2. The implementation confirms the medium class; light and heavy are cited from memory of the standard |
| Air and furniture | 10 kJ/m²K | ISO 52016-1 Table B.17, quoted in the UK Home Energy Model paper HEM-TP-07 |
| Split of internal gains | half to the air, the rest to surfaces and mass | ISO 13790 C.2, same implementation |
| SolAce floor area, height | 94.3 m², 2.52 m, half per zone | Florio et al., Energies 2022, 15, 793; the split is assumed |
| SolAce heat loss | opaque 0.41, windows 0.28 W/K per m² | From the monitored losses in the same paper (15.8 and 10.6 kWh/day in the heating season) at an assumed mean difference of 17 K |
| SolAce solar gains | 62.4 kWh/m² a year, spread in proportion to measured irradiance | Same paper (monitored) |
| SolAce ventilation | 0.15 m³/h m² infiltration, 0.43 m³/h m² plus 36 m³/h per person, 40% heat recovery | Same paper |
| SolAce people, lights, equipment | 2 people in the living zone, 1 in the office when present (assumed; the paper gives 3 for the unit); 9 W/m² lights when occupied, 1.6 W/m² always | Same paper |
| ROBOD floor area, height | **100 m² per room, 3 m: assumed.** The dataset gives no size | Also run with 200 m² |
| ROBOD envelope | window 0.2 m²/m², 2.8 W/m²K; wall 0.2 m²/m², 0.5 W/m²K; solar gain 0.024 m²/m² (g 0.4, vertical share 0.5, shading 0.6); infiltration 0.2 per hour; 36 m³/h per person | **Assumed**, typical of a shaded office |
| ROBOD people, lights, equipment | measured counts, lighting and plug power | ROBOD |
| Sensible heat per person | 75 W | ASHRAE Handbook Fundamentals, office work |

- **Equipment, sizing rule for every room:** the steady load at the 99% outdoor temperature, irradiance, people and internal gains of the training period with 24 °C inside, plus 15%; heating the same way at the 1% temperature without gains at 22 °C, plus 25% (oversizing of ASHRAE 90.1, Appendix G). ROBOD has no heating. SolAce's documented peak power (43 W/m² heating, 22 W/m² cooling) is run as a sensitivity.
- **Fast equipment:** heat goes to the air at once; the thermostat gives what is needed, up to the limit.
- **Slow equipment:** heat passes through a store with a time constant of 2 h (95% after 6 h; embedded surface systems take 1 to 9 h, Ning et al. 2017), then is split like internal gains. A proportional controller reaches full power at the setpoint and zero 1 K inside it.
- **Electricity:** cooling COP 4.0, heating COP 3.5, constant (assumed). Air: 1.5 kW per m³/s (EN 16798-3, category SFP 4) at 10 K, flow at least 30% of design while the room is conditioned, 0 to 100% otherwise. Water: 2% of the heat as pump power, same minimum. These minimum flows cost energy in every conditioned hour, so heat and electricity are both reported.
- **Humidity:** the measured moisture content (SolAce: 50% at the measured temperature) is kept for every strategy; relative humidity follows from the simulated temperature. **Moisture removal is left out for every strategy.** In Singapore it is a large part of the cooling load, so ROBOD's energy is sensible cooling only.
- **Room types:** light, medium, heavy, each fast and slow. **Main configuration:** ROBOD medium and fast, SolAce light (timber) and slow (radiant).

**Control.** One decision per 15-minute step, on completed steps only. Three states: comfort, ease, setback.

| Strategy | Decision |
| --- | --- |
| ALWAYS_ON | comfort always |
| TIMETABLE | comfort 08:00 to 18:00 local time, Monday to Friday |
| RULE_5 | setback below 5 people in the last step. "Reduce HVAC" has no size in Student 5's design; setback is assumed. Not for SolAce, which has no counts |
| CURRENT | comfort if occupied in the last completed step |
| CURRENT_HOLD | also for 1 hour after the last occupied step |
| S2_ARRIVALS | CURRENT, or presence predicted at any S2 horizon up to the lead |
| S2_FULL | setback if no horizon up to the lead predicts presence; ease if someone is predicted now but nobody at the lead; otherwise comfort |
| PERSISTENCE_FORECAST | S2_FULL's logic with "occupancy stays the same" |
| PERFECT_ARRIVALS, PERFECT_FULL | the same logic with the true future; upper bounds for this logic, not for every controller |

- **Setpoints** come from `comfort_range.comfortable_temperatures` and the bands of `constraints.py`, with the weather and moisture of the last completed step: warm end minus the margin for cooling, cool end plus the margin for heating. If the two do not overlap, the nearest end of the band is used. If the range is narrower than twice the margin, both setpoints move to its middle. **Ease** uses the ends without a margin. **Setback** is the 16 to 30 °C band.
- **Margin 0.5 K**, varied over 0, 0.25, 0.5, 0.75, 1.0 and 1.5 K.
- **Lead 30 min**, varied over 15, 30, 60. S2's 15-minute horizon is about the step that is starting (lead time 0). **Threshold 0.5** (`constraints.LIKELY`), varied over 0.3, 0.5, 0.7. All are reported.
- **Switching:** each state lasts at least 30 minutes, for every strategy.
- **Forecasts** are out of sample: `forward_presence` with the READY models' configuration. Validation uses models fitted on training data; the SolAce training year uses three-month blocks, each predicted by a model fitted on earlier data.
- **Comfort cases** of section 10: main (ROBOD 0.2 m/s, SolAce defaults), warmer (0.1 m/s; 0.7 clo), cooler (0.3 m/s; 1.1 met). The case applies to the setpoints and to the score.

**Metrics.** HVAC electricity (primary) and heat; occupied zone-hours with |PMV| > 0.5 as in the zone score (mean radiant equals air temperature), split into too warm and too cool; person-hours of discomfort (people × PPD / 100; for SolAce, occupied hours × PPD / 100); peak electric load; number of state changes. Also reported: the same hours with the model's operative temperature, since walls stay warm after a setback.

**Equal comfort**

- **Strict rule, which decides:** violation hours and discomfort hours are both no higher than the reference's.
- **Practical reading, reported beside it:** each is higher by at most 1% of the occupied hours (person-hours).
- **SolAce:** the candidate's margin is the one with the lowest energy that meets the strict rule on the training year, against the reference at 0.5 K; it is then scored on validation, where the rule must hold again. If no margin meets it, the strategy cannot match the reference, and the fixed settings are reported.
- **ROBOD** is too short to choose settings: fixed settings decide. The lowest matching energy on the validation days is shown as a description only.

**Planned tests**, for each building in its main configuration and main case, lead 30 min, threshold 0.5:

| | Comparison | Outcome |
| --- | --- | --- |
| H5 | S2_FULL against CURRENT | electricity |
| H9 | CURRENT against ALWAYS_ON | electricity |
| H10a | S2_ARRIVALS against CURRENT: violation hours avoided, slow minus fast equipment | hours |
| H10b | the same, heavy minus light room | hours |
| H11 | S2_FULL against S2_ARRIVALS | electricity |

- That is 10 tests. Whole days (ROBOD, 23 dates with all rooms of a date together) and whole ISO weeks (SolAce) are resampled 10,000 times; 95% intervals; two-sided bootstrap p-values, at least 1/10,000; Holm over the 10.
- **H5, H9, H11 are supported** only if electricity is lower with Holm p < 0.05 **and** the strict comfort rule holds. A significant saving that meets only the practical reading is called exactly that.
- **H10 is supported** if one of its tests is significant in the expected direction and the other is not significantly reversed.
- ROBOD evidence is weak whatever the p-value. More room types are not more evidence.

**Also reported, not tested:** every room type, equipment, case, lead and threshold; seasons for SolAce; the share of the possible gain, (S2 − CURRENT) / (PERFECT − CURRENT), or "no forecast could have helped here" if the perfect forecast gains nothing.

**Independent check.** EnergyPlus is not available as a package for this machine. A second model is written separately (one node, on/off equipment with hysteresis, 1-minute steps) and the ranking of the strategies is compared.

**Expected, written before any run**

1. CURRENT saves 20 to 40% against ALWAYS_ON on ROBOD and more on SolAce, where rooms are mostly empty, but has a little more discomfort at arrivals. So H9 probably fails the strict rule and meets the practical one on ROBOD.
2. H5 fails on both: preheating or precooling costs energy.
3. H10 holds for slow equipment. SolAce, with short visits and slow equipment, gains most from arrivals.
4. H11 saves very little: easing only uses the 0.5 K margin for half an hour.

## 9. Phase 2 results

**All numbers here are validation results (2026-12-25). Nothing was scored on test and no model was activated.** Defaults were used throughout, nothing was tuned. The models are in `ml.model`; the backtest with every scored prediction is in the artefact folder under `occupancy-comfort/backtests/`.

### Answers

| | Answer | Evidence |
| --- | --- | --- |
| H1 Presence models beat persistence | **SolAce: supported.** ROBOD: supported on the mean, weak evidence, not shown at 15 min | SolAce backtest: Brier −0.015, −0.049 and −0.060 at 15 min, 60 min and 1 day, Holm p < 1e-39. ROBOD: −0.018 on the mean [−0.024, −0.009]; at 15 min −0.003 [−0.006, +0.002] |
| H2 A count model beats persistence on MAE | **Supported on the mean, weak evidence. Not at 15 and 30 min** | ROBOD: −0.093 people [−0.145, −0.029] over 23 days, best of 27 configurations on the same days |
| H3 LSTM or GRU beats the best classical model | **Not supported** | SolAce backtest: the GRU is worse, +0.0010 at 15 min (Holm p 1e-10), +0.0005 at 60 min (0.061) and at 1 day (0.11) |
| H4 Temperature and holidays improve presence | **Not supported** on SolAce. ROBOD: temperature not supported (weak evidence), holidays not testable | SolAce backtest: every new input set is worse than `CALENDAR_LAGS` at every horizon |

### Chosen models (READY, not active)

| Building | Model | Presence | Count |
| --- | --- | --- | --- |
| SolAce | `701dc31e-2373-47f9-b3af-dc88391c833b` | random forest, `CALENDAR_LAGS` | none (no counts measured) |
| ROBOD | `050545f5-e809-4131-84c7-71967d8de879` | random forest, `CALENDAR_LAGS` | linear `two_stage`, served by the model |

Several SolAce models are within 0.0006 of the chosen one on this single split. The backtest separates it from the GRU only at 15 min; XGBoost was not backtested.

### SolAce presence, validation Brier score

| Algorithm | Inputs | 15 min | 30 min | 60 min | 1 day | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| *Persistence* | | 0.0526 | 0.0803 | 0.0990 | 0.1166 | 0.0871 |
| *Yesterday* | | 0.1165 | 0.1165 | 0.1165 | 0.1166 | 0.1165 |
| *Profile* | | 0.0710 | 0.0710 | 0.0710 | 0.0709 | 0.0710 |
| Random forest | `CALENDAR_LAGS` | 0.0382 | 0.0480 | 0.0511 | 0.0579 | 0.0488 |
| Random forest | `CALENDAR_HOLIDAYS` | 0.0384 | 0.0483 | 0.0514 | 0.0584 | 0.0491 |
| XGBoost | `CALENDAR_LAGS` | 0.0379 | 0.0486 | 0.0517 | 0.0584 | 0.0491 |
| GRU | `CALENDAR_LAGS` | 0.0392 | 0.0486 | 0.0512 | 0.0578 | 0.0492 |
| LSTM | `CALENDAR_LAGS` | 0.0391 | 0.0483 | 0.0517 | 0.0585 | 0.0494 |
| GRU | `WITH_TEMPERATURE` | 0.0393 | 0.0495 | 0.0514 | 0.0580 | 0.0495 |
| XGBoost | `WITH_TEMPERATURE` | 0.0389 | 0.0487 | 0.0524 | 0.0589 | 0.0497 |
| Random forest | `WITH_TEMPERATURE` | 0.0388 | 0.0489 | 0.0520 | 0.0593 | 0.0498 |
| LSTM | `WITH_TEMPERATURE` | 0.0394 | 0.0494 | 0.0522 | 0.0591 | 0.0500 |
| Random forest | `CALENDAR_HOLIDAYS_TEMPERATURE` | 0.0390 | 0.0493 | 0.0524 | 0.0596 | 0.0501 |
| GRU | `CALENDAR_HOLIDAYS` | 0.0397 | 0.0495 | 0.0533 | 0.0611 | 0.0509 |
| LSTM | `CALENDAR_HOLIDAYS` | 0.0398 | 0.0499 | 0.0542 | 0.0606 | 0.0511 |
| GRU | `CALENDAR_HOLIDAYS_TEMPERATURE` | 0.0398 | 0.0501 | 0.0534 | 0.0614 | 0.0512 |
| XGBoost | `CALENDAR_HOLIDAYS` | 0.0388 | 0.0493 | 0.0527 | 0.0640 | 0.0512 |
| XGBoost | `CALENDAR_HOLIDAYS_TEMPERATURE` | 0.0392 | 0.0494 | 0.0531 | 0.0634 | 0.0513 |
| LSTM | `CALENDAR_HOLIDAYS_TEMPERATURE` | 0.0397 | 0.0497 | 0.0548 | 0.0617 | 0.0514 |
| Linear | `CALENDAR_HOLIDAYS` | 0.0416 | 0.0537 | 0.0586 | 0.0647 | 0.0547 |
| Linear | `CALENDAR_HOLIDAYS_TEMPERATURE` | 0.0416 | 0.0538 | 0.0587 | 0.0648 | 0.0547 |
| Linear | `CALENDAR_LAGS` | 0.0416 | 0.0539 | 0.0588 | 0.0649 | 0.0548 |
| Linear | `WITH_TEMPERATURE` | 0.0417 | 0.0539 | 0.0588 | 0.0650 | 0.0548 |

### SolAce backtest

Four rolling origins, seeds 42, 43 and 44; Brier score, both zones together. The spread between seeds is at most 0.0004 for the GRU and 0.0001 for the forests.

| Model | 15 min | 60 min | 1 day |
| --- | --- | --- | --- |
| Random forest, `CALENDAR_LAGS` | 0.03750 | 0.05001 | 0.05702 |
| GRU, `CALENDAR_LAGS` | 0.03845 | 0.05046 | 0.05751 |
| Random forest, `CALENDAR_HOLIDAYS` | 0.03771 | 0.05051 | 0.05739 |
| Random forest, `WITH_TEMPERATURE` | 0.03819 | 0.05110 | 0.05848 |
| Random forest, `CALENDAR_HOLIDAYS_TEMPERATURE` | 0.03834 | 0.05160 | 0.05874 |
| *Persistence* | 0.05259 | 0.09901 | 0.11702 |

Difference from random forest with `CALENDAR_LAGS` (positive is worse), with Holm-corrected p over all 15 tests:

| Compared model | 15 min | 60 min | 1 day |
| --- | --- | --- | --- |
| GRU (H3) | +0.00095 (1e-10) | +0.00045 (0.061) | +0.00049 (0.11) |
| `CALENDAR_HOLIDAYS` (H4) | +0.00020 (0.028) | +0.00050 (0.042) | +0.00038 (0.52) |
| `WITH_TEMPERATURE` (H4) | +0.00069 (2e-10) | +0.00109 (1e-7) | +0.00146 (0.0005) |
| `CALENDAR_HOLIDAYS_TEMPERATURE` (H4) | +0.00084 (2e-11) | +0.00159 (4e-8) | +0.00173 (0.004) |
| *Persistence* | +0.01509 (1e-40) | +0.04900 (1e-48) | +0.06000 (3e-44) |

The models compared were chosen on the same validation year, so p-values are somewhat optimistic. The losses caused by the new inputs are small (0.5 to 3% of the Brier score) and significant, except holidays at 1 day.

**Why the new inputs probably did not help.** Holidays are few: SolAce has 4 weekday holidays in the validation year, and the lags already show an empty zone. In the training data, temperature carries almost no information on presence once the hour of the day is known (correlation −0.04 to +0.07); office warming at 06:00 follows the HVAC timetable on empty and occupied days alike. More columns then only add noise.

### ROBOD presence, validation Brier score

| Algorithm | Inputs | 15 min | 30 min | 60 min | 1 day | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| *Persistence* | | 0.0243 | 0.0451 | 0.0849 | 0.1120 | 0.0666 |
| *Yesterday* | | 0.1120 | 0.1120 | 0.1120 | 0.1120 | 0.1120 |
| *Profile* | | 0.0833 | 0.0831 | 0.0830 | 0.0959 | 0.0863 |
| Random forest | `CALENDAR_LAGS` | 0.0215 | 0.0340 | 0.0502 | 0.0889 | 0.0486 |
| Random forest | `WITH_SENSORS` | 0.0218 | 0.0340 | 0.0498 | 0.0893 | 0.0487 |
| Random forest | `WITH_TEMPERATURE` | 0.0247 | 0.0388 | 0.0551 | 0.0912 | 0.0524 |
| Linear | `CALENDAR_LAGS` | 0.0221 | 0.0369 | 0.0559 | 0.0977 | 0.0531 |
| Linear | `WITH_SENSORS` | 0.0237 | 0.0399 | 0.0590 | 0.0975 | 0.0550 |
| XGBoost | `WITH_SENSORS` | 0.0298 | 0.0432 | 0.0549 | 0.0942 | 0.0555 |
| Linear | `WITH_TEMPERATURE` | 0.0227 | 0.0381 | 0.0575 | 0.1053 | 0.0559 |
| XGBoost | `CALENDAR_LAGS` | 0.0314 | 0.0438 | 0.0573 | 0.0919 | 0.0561 |
| GRU | `WITH_SENSORS` | 0.0274 | 0.0448 | 0.0587 | 0.0988 | 0.0574 |
| LSTM | `CALENDAR_LAGS` | 0.0280 | 0.0464 | 0.0590 | 0.0965 | 0.0575 |
| LSTM | `WITH_SENSORS` | 0.0303 | 0.0459 | 0.0604 | 0.0955 | 0.0580 |
| GRU | `CALENDAR_LAGS` | 0.0270 | 0.0472 | 0.0617 | 0.0973 | 0.0583 |
| GRU | `WITH_TEMPERATURE` | 0.0286 | 0.0462 | 0.0630 | 0.0969 | 0.0587 |
| LSTM | `WITH_TEMPERATURE` | 0.0287 | 0.0499 | 0.0621 | 0.0956 | 0.0591 |
| XGBoost | `WITH_TEMPERATURE` | 0.0387 | 0.0497 | 0.0579 | 0.0993 | 0.0614 |

On ROBOD the deep models and XGBoost do not beat persistence at 15 min. Random forest with `CALENDAR_LAGS` against the others, mean over horizons, 95% interval from resampled whole days (negative favours it; weak evidence, 23 days):

| Against | Difference |
| --- | --- |
| Persistence | −0.0179 [−0.0239, −0.0091] |
| `WITH_SENSORS` | −0.0001 [−0.0020, +0.0023] |
| `WITH_TEMPERATURE` | −0.0038 [−0.0074, −0.0015] |
| Linear, `CALENDAR_LAGS` | −0.0045 [−0.0065, −0.0027] |
| GRU, `WITH_SENSORS` | −0.0088 [−0.0198, −0.0020] |

The holiday sets could not be tried on ROBOD: its 13 training days hold no public holiday.

### ROBOD counts, validation MAE in people

| Algorithm | Inputs, method | 15 min | 30 min | 60 min | 1 day | Mean | Served |
| --- | --- | --- | --- | --- | --- | --- | --- |
| *Persistence* | | 0.374 | 0.607 | 0.970 | 1.638 | 0.897 | |
| *Yesterday* | | 1.638 | 1.638 | 1.638 | 1.638 | 1.638 | |
| *Profile* | | 1.404 | 1.406 | 1.412 | 1.405 | 1.407 | |
| Linear | `CALENDAR_LAGS`, `two_stage` | 0.375 | 0.611 | 0.909 | 1.321 | 0.804 | model |
| XGBoost | `CALENDAR_LAGS`, `median_change` | 0.374 | 0.604 | 0.857 | 1.428 | 0.816 | model |
| GRU | `WITH_SENSORS`, `median_change` | 0.374 | 0.624 | 0.908 | 1.371 | 0.819 | model |
| Random forest | `CALENDAR_LAGS`, `median_change` | 0.398 | 0.606 | 0.920 | 1.369 | 0.823 | model |
| XGBoost | `CALENDAR_LAGS`, `median` | 0.436 | 0.658 | 0.913 | 1.307 | 0.829 | model |
| Linear | `CALENDAR_LAGS`, `median_change` | 0.374 | 0.607 | 0.957 | 1.400 | 0.834 | model |
| Linear | `CALENDAR_LAGS`, `median` | 0.374 | 0.607 | 0.957 | 1.400 | 0.834 | model |
| Random forest | `CALENDAR_LAGS`, `two_stage` | 0.442 | 0.656 | 0.951 | 1.348 | 0.849 | model |
| Random forest | `CALENDAR_LAGS`, `median` | 0.448 | 0.664 | 0.986 | 1.361 | 0.865 | model |
| XGBoost | `CALENDAR_LAGS`, `two_stage` | 0.457 | 0.677 | 0.923 | 1.410 | 0.867 | model |
| LSTM | `WITH_SENSORS`, `median_change` | 0.374 | 0.635 | 0.926 | 1.550 | 0.871 | model |
| XGBoost | `CALENDAR_LAGS`, `poisson` | 0.528 | 0.714 | 0.918 | 1.346 | 0.876 | model |
| LSTM | `CALENDAR_LAGS`, `median_change` | 0.374 | 0.652 | 0.926 | 1.573 | 0.881 | model |
| GRU | `CALENDAR_LAGS`, `median_change` | 0.374 | 0.649 | 0.954 | 1.549 | 0.882 | model |
| LSTM | `WITH_TEMPERATURE`, `median_change` | 0.374 | 0.672 | 0.973 | 1.522 | 0.885 | model |
| GRU | `WITH_TEMPERATURE`, `median_change` | 0.374 | 0.683 | 1.006 | 1.494 | 0.889 | model |
| XGBoost | `WITH_SENSORS`, `mean` | 0.507 | 0.737 | 0.935 | 1.435 | 0.904 | persistence |
| Random forest | `WITH_SENSORS`, `mean` | 0.504 | 0.717 | 0.973 | 1.422 | 0.904 | persistence |
| XGBoost | `CALENDAR_LAGS`, `mean` | 0.533 | 0.731 | 0.949 | 1.424 | 0.909 | persistence |
| Random forest | `CALENDAR_LAGS`, `mean` | 0.519 | 0.739 | 1.013 | 1.400 | 0.918 | persistence |
| Random forest | `CALENDAR_LAGS`, `poisson` | 0.509 | 0.745 | 1.021 | 1.407 | 0.921 | persistence |
| Random forest | `WITH_TEMPERATURE`, `mean` | 0.568 | 0.797 | 1.075 | 1.435 | 0.969 | persistence |
| Linear | `WITH_SENSORS`, `mean` | 0.495 | 0.753 | 1.063 | 1.572 | 0.971 | persistence |
| Linear | `CALENDAR_LAGS`, `mean` | 0.474 | 0.726 | 1.053 | 1.642 | 0.974 | persistence |
| XGBoost | `WITH_TEMPERATURE`, `mean` | 0.575 | 0.828 | 1.058 | 1.498 | 0.990 | persistence |
| Linear | `WITH_TEMPERATURE`, `mean` | 0.495 | 0.765 | 1.128 | 1.729 | 1.029 | persistence |
| Linear | `CALENDAR_LAGS`, `poisson` | 0.727 | 0.878 | 1.123 | 1.527 | 1.064 | persistence |

"Served" is the result of the serving rule. The objective was the problem: with the same inputs, every classical algorithm's `mean` method loses to persistence and its median methods win.

The chosen model against persistence:

| Horizon | Model MAE | Persistence MAE | Difference [95%, whole days] | RMSE, model / persistence | Coverage | Width |
| --- | --- | --- | --- | --- | --- | --- |
| 15 min | 0.375 | 0.374 | +0.002 [0.000, +0.004] | 0.91 / 0.91 | 90% | 1.5 |
| 30 min | 0.611 | 0.607 | +0.004 [−0.002, +0.014] | 1.32 / 1.32 | 93% | 3.0 |
| 60 min | 0.909 | 0.970 | −0.061 [−0.135, +0.028] | 1.67 / 1.91 | 90% | 3.9 |
| 1 day | 1.321 | 1.638 | −0.317 [−0.500, −0.110] | 2.36 / 3.18 | 90% | 5.1 |

- **Persistence is still better at 15 and 30 min**, by very little. The gain comes mostly from the 1-day horizon. The rule decides on the mean, so the model is served at all four horizons.
- Coverage scores each day with the errors of the other days only.
- The two stages of the count model use the linear algorithm, while presence uses the random forest. Near a probability of 0.5 the two can disagree, so a response may show a count of 0 with a presence probability just above 0.5 (0.4 to 2.4% of validation rows).

### Recalibration: tried, not adopted

Backtest folds of the chosen SolAce model (random forest, `CALENDAR_LAGS`), Brier score averaged over three seeds:

| Horizon | As it is | Recalibrated | Difference | p |
| --- | --- | --- | --- | --- |
| 15 min | 0.03750 | 0.03756 | +0.00006 | 0.004 |
| 60 min | 0.05001 | 0.05017 | +0.00016 | 0.0007 |
| 1 day | 0.05702 | 0.05725 | +0.00023 | 0.22 |

It is worse at every horizon, so the service has no recalibration code. The probabilities were already right on average in the validation year (mean prediction 0.110 to 0.114, occupied share 0.113), so there was nothing to correct. This does not show whether recalibration would help in a year that is busier than the training data.

### What did not work

- LSTM and GRU, holidays, temperature, and recalibration: no gain, as above.
- Poisson counts: better than `mean` for XGBoost only, and never better on the mean than the same algorithm's median methods.
- Any count model at 15 and 30 min: at best level with persistence.

## 10. Sensitivity of comfort to assumed inputs

No building dataset here measures air speed, clothing or activity, and SolAce has no humidity sensor. The service fills them with defaults: 0.1 m/s, clothing from the outdoor temperature, 1.2 met, 50% humidity. This section varies one of them at a time on measured temperatures, in occupied training and validation steps (ISO 7730). The service's defaults are unchanged.

**The answer depends more on these assumptions than on any model in this document.** With the defaults, ROBOD looks too warm 76% of the time and SolAce too cool 75% of the time.

### ROBOD (5,882 occupied steps, mean 27.4 °C, measured humidity)

| Assumption | Mean PMV | PMV > +0.5 | PMV < −0.5 | Within ±0.5 |
| --- | --- | --- | --- | --- |
| **Defaults** (0.1 m/s, outdoor model, 1.2 met) | +0.64 | 76.4% | 1.7% | 21.9% |
| Air speed 0.2 m/s | +0.45 | 51.0% | 3.4% | 45.6% |
| Air speed 0.3 m/s | +0.31 | 31.6% | 6.0% | 62.4% |
| Air speed 0.6 m/s | +0.02 | 11.5% | 10.3% | 78.2% |
| Clothing 0.5 clo | +0.74 | 82.7% | 1.0% | 16.3% |
| Clothing 0.6 clo | +0.98 | 91.9% | 0.3% | 7.7% |
| Clothing 0.7 clo | +1.11 | 94.5% | 0.2% | 5.3% |
| Activity 1.1 met | +0.55 | 64.1% | 2.5% | 33.4% |
| Activity 1.0 met | +0.47 | 54.0% | 4.0% | 42.0% |

The outdoor-temperature model gives 0.46 clo on average.

### SolAce (18,369 occupied steps, mean 22.3 °C, humidity assumed)

| Assumption | Mean PMV | PMV > +0.5 | PMV < −0.5 | Within ±0.5 |
| --- | --- | --- | --- | --- |
| **Defaults** (0.1 m/s, outdoor model, 1.2 met, 50%) | −0.83 | 1.0% | 75.0% | 24.0% |
| Air speed 0.2 m/s | −1.08 | 0.8% | 86.4% | 12.8% |
| Air speed 0.3 m/s | −1.27 | 0.7% | 92.0% | 7.4% |
| Air speed 0.6 m/s | −1.68 | 0.5% | 96.8% | 2.8% |
| Clothing 0.5 clo | −1.16 | 0.8% | 90.2% | 9.0% |
| Clothing 0.6 clo | −0.72 | 1.5% | 74.0% | 24.5% |
| Clothing 0.7 clo | −0.50 | 2.5% | 55.0% | 42.6% |
| Activity 1.1 met | −1.01 | 0.9% | 83.9% | 15.2% |
| Activity 1.0 met | −1.23 | 0.7% | 90.7% | 8.5% |
| Humidity 30% | −0.95 | 0.7% | 82.6% | 16.7% |
| Humidity 40% | −0.89 | 0.9% | 78.9% | 20.2% |
| Humidity 60% | −0.77 | 1.2% | 71.1% | 27.6% |

Humidity matters least. The outdoor-temperature model gives 0.59 clo on average. SolAce looks too cool mainly in summer (88.8% of occupied steps, against 48.0% in winter), when that model assumes light clothing in rooms at about 23 °C.

### Can ceiling-fan use be seen?

Yes. The database keeps each source column as its own point, so ceiling-fan energy can be told apart from the air-handling and fan-coil fans, although all are of type `fan_power`. **`data.py` averages points of one type**, so the difference is lost in `load_zones`.

Taking a fan as running when its energy is above the 95th percentile of empty steps, ceiling fans ran in 35% of occupied steps: 65% in room 1, 58% in room 2, 68% in room 3, 6% in room 4 and 40% in room 5. This shows use, not air speed: no measurement links the two.

### What people in similar buildings said

ASHRAE Database II, training and validation buildings only. PMV uses each record's own measured air speed, clothing and activity. The intervals resample whole buildings. A record exactly at a band edge counts in both bands.

- **Singapore alone is too small:** 236 complete votes from 2 air-conditioned buildings, 94% of them from one. No conclusion.
- **Air-conditioned buildings in tropical climates** (climate names starting with "tropical" or "wet equatorial") are enough: 5,478 complete votes from 49 buildings.

| Air temperature | Votes (buildings) | Mean vote | Mean PMV | PMV − vote (95% interval) | Median air speed |
| --- | --- | --- | --- | --- | --- |
| 20–24 °C | 2,579 (46) | −0.59 | −0.82 | −0.24 (−0.42 to −0.02) | 0.12 m/s |
| 24–26 °C | 2,169 (47) | −0.03 | −0.10 | −0.07 (−0.33 to 0.15) | 0.12 m/s |
| 26–29.5 °C (like ROBOD) | 782 (23) | +0.46 | +0.65 | +0.20 (−0.19 to 0.48) | 0.16 m/s |

In rooms as warm as ROBOD's, 44% of votes were above +0.5, while PMV said 64%, and 75% if 0.1 m/s is assumed instead of the measured speed. So such rooms do feel warm to many people, but 0.1 m/s probably overstates it. The interval includes zero, so the size of the overstatement is not established.

### Recommendation for Phase 4

For the author and guide to decide. Only the inputs named differ from today's defaults.

| Case | ROBOD | SolAce |
| --- | --- | --- |
| **Main** | Air speed 0.2 m/s | Today's defaults |
| Alternative 1, people feel warmer | Air speed 0.1 m/s (today's default) | Clothing 0.7 clo |
| Alternative 2, people feel cooler | Air speed 0.3 m/s | Activity 1.1 met |

- **ROBOD:** 0.2 m/s is the rounded median measured in warm tropical rooms (0.16 m/s), and ceiling fans ran in a third of occupied steps. It gives a mean PMV of +0.45 with 51% above +0.5, close to the votes in similar rooms (+0.46 and 44%).
- **SolAce:** nothing here supports another main value. It has no fan data, and no comparable votes were checked.
- **A Phase 4 saving should be reported for all three cases.** A saving that appears in only one of them depends on an assumption, not on control.

## 11. Phase 3 results

**All numbers here are validation results (2026-12-26). Nothing was scored on test and no model was activated.** The rules were fixed first (section 8). Defaults were used throughout; nothing was tuned. The runs, with every number, are in the artefact folder under `occupancy-comfort/comfort-forecast/`.

Every cell with two numbers is **PMV error / temperature error in K**, both mean absolute, on occupied steps.

### Answers

| | Answer | Evidence |
| --- | --- | --- |
| H6 A forecast of future PMV beats "conditions stay the same" | **SolAce: supported up to 60 min, not shown at one day.** ROBOD: supported on the mean, weak evidence, not at one day | SolAce backtest: PMV error −0.0055, −0.0109, −0.0214 at 15, 30, 60 min (Holm p < 1e-14); one day −0.0246, Holm p 0.38. ROBOD: mean −0.0053 [−0.0090, −0.0004], one day +0.0039 [−0.0077, +0.0193] |
| H7 HVAC state improves it | **SolAce: supported up to 60 min, small effect.** ROBOD: not shown | SolAce backtest: −0.0008, −0.0012, −0.0024 at 15, 30, 60 min (Holm p < 1e-3), one day −0.0024 (0.64); about 2% of the mean error. ROBOD: mean −0.0007 [−0.0017, +0.0003] |
| H8 Predicted occupancy improves it | **SolAce: not supported.** ROBOD: not testable | SolAce backtest: worse at every horizon, +0.0004 (Holm p 0.001) at 15 min, no significant difference at the others. ROBOD: too little training data; the true future occupancy gives no gain either |

### Chosen models (READY, not active)

| Building | Model | Algorithm and inputs | Mean PMV error | Persistence | Served by |
| --- | --- | --- | --- | --- | --- |
| ROBOD | `33af2550-5236-4b39-bf2d-cde61f86d499` | random forest, `HISTORY_HVAC` | 0.0547 | 0.0600 | model |
| SolAce | `bbaea95e-9fc2-4eb4-b461-b82170c75f40` | XGBoost, `HISTORY_HVAC` | 0.0934 | 0.1097 | model |

The model is served as a whole, by the rule fixed in section 8. On ROBOD this means it is also served at one day, where persistence was slightly better (0.1190 against 0.1151).

### ROBOD, validation

3,064 occupied rows at 15 to 60 min and 2,395 at one day, over 23 days or fewer.

| Input group | Algorithm | 15 min | 30 min | 60 min | 1 day | Mean PMV error | Mean K error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Persistence** | | 0.0236 / 0.064 | 0.0392 / 0.105 | 0.0624 / 0.166 | 0.1151 / 0.327 | 0.0600 | 0.165 |
| HISTORY | ridge | 0.0229 / 0.064 | 0.0389 / 0.108 | 0.0601 / 0.167 | 0.1268 / 0.357 | 0.0621 | 0.174 |
| HISTORY | random forest | 0.0196 / 0.055 | 0.0318 / 0.089 | 0.0498 / 0.139 | 0.1206 / 0.339 | 0.0555 | 0.156 |
| HISTORY | XGBoost | 0.0200 / 0.056 | 0.0328 / 0.091 | 0.0499 / 0.139 | 0.1190 / 0.333 | 0.0554 | 0.155 |
| + HVAC | ridge | 0.0225 / 0.063 | 0.0381 / 0.106 | 0.0589 / 0.163 | 0.1266 / 0.360 | 0.0615 | 0.173 |
| + HVAC | **random forest** | 0.0197 / 0.055 | 0.0317 / 0.089 | 0.0486 / 0.136 | 0.1190 / 0.335 | **0.0547** | 0.154 |
| + HVAC | XGBoost | 0.0199 / 0.056 | 0.0325 / 0.091 | 0.0497 / 0.138 | 0.1182 / 0.332 | 0.0551 | 0.154 |
| + occupancy now | ridge | 0.0225 / 0.063 | 0.0382 / 0.106 | 0.0587 / 0.163 | 0.1272 / 0.362 | 0.0617 | 0.173 |
| + occupancy now | random forest | 0.0197 / 0.055 | 0.0317 / 0.088 | 0.0489 / 0.137 | 0.1190 / 0.335 | 0.0548 | 0.154 |
| + occupancy now | XGBoost | 0.0201 / 0.056 | 0.0330 / 0.092 | 0.0505 / 0.141 | 0.1182 / 0.333 | 0.0554 | 0.155 |
| *upper bound: true future occupancy* | ridge | 0.0225 / 0.063 | 0.0382 / 0.106 | 0.0587 / 0.163 | 0.1270 / 0.361 | 0.0616 | 0.173 |
| *upper bound: true future occupancy* | random forest | 0.0197 / 0.055 | 0.0317 / 0.088 | 0.0489 / 0.137 | 0.1192 / 0.336 | 0.0549 | 0.154 |
| *upper bound: true future occupancy* | XGBoost | 0.0201 / 0.056 | 0.0327 / 0.091 | 0.0523 / 0.146 | 0.1182 / 0.332 | 0.0558 | 0.156 |

The group with predicted occupancy was skipped: ROBOD's training period is shorter than the 28 days it needs.

### SolAce, validation

About 7,600 occupied rows per horizon. No humidity is measured, so PMV uses 50% on both sides and these errors contain no humidity error.

| Input group | Algorithm | 15 min | 30 min | 60 min | 1 day | Mean PMV error | Mean K error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Persistence** | | 0.0383 / 0.108 | 0.0620 / 0.182 | 0.0983 / 0.306 | 0.2402 / 0.776 | 0.1097 | 0.343 |
| HISTORY | ridge | 0.0379 / 0.101 | 0.0619 / 0.168 | 0.0978 / 0.267 | 0.2244 / 0.720 | 0.1055 | 0.314 |
| HISTORY | random forest | 0.0331 / 0.086 | 0.0529 / 0.142 | 0.0812 / 0.223 | 0.2335 / 0.766 | 0.1002 | 0.304 |
| HISTORY | XGBoost | 0.0338 / 0.089 | 0.0525 / 0.142 | 0.0792 / 0.220 | 0.2189 / 0.719 | 0.0961 | 0.292 |
| + HVAC | ridge | 0.0369 / 0.098 | 0.0602 / 0.162 | 0.0947 / 0.256 | 0.2257 / 0.721 | 0.1044 | 0.309 |
| + HVAC | random forest | 0.0329 / 0.085 | 0.0528 / 0.141 | 0.0807 / 0.222 | 0.2229 / 0.724 | 0.0973 | 0.293 |
| + HVAC | **XGBoost** | 0.0329 / 0.086 | 0.0509 / 0.139 | 0.0764 / 0.213 | 0.2134 / 0.700 | **0.0934** | 0.284 |
| + occupancy now | ridge | 0.0374 / 0.099 | 0.0613 / 0.165 | 0.0969 / 0.261 | 0.2262 / 0.723 | 0.1054 | 0.312 |
| + occupancy now | random forest | 0.0329 / 0.086 | 0.0529 / 0.142 | 0.0809 / 0.223 | 0.2239 / 0.728 | 0.0977 | 0.294 |
| + occupancy now | XGBoost | 0.0330 / 0.088 | 0.0512 / 0.140 | 0.0766 / 0.213 | 0.2136 / 0.699 | 0.0936 | 0.285 |
| + predicted occupancy | ridge | 0.0369 / 0.098 | 0.0598 / 0.163 | 0.0935 / 0.258 | 0.2277 / 0.734 | 0.1045 | 0.313 |
| + predicted occupancy | random forest | 0.0331 / 0.086 | 0.0531 / 0.142 | 0.0809 / 0.223 | 0.2242 / 0.729 | 0.0978 | 0.295 |
| + predicted occupancy | XGBoost | 0.0333 / 0.088 | 0.0514 / 0.142 | 0.0770 / 0.216 | 0.2132 / 0.698 | 0.0937 | 0.286 |
| *upper bound: true future occupancy* | ridge | 0.0370 / 0.098 | 0.0603 / 0.163 | 0.0950 / 0.257 | 0.2278 / 0.731 | 0.1050 | 0.312 |
| *upper bound: true future occupancy* | random forest | 0.0329 / 0.086 | 0.0531 / 0.142 | 0.0807 / 0.223 | 0.2236 / 0.728 | 0.0976 | 0.294 |
| *upper bound: true future occupancy* | XGBoost | 0.0333 / 0.089 | 0.0515 / 0.145 | 0.0765 / 0.217 | 0.2135 / 0.698 | 0.0937 | 0.287 |

### SolAce backtest

Four origins inside the validation year (2021-07-01, 09-30, 12-30, 2022-03-31), three seeds, XGBoost, 7,532 to 7,675 occupied rows. PMV error / temperature error in K:

| | 15 min | 30 min | 60 min | 1 day |
| --- | --- | --- | --- | --- |
| Persistence | 0.0383 / 0.108 | 0.0620 / 0.182 | 0.0983 / 0.306 | 0.2405 / 0.777 |
| HISTORY | 0.0336 / 0.088 | 0.0523 / 0.142 | 0.0793 / 0.219 | 0.2182 / 0.718 |
| + HVAC (chosen) | 0.0328 / 0.086 | 0.0511 / 0.139 | 0.0769 / 0.213 | 0.2158 / 0.710 |
| + occupancy now | 0.0329 / 0.087 | 0.0514 / 0.140 | 0.0768 / 0.213 | 0.2148 / 0.707 |
| + predicted occupancy | 0.0332 / 0.088 | 0.0515 / 0.142 | 0.0771 / 0.215 | 0.2159 / 0.710 |

The spread between seeds is 0.0014 or less. Diebold-Mariano tests on daily means, Holm correction over all 12:

| Question | Horizon | Difference in PMV error | Of daily means | DM | p | Holm p | Days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H6 chosen − persistence | 15 | −0.0055 | −0.0057 | −9.66 | 3.9e-19 | 4.3e-18 | 268 |
| | 30 | −0.0109 | −0.0110 | −8.82 | 1.5e-16 | 1.5e-15 | 268 |
| | 60 | −0.0214 | −0.0237 | −9.86 | 9.6e-20 | 1.1e-18 | 268 |
| | 1440 | −0.0246 | −0.0145 | −1.79 | 0.075 | 0.38 | 264 |
| H7 HVAC − history | 15 | −0.0008 | −0.0008 | −6.31 | 1.2e-09 | 1e-08 | 268 |
| | 30 | −0.0012 | −0.0012 | −5.88 | 1.2e-08 | 9.9e-08 | 268 |
| | 60 | −0.0024 | −0.0021 | −4.50 | 1e-05 | 7.2e-05 | 268 |
| | 1440 | −0.0024 | −0.0022 | −1.41 | 0.16 | 0.64 | 264 |
| H8 predicted − occupancy now | 15 | +0.0004 | +0.0003 | 3.78 | 0.0002 | 0.0012 | 268 |
| | 30 | +0.0002 | +0.0001 | 1.35 | 0.18 | 0.64 | 268 |
| | 60 | +0.0003 | +0.0001 | 0.35 | 0.73 | 1 | 268 |
| | 1440 | +0.0011 | +0.0006 | 0.62 | 0.53 | 1 | 264 |

### Other measures of the chosen models

| | 15 min | 30 min | 60 min | 1 day |
| --- | --- | --- | --- | --- |
| ROBOD: right about \|PMV\| > 0.5, model / persistence | 97.7% / 96.7% | 96.4% / 94.8% | 94.1% / 91.5% | 91.2% / 90.9% |
| SolAce: the same | 97.5% / 97.3% | 96.0% / 95.2% | 93.7% / 92.3% | 85.1% / 83.2% |
| ROBOD: humidity error in % RH, model / persistence | 0.29 / 0.42 | 0.48 / 0.75 | 0.81 / 1.36 | 1.74 / 1.80 |

"Right about the limit" looks high for both methods because both buildings sit on one side of the limit most of the time with today's defaults (section 10).

### The endpoint

`POST /v1/comfort/forecast` joins the two forecasts with the limits of the zone and the allowed temperature range. On this laptop, five ROBOD zones at four horizons take about 1.2 s (median of 11 requests; 1.4 s the slowest), of which about 0.5 s is the occupancy forecast. Data are read once per request.

### What did not work

- **Occupancy as an input:** no gain with random forest or XGBoost, whether measured, predicted or known in advance. Knowing the true future occupancy changes the mean PMV error by 0.0004 at most against occupancy now, and never beats `HISTORY_HVAC` on the chosen algorithms. Ridge gains a little from it on SolAce, but stays far behind.
- **One day ahead:** on ROBOD no model beats persistence. On SolAce the error is lower, but the difference is not significant.
- **Ridge on ROBOD:** worse than persistence on the mean, because of the one-day horizon.
- **Predicted occupancy on ROBOD:** could not be tested, too little training data.

### Limits of these results

- **ROBOD is weak evidence:** 13 training days, 23 validation days at most, one semester.
- **The backtest repeats the choice made on the same validation year**, so its H6 result for the chosen model is somewhat optimistic. H7 and H8 compare fixed pairs.
- **The errors hold for the assumed clothing, air speed and activity.** These assumptions change PMV more than the forecast error does (section 10).
- **Weather is not forecast.** The outdoor temperature of the issue time stands in for that of the target time, in clothing too.
- **A forecast is not a what-if.** The allowed range says which temperatures are comfortable, not what a setpoint change would do.

## 12. Phase 4 results

*(Added 2026-12-26: section 13 adds a fairer timetable, day against night, milder setbacks and a more careful wording of H5 on SolAce.)*

Every saving here is **simulated**. No real building saved energy. Method and parameters: section 8, addition of 2026-12-26 (energy study), committed before any strategy was simulated. ROBOD: 61 room-days on 23 dates (27 September to 17 November 2021). SolAce: 288 days in 53 weeks (3 July 2021 to 30 June 2022). The test period was not read.

Recreate everything (about 3 minutes): `./infrastructure/scripts/run-ml.sh occupancy occupancy.energy_study`. It writes `results.json`, the daily values and the figures to `data/derived/occupancy-comfort/energy-study/<time>/`; the numbers below are from `20261226054501`, and an earlier run gave the same ones. The figures need the extra `study` (matplotlib).

### Answer to the research question

**Occupancy information reduces simulated HVAC electricity mainly by letting empty rooms drift, and knowing who is there now is enough for that.** Against a comfort setpoint kept day and night, control by current occupancy used 22% less in ROBOD (95% interval 18 to 25%) and 53% less in SolAce (48 to 57%). This is not free: people who arrive find a room that is still recovering. In ROBOD that costs 18 of 766 occupied hours, in SolAce 698 of 1,592, most of them too cold. So neither saving holds at equal comfort, and in SolAce the price is not acceptable with a setback down to 16 °C. **Forecasting did not save energy by itself; it buys back comfort.** In ROBOD, S2's forecast cut the hours outside the limit from 18 to 11 for 0.6% more electricity, and a perfect forecast to 0 for 1.1% more. The size of ROBOD's saving depends on the assumed fan: without a minimum air flow it is about 6%, not 22%.

### Hypotheses

Planned tests in the main configuration. Saving is electricity, positive in favour of the first strategy. Hours are extra occupied hours outside ±0.5, discomfort is extra person-hours × PPD (SolAce: occupied hours × PPD).

| | Building | Comparison | Margin | Saving, 95% interval | Extra hours outside | Extra discomfort | Holm p | Answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H5 | ROBOD | S2_FULL, CURRENT | 0.5 | −0.6% (−1.1 to −0.3) | −6.8 (−8.5 to −5.3) | −1.6 (−2.2 to −1.0) | 0.001 | **Not supported:** more energy, more comfort |
| | SolAce | | 0.75 | −2.2% (−3.5 to −1.1) | −43.5 (−63.5 to −24.0) | −7.7 (−14.0 to −1.7) | 0.002 | **Not supported**, but see "The margin" |
| H9 | ROBOD | CURRENT, ALWAYS_ON | 0.5 | +21.7% (18.2 to 25.3) | +17.8 (12.0 to 24.3) | +5.9 (3.6 to 8.5) | 0.001 | **Saves, but less comfortable** |
| | SolAce | | 0.5 | +52.9% (48.4 to 57.5) | +697.5 (516 to 887) | +203.6 (140 to 274) | 0.001 | **Saves, but less comfortable** |
| H11 | ROBOD | S2_FULL, S2_ARRIVALS | 0.5 | −0.1% (−0.1 to 0.0) | 0.0 | +0.2 (0.1 to 0.3) | 0.34 | **Not supported** |
| | SolAce | | 0.5 | +3.1% (2.2 to 4.2) | +10.0 (−1.8 to 23.3) | +8.1 (3.3 to 13.6) | 0.001 | **Saves, only at practically equal comfort** |

| H10: hours avoided by S2_ARRIVALS against CURRENT | Building | Slower | Quicker | Difference, 95% interval | Holm p | Answer |
| --- | --- | --- | --- | --- | --- | --- |
| H10a slow minus fast equipment | ROBOD | 6.5 | 6.8 | −0.3 (−4.3 to 4.0) | 1.0 | Not shown |
| | SolAce | 53.5 | 96.8 | −43.3 (−58.5 to −28.7) | 0.001 | **Reversed** |
| H10b heavy minus light room | ROBOD | 6.8 | 6.5 | +0.3 (0.0 to 0.8) | 1.0 | Not shown |
| | SolAce | 75.5 | 53.5 | +22.0 (1.5 to 44.0) | 0.16 | Not shown |

- **No margin made CURRENT as comfortable as ALWAYS_ON** in either building, by the strict or the practical rule. A tighter setpoint does not help someone who walks into a room that has drifted.
- **H10 is not supported.** Slow equipment does need more notice, but 15 to 45 minutes of it is too little, so the same forecast helps fast equipment more.

### Main case, fixed settings

ROBOD: medium room, air-based equipment. Occupied hours 766.

| Strategy | Electricity, kWh | Heat removed, kWh | Saving against always on | timetable | current | Too warm, h | Too cool, h | Discomfort, person-h | Changes per room-day | Peak, kW |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALWAYS_ON | 1,194 | 2,571 | 0 | −33.5% | −27.6% | 0.0 | 0 | 216.7 | 0.0 | 1.99 |
| TIMETABLE | 895 | 2,342 | 25.1% | 0 | 4.4% | 265.8 | 0 | 529.8 | 2.0 | 2.67 |
| RULE_5 | 821 | 2,188 | 31.2% | 8.2% | 12.3% | 382.0 | 0 | 554.9 | 3.5 | 3.31 |
| CURRENT | 936 | 2,407 | 21.7% | −4.6% | 0 | 17.8 | 0 | 222.5 | 2.3 | 2.78 |
| CURRENT_HOLD | 962 | 2,431 | 19.5% | −7.5% | −2.8% | 14.8 | 0 | 220.7 | 2.1 | 2.62 |
| PERSISTENCE_FORECAST | 936 | 2,407 | 21.7% | −4.6% | 0 | 17.8 | 0 | 222.5 | 2.3 | 2.78 |
| S2_ARRIVALS | 941 | 2,415 | 21.2% | −5.2% | −0.6% | 11.0 | 0 | 220.8 | 2.6 | 2.79 |
| S2_FULL | 942 | 2,414 | 21.1% | −5.3% | −0.6% | 11.0 | 0 | 221.0 | 2.9 | 2.79 |
| PERFECT_ARRIVALS | 946 | 2,418 | 20.8% | −5.7% | −1.1% | 0.0 | 0 | 216.7 | 2.2 | 2.59 |
| PERFECT_FULL | 946 | 2,413 | 20.8% | −5.7% | −1.1% | 0.0 | 0 | 217.1 | 3.3 | 2.61 |

SolAce: light room, radiant equipment. Occupied hours 1,592. RULE_5 needs counts, which SolAce does not have.

| Strategy | Electricity, kWh | Heat and cold, kWh | Saving against always on | timetable | current | Too warm, h | Too cool, h | Discomfort, h | Changes per zone-day | Peak, kW |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALWAYS_ON | 2,328 | 7,389 | 0 | −56.1% | −112.3% | 0.0 | 0.5 | 85.9 | 0.0 | 0.96 |
| TIMETABLE | 1,491 | 5,015 | 35.9% | 0 | −36.0% | 10.5 | 624.3 | 258.7 | 1.4 | 0.96 |
| CURRENT | 1,097 | 3,732 | 52.9% | 26.5% | 0 | 44.5 | 653.5 | 289.5 | 4.8 | 0.96 |
| CURRENT_HOLD | 1,262 | 4,258 | 45.8% | 15.4% | −15.1% | 30.3 | 517.8 | 224.7 | 2.5 | 0.96 |
| PERSISTENCE_FORECAST | 1,097 | 3,732 | 52.9% | 26.5% | 0 | 44.5 | 653.5 | 289.5 | 4.8 | 0.96 |
| S2_ARRIVALS | 1,125 | 3,819 | 51.7% | 24.6% | −2.5% | 43.8 | 600.8 | 275.2 | 4.0 | 0.96 |
| S2_FULL | 1,089 | 3,696 | 53.2% | 27.0% | 0.7% | 47.5 | 607.0 | 283.3 | 3.6 | 0.96 |
| PERFECT_ARRIVALS | 1,194 | 4,046 | 48.7% | 19.9% | −8.9% | 22.5 | 515.8 | 228.7 | 3.3 | 0.96 |
| PERFECT_FULL | 1,150 | 3,889 | 50.6% | 22.9% | −4.9% | 23.3 | 522.3 | 234.5 | 5.9 | 0.96 |

- Peak is the mean over the rooms of each room's highest quarter-hour.
- **RULE_5 and TIMETABLE look cheapest on ROBOD because people sit in warm rooms:** 382 and 266 of 766 occupied hours. Rooms are used by fewer than 5 people, and at night.
- **By season (SolAce, CURRENT against ALWAYS_ON):** winter 44%, spring 65%, summer 51%, autumn 54%. In winter 288 of 394 occupied hours are too cold; in summer 28 of 293 are outside the limit.

### Energy against discomfort

`energy-against-discomfort.svg` shows each strategy over the six margins. On ROBOD the occupancy-based strategies lie almost on top of each other, far below ALWAYS_ON. On SolAce a better forecast moves the line to less discomfort, not to less energy.

**The margin.** The equal-comfort rule lets a candidate give up some of its comfort margin while the reference keeps 0.5 K. With that freedom S2_ARRIVALS, not a planned test, saves 5.0% (3.4 to 6.9) against CURRENT on SolAce: margin 0 K chosen on the training year, and on validation still fewer hours outside (−56.5) and less discomfort (−7.2). S2_FULL just missed the rule at margin 0 on the training year; on validation it would have met it and saved 6.2%. At the **same** margin, S2_ARRIVALS always costs energy (1.9% more at 0 K, 2.5% at 0.5 K). So the gain is comfort that can be traded for energy, not energy saved by the forecast. It appears with radiant equipment only; with fast equipment on SolAce it costs 1.5 to 2.2% in every case.

### Other room types and comfort cases

| Saving of CURRENT against ALWAYS_ON, range over light, medium and heavy rooms | Main | Warmer | Cooler |
| --- | --- | --- | --- |
| ROBOD, fast | 21.2 to 22.4% | 21.1 to 22.3% | 21.2 to 22.4% |
| ROBOD, slow | 7.1 to 8.1% | 7.2 to 8.2% | 7.0 to 7.9% |
| SolAce, fast | 62.5 to 63.2% | 62.6 to 63.2% | 63.0 to 63.4% |
| SolAce, slow | 49.4 to 52.9% | 47.5 to 52.4% | 52.3 to 54.6% |

- **The conclusions do not depend on the comfort case.** The heat a room needs changes for all strategies together.
- **H9:** CURRENT is less comfortable than ALWAYS_ON in all 36 combinations. One of them (ROBOD, heavy, slow, cooler) meets the practical reading.
- **H5:** S2_FULL uses more energy than CURRENT at the chosen margin in 35 of 36 combinations; the exception, SolAce medium, slow, warmer, is +0.6% with an interval of −0.2 to 1.5.

### When a forecast helps

Share of the hours outside the limit that a perfect arrivals forecast avoids and S2 also avoids, main room type:

| Horizon used | ROBOD fast | ROBOD slow | SolAce fast | SolAce slow |
| --- | --- | --- | --- | --- |
| 15 min | 2.0 of 17.8 h (11%) | 0.0 of 7.8 h (0%) | 16.8 of 208.5 h (8%) | 10.0 of 89.5 h (11%) |
| 30 min | 6.8 of 17.8 h (38%) | 6.5 of 12.8 h (51%) | 96.8 of 306.5 h (32%) | 53.5 of 159.8 h (33%) |
| 60 min | 12.3 of 17.8 h (69%) | 13.5 of 16.5 h (82%) | 155.5 of 391.5 h (40%) | 110.2 of 267.8 h (41%) |

For **energy at the same settings, no arrival forecast could have helped here:** the perfect one uses more than CURRENT at every horizon, in both buildings, every room type and every comfort case. Easing off with perfect knowledge of the next 15 minutes gains 0.2% on ROBOD's main case.

What happens in the first 2 hours of a visit (SolAce, fast equipment, mean hours outside the limit per arrival):

| Empty before the arrival | Arrivals | CURRENT | S2, 30 min | S2, 60 min | Perfect, 60 min | Announced by S2 at 30 / 60 min |
| --- | --- | --- | --- | --- | --- | --- |
| under 1 h | 664 | 0.33 | 0.21 | 0.17 | 0.05 | 48% / 60% |
| 1 to 4 h | 316 | 0.32 | 0.29 | 0.28 | 0.06 | 2% / 3% |
| 4 to 12 h | 195 | 0.48 | 0.46 | 0.42 | 0.18 | 5% / 15% |
| over 12 h | 297 | 0.48 | 0.47 | 0.42 | 0.30 | 6% / 28% |

- **S2 helps after short breaks,** where it mostly says "they will be back". That is close to holding the setpoint: CURRENT_HOLD also avoids those hours, at a higher cost (SolAce 15%).
- **S2 misses the arrivals that matter most.** After a long absence the room has drifted furthest, and S2 announces 6% of those at 30 minutes. In the SolAce office it announced none, so S2_ARRIVALS equals CURRENT there.
- **ROBOD is easier:** S2 announces 52% (30 min) and 89% (60 min) of the 44 arrivals after 4 to 12 empty hours. Its days are regular.
- **Slow equipment needs more than an hour.** After more than 12 empty hours, SolAce's radiant rooms stay outside for 0.55 h per arrival even with a perfect 60-minute forecast (0.67 h without). The one-day forecast would be the natural source for such a start; it was not tried.
- **A lower threshold buys more comfort.** At 0.3 instead of 0.5, 30 min, SolAce avoids 107 h instead of 54 h for 5.1% instead of 2.5% more electricity; ROBOD 12.8 instead of 6.8 h for 2.5% instead of 0.6%. At 0.7 S2_FULL saves 7.8% on SolAce, by leaving people outside the limit for 26 h more.

### Is the simulator right?

- **Checks before any comparison:** the energy balance closes to 1e-9 of the turnover; a steady state matches a hand calculation; a free room approaches outdoor temperature with the expected time constant; half the time step changes energy by less than 1%; insulation, setback and efficiency act in the right direction; the limits hold.
- **SolAce against its meters** (training days, 22 °C, heating below 11 °C and cooling above 15 °C daily mean, as documented): 38 to 45 kWh/m² heating a year against 41.5 measured, 24 to 29 cooling against 20.5 measured.
- **ROBOD's meter exists.** `chilled_water_energy` is thermal cooling energy per room, in kWh per 5 minutes; the mapping is right, and S4's document, which says ROBOD has no HVAC meter, is wrong. No two rooms share a series. Over 13 training days, simulated cooling at the measured room temperature and running hours is of the right order only: the meter shows 0.7 to 5.9 times as much, depending on the room. Within the running hours the two do not follow each other (correlation −0.14 to 0.31). Floor areas are unknown and the meter includes moisture removal and fresh air. **So no claim is made that ROBOD's simulated energy is realistic.**

### Independent check

EnergyPlus is not installed. `second_model.py` is a separate, simpler model: one temperature for air and mass, on/off equipment, 1-minute steps. Pairs closer than 1% in either model are not compared.

| Main configuration | Kendall tau: electricity | hours outside | discomfort | Reversed pairs |
| --- | --- | --- | --- | --- |
| ROBOD, medium, fast | 0.82 | 0.95 | 0.95 | none |
| SolAce, light, slow | 0.89 | 0.77 | 1.00 | hours outside: TIMETABLE against both S2 strategies |

- **Confirmed:** occupancy control uses less than always on, an arrival forecast does not use less than current occupancy, and forecasts reduce the hours outside. No electricity pair among these strategies is reversed in any of the 12 room and equipment combinations.
- **Not robust:** the place of TIMETABLE. In heavy ROBOD rooms the second model makes it dearer than CURRENT instead of cheaper. In SolAce its hours outside change place with those of other strategies in most room types. In seven combinations CURRENT_HOLD or CURRENT also swaps place with a forecasting strategy on comfort.
- **The size is not robust on ROBOD:** 4% saving against always on in the second model, 22% in the first. The second model's fan stops when cooling stops; the first keeps 30% flow all night. The heat removed falls by only 6%.
- On SolAce the saving is 54% in the second model and 53% in the first. With fast equipment the fan matters there too: 38 to 43% against 62 to 63%.

### Assumptions that matter most

| Assumption | Effect |
| --- | --- |
| Fan keeps 30% flow while a room is conditioned (section 8) | ROBOD's saving falls from 22% to about 6% without it |
| Setback to 16 and 30 °C (S2's existing band) | Causes most of SolAce's cold hours; a milder setback was not tried |
| Mean radiant temperature equals air temperature (S2's zone score) | With the model's own operative temperature, ROBOD has 78.5 h too warm under ALWAYS_ON and 241.5 h under CURRENT, instead of 0 and 17.8 |
| Slow equipment, 2 h store (Ning et al. 2017) | SolAce's emitters are not documented. With fast equipment the saving is 62% |
| ROBOD floor area 100 m², envelope assumed | With 200 m²: 24.4% instead of 21.7%, same ranking of the occupancy-based strategies |
| SolAce equipment sized by rule | With its documented peak power: 52.2% instead of 52.9%, 141 h too warm even under ALWAYS_ON |

### What did not work, and limits

- **Expectations against results.** Wrong: ROBOD's CURRENT does not meet even the practical comfort reading, and slow equipment gains less from forecasts, not more. Right: H5 fails, and easing off saves little.
- **Moisture removal is left out** for every strategy. It is a large part of Singapore's cooling, and it would also change with ventilation and running hours.
- **ROBOD is weak evidence:** 23 weekdays, and its settings are fixed, not chosen. A p-value of 0.001 there reflects consistent days, not many of them.
- **SolAce's forecasts and margins were chosen on data before validation, but S2's algorithm was selected on this validation year** (section 9), so its forecasts are slightly optimistic.
- **One building model per dataset, constant efficiency, no heat exchange between rooms, no predictive optimisation.** The perfect strategies are upper bounds for these rules, not for every controller. H11 tested one gentle way to ease off.
- **The tables by arrival, by threshold and "The margin" are exploratory.**

### For Student 5

- **Default: control by current occupancy, plus S2's arrival forecast where the measured cost in comfort matters.** Do not use "fewer than 5 people, reduce HVAC" as a baseline that keeps comfort: it leaves people too warm for half of the occupied hours on ROBOD.
- **Rooms with regular days, air-based equipment:** start before a predicted arrival, 60-minute horizon, threshold 0.5. On ROBOD this avoids 12 of 18 hours for 2.5% more electricity.
- **Radiant or slow rooms:** an hour is not enough. Use a milder setback or an earlier start; both need a new study.
- **Do not ease off on a predicted departure** as a way to save: it saves 0 to 3% and costs some comfort.
- **S2 fields needed:** `presence_prob` at 15, 30 and 60 minutes and the measured presence of the last completed step from the occupancy prediction; `t_min_degc` and `t_max_degc` of the allowed range from `POST /v1/comfort/forecast`; the setback band from `comfort/constraints`.
- These are results of a simulation. The agent must not quote them as savings of a real building.

## 13. Additions to the energy study (Phase 5, exploratory)

Added 2026-12-26, **after** the results of section 12 were known. Nothing here is a planned test, and nothing in sections 8 and 12 is changed: the planned study was run again after this code was added and gave the same daily values and results exactly. Every saving is **simulated**. Same rooms, days and main configurations as section 12; margin 0.5 K for every strategy; intervals over whole days (ROBOD) or ISO weeks (SolAce), without correction for the number of comparisons. The test period was not read.

Recreate (about 100 seconds): `./infrastructure/scripts/run-ml.sh occupancy occupancy.study_additions`. Numbers: `data/derived/occupancy-comfort/energy-study-additions/20261226100545/results.json`.

An independent review of Phase 4 rebuilt the study from the raw files, got the same numbers, and asked for the points below.

### A fairer timetable

TIMETABLE (08:00 to 18:00) ends hours before ROBOD's rooms empty, and ALWAYS_ON cools all night. A sensible operator does neither.

| Added strategy | Rule |
| --- | --- |
| TIMETABLE_7_22 | Comfort 07:00 to 22:00, Monday to Friday |
| TIMETABLE_TRAINED | Per zone, Monday to Friday: from 30 minutes before the first to the end of the last occupied step measured on any training weekday |
| TIMETABLE_TYPICAL | The same with the 5th and 95th percentile of the occupied steps |

- **Weekends:** setback, as in TIMETABLE. ROBOD has no weekend day. SolAce's zones are occupied 1 to 2% of the time at weekends.
- **No clear pattern:** the window is never wrapped across midnight, so a zone seen in use both just after and just before midnight gets the whole weekday, as does a zone never seen in use. This happens in ROBOD's room 4 (used until after 02:00) and in **both SolAce zones**, where two years contain a few steps at every hour. There, TIMETABLE_TRAINED means "comfort all week, setback at weekends".
- **TIMETABLE_TYPICAL is our own addition**, because the literal rule tells nothing about a SolAce with an ordinary timetable.

| | Building | Electricity, kWh | Saving against always on, 95% interval | Hours outside | Discomfort |
| --- | --- | --- | --- | --- | --- |
| TIMETABLE (planned) | ROBOD | 895 | 25.1% (23.4 to 26.6) | 265.8 | 529.8 |
| TIMETABLE_7_22 | | 995 | 16.7% (15.6 to 17.6) | 82.8 | 258.6 |
| TIMETABLE_TRAINED | | 1,064 | 10.9% (9.6 to 12.0) | 0.2 | 216.8 |
| TIMETABLE_TYPICAL | | 960 | 19.6% (18.1 to 21.0) | 63.5 | 235.9 |
| CURRENT | | 936 | 21.6% (18.2 to 25.3) | 17.8 | 222.5 |
| TIMETABLE (planned) | SolAce | 1,491 | 35.9% (33.3 to 38.8) | 634.8 | 258.7 |
| TIMETABLE_7_22 | | 1,679 | 27.9% (25.3 to 30.6) | 459.2 | 191.5 |
| TIMETABLE_TRAINED | | 1,928 | 17.2% (14.6 to 20.0) | 57.0 | 103.2 |
| TIMETABLE_TYPICAL | | 1,650 | 29.1% (26.7 to 31.7) | 457.0 | 192.6 |
| CURRENT | | 1,097 | 52.9% (48.4 to 57.5) | 698.0 | 289.5 |

The review's own trained timetable used 1,079 kWh (9.7%) and 0 hours; its exact window is not known, and the small difference does not change the reading. CURRENT's 21.6% here and 21.7% in section 12 are the same number, 21.65.

Against TIMETABLE_TRAINED:

| | ROBOD: saving | extra hours outside | extra discomfort | SolAce: saving | extra hours outside | extra discomfort |
| --- | --- | --- | --- | --- | --- | --- |
| CURRENT | 12.1% (8.9 to 15.9) | +17.5 (11.8 to 24.0) | +5.7 | 43.1% (38.5 to 47.9) | +641 (482 to 808) | +186 |
| S2_ARRIVALS | 11.5% (8.5 to 15.2) | +10.8 (5.2 to 17.0) | +4.0 | 41.7% (37.2 to 46.4) | +588 (443 to 739) | +172 |
| S2_FULL | 11.5% (8.5 to 15.1) | +10.8 (5.2 to 17.0) | +4.2 | 43.5% (38.9 to 48.3) | +598 (447 to 756) | +180 |
| PERFECT_ARRIVALS | 11.1% (8.0 to 15.0) | −0.2 (−0.8 to 0.0) | −0.2 | 38.1% (33.8 to 42.7) | +481 (354 to 618) | +126 |

- **Against a timetable that keeps people comfortable, occupancy control saves about half as much on ROBOD: 12% instead of 22%,** and still not at equal comfort.
- **On ROBOD a perfect arrivals forecast would save 11% at equal comfort.** S2's forecast reaches the energy, but leaves 11 hours outside.
- **Against a timetable with some discomfort, CURRENT is better on both counts on ROBOD:** 5.9% (2.6 to 9.9) less electricity than TIMETABLE_7_22 and 65 fewer hours outside. Against TIMETABLE_TYPICAL the comfort gain holds (46 fewer hours), the saving is not shown (2.5%, −0.7 to 6.6).
- **On SolAce no occupancy-based strategy is as comfortable as any of the three added timetables;** each trades comfort for energy. Against the planned 08:00 to 18:00 only CURRENT_HOLD and the perfect forecasts are more comfortable, and they also use less.

### Day against night

Electricity used and saved against ALWAYS_ON, 07:00 to 22:00 local time and the rest:

| | Part | ALWAYS_ON, kWh | CURRENT, kWh | Saving | Share of the whole saving | S2_ARRIVALS |
| --- | --- | --- | --- | --- | --- | --- |
| ROBOD | 07:00 to 22:00 | 851 | 850 | 0.1% (−3.5 to 4.5) | 0% | −0.6% (−4.1 to 3.5) |
| | night | 344 | 86 | 75.0% (70.1 to 79.1) | 100% | 75.2% |
| SolAce | 07:00 to 22:00 | 1,488 | 856 | 42.5% (37.5 to 47.8) | 51% | 41.2% (36.3 to 46.4) |
| | night | 840 | 241 | 71.3% (65.5 to 77.6) | 49% | 70.3% |

- **ROBOD's whole saving comes from the night.** By day the rooms are mostly in use, and what is saved in the gaps is spent on cooling down what warmed up overnight: the heat removed by day is 10.6% higher than under ALWAYS_ON. Switching off at night needs no occupancy model, only the knowledge that the room is empty.
- **SolAce saves in both parts,** because its zones are empty most of the day as well.

### A milder setback

The planned 16 to 30 °C lets a room drift far. Two milder bands, same strategies (all of them are in the result file):

| Setback | Strategy | ROBOD: saving | hours outside | discomfort | SolAce: saving | hours outside | discomfort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 to 30 °C | CURRENT | 21.6% (18.2 to 25.3) | 17.8 | 222.5 | 52.9% (48.4 to 57.5) | 698 | 289.5 |
| | S2_ARRIVALS | 21.2% | 11.0 | 220.8 | 51.7% | 645 | 275.2 |
| | PERFECT_ARRIVALS | 20.8% | 0.0 | 216.7 | 48.7% | 538 | 228.7 |
| 18 to 28 °C | CURRENT | 19.1% (16.5 to 21.6) | 17.8 | 218.6 | 45.7% (40.9 to 50.7) | 607 | 213.7 |
| | S2_ARRIVALS | 18.7% | 11.0 | 217.9 | 44.7% | 566 | 205.8 |
| | PERFECT_ARRIVALS | 18.4% | 0.0 | 216.7 | 42.1% | 468 | 175.6 |
| 20 to 27 °C | CURRENT | 16.1% (13.8 to 18.2) | 0.0 | 217.0 | 37.5% (32.5 to 42.7) | 424 | 142.4 |
| | S2_ARRIVALS | 15.8% | 0.0 | 216.9 | 36.6% | 404 | 139.2 |
| | PERFECT_ARRIVALS | 15.4% | 0.0 | 216.7 | 34.5% | 308 | 124.3 |

ALWAYS_ON: ROBOD 0 h and 216.7, SolAce 0.5 h and 85.9.

- **20 to 27 °C gives up about a quarter of ROBOD's saving and removes every hour outside the limit;** discomfort is 0.3 person-hours higher, so the strict rule is missed and the practical one met. The reason is simple: the comfort limit lies just above 27 °C. In the warmer comfort case (air speed 0.1 m/s) 3.2 hours remain.
- **On SolAce it gives up 15 percentage points of 53 and avoids 39% of the hours outside.** 424 of 1,592 occupied hours are still too cold. A perfect 30-minute forecast leaves 308.
- **A forecast matters less with a milder setback:** S2_ARRIVALS avoids 53 hours at 16 to 30 °C and 19 at 20 to 27 °C on SolAce, 7 and 0 on ROBOD.
- **On ROBOD the heat removed falls by only 1.3% at 20 to 27 °C.** Nearly all of that saving is the assumed fan, which stops during a setback. A building whose fan runs anyway would save almost nothing.
- **RULE_5 too has no hour outside the limit at 27 °C on ROBOD** (382 at 30 °C). It still has the second-highest discomfort of all strategies (233.1 against 217.0 for CURRENT), so the advice of section 12 stands, with less at stake.

**Cautious recommendation:** where people must find a comfortable room, start with 20 to 27 °C and widen it only with evidence from the real building. This was seen on validation data, in one simulator, with one building per climate. **It is a starting point, not a proven optimum.** `constraints.py` still answers 16 to 30 °C for an empty zone: that band is part of the contract and is the widest allowed, not a target.

### H5 on SolAce, worded more carefully

The answer stays **not supported**, but "forecasting uses more energy" is too strong for SolAce:

| S2_FULL against CURRENT, SolAce | Saving | Extra hours outside |
| --- | --- | --- |
| Planned test: S2_FULL at the margin chosen on training (0.75 K), CURRENT at 0.5 K | −2.2% (−3.5 to −1.1) | −43.5 |
| Both at 0.5 K | +0.7% (−0.3 to +1.8) | −43.5 |

**There is no demonstrated saving on SolAce, and no demonstrated extra use either:** the sign depends on the margin. At the same margin, over all six margins tried, the difference lies between −0.5% and +0.7% and every interval includes zero, with 39 to 44 fewer hours outside. On ROBOD, S2_FULL uses 0.6 to 0.7% more at every margin, and every interval excludes zero.

### SolAce's equipment, corrected

Added 2026-12-26. Section 12 says that SolAce's emitters are not documented. **That is not quite right.** Table 1 of the dataset paper (Heer et al. 2024, doi 10.1038/s41597-024-03292-2) lists "ceiling heating/cooling" for SolAce. So the choice of a radiant system fits. What the paper does not say is how fast the ceiling responds. The 2-hour delay remains an assumption, and a light ceiling panel may respond faster. The planned study also ran with fast equipment (saving about 62% instead of 53%). No result was changed. The same table gives a total area of 103 m²; the study uses 94.3 m² from Florio et al.

## 14. The one look at the test period (Phase 5)

### Fixed on 2026-12-26, before any of these numbers exists

Sections 8 and 12 are unchanged. This section says what will be read, reported and decided, so that nothing can be adjusted afterwards. The runs need the owner's word; until then there are no results below.

**What is scored, once**

| | Model | Test period |
| --- | --- | --- |
| ROBOD occupancy | `050545f5-e809-4131-84c7-71967d8de879` | 2021-12-01 to 2021-12-23 (data on at most 11 weekdays, from 9 December) |
| ROBOD comfort forecast | `33af2550-5236-4b39-bf2d-cde61f86d499` | the same |
| SolAce occupancy | `701dc31e-2373-47f9-b3af-dc88391c833b` | 2022-07-01 to 2023-06-30 |
| SolAce comfort forecast | `bbaea95e-9fc2-4eb4-b461-b82170c75f40` | the same |
| Energy study | Phase 4's planned tests | both |

**What will be reported, whatever it shows**

- **Models:** every metric that was stored for validation, at all four horizons, computed by the same code. Main ones: presence Brier score, count MAE, PMV error on occupied steps, temperature error. Test stands beside validation.
- **Persistence on the same rows,** and the difference with a 95% interval over whole days (ROBOD) or whole ISO weeks (SolAce), 5,000 draws, seed 0. "Better than persistence on test" is written only if that interval excludes zero for the mean over the horizons.
- **Count intervals:** their coverage on test, beside the coverage on other days found in validation.
- **Energy study:** H5, H9, H10a, H10b and H11 with the rules, wording and Holm correction of section 8, and the trained timetable of section 13 against ALWAYS_ON, CURRENT and S2_ARRIVALS (exploratory, no p-value correction).

**Frozen settings of the energy study.** Main configuration and main comfort case, margin 0.5 K, lead 30 minutes, threshold 0.5, setback 16 to 30 °C, equipment sizes, solar gains and timetables from the training period, presence forecasts by models fitted on training data only. SolAce's margin for H5 is 0.75 K, as chosen on its training year; for H9 and H11 no margin matched, so 0.5 K. The run repeats that choice on the training year first and stops if it comes out differently.

**Too few days.** With fewer than 10 whole days (ROBOD) or ISO weeks (SolAce) that can be scored, a building gets totals but no test, and the Holm correction covers the tests that are made. How many days are complete is not known yet, because finding out would mean reading the test period. **ROBOD's evidence is very weak in any case.**

**Rule for activation.** The models were chosen on validation. They are activated whatever the test shows, unless scoring reveals a defect: a crash, missing or impossible values, or proof that a model saw data it should not have. A worse number is reported, not repaired. Nothing is retrained, retuned or scored again.

**Why this is worth doing.** S2's algorithm was chosen on the same validation year that Phase 4 used, so those savings may be a little optimistic. This is the only clean check of them.

**Not unseen.** The test periods were scored for earlier models (sections 3 and 8), and it is known from them that SolAce's zones are occupied more often in the test year (18.9% against 11.3% of the time). No choice in Phases 2 to 5 used that, apart from the recalibration attempt described in section 8, which was not adopted.

**Rehearsal on validation, 2026-12-26.** The same program gives all 404 stored validation metrics of the four models again (largest difference below 1e-16) and all ten planned tests of section 12. It took 10 seconds for the models and 2 minutes for the energy study.

**The test path itself was rehearsed too,** with a late part of validation standing in for the test period and nothing stored. The first try crashed, because rooms without any data in that part had no column at all; the run now reads each building's whole history, and the validation numbers stayed the same. With 18 ROBOD days all ten tests were made; with 6 days ROBOD got totals only, as fixed above. These runs decide nothing and their numbers are not results.

Commands (without `--final-test` they rehearse on validation): `./infrastructure/scripts/run-ml.sh occupancy occupancy.final_run models --final-test`, then the same with `energy`. A second run is refused.

### Results, 2026-12-26

The rules above were pushed to GitHub in pull request #51 (commit `b71a35b`) before scoring began. Each command ran once, without a crash. Runs: `final-run/models-test` and `final-run/energy-test`. No model, setting or rule was changed because of what follows.

**Models.** Mean over the four horizons. The difference is model minus persistence, so negative is better.

| | Validation: model / persistence | Difference | Test: model / persistence | Difference [95%] | Better than persistence on test? |
| --- | --- | --- | --- | --- | --- |
| ROBOD presence, Brier score | 0.0486 / 0.0666 | −0.0179 | 0.0499 / 0.0594 | −0.0095 [−0.0147, −0.0037] | **Yes** |
| ROBOD count, MAE in people | 0.804 / 0.897 | −0.093 | 0.654 / 0.610 | +0.044 [−0.011, +0.101] | **No** |
| ROBOD comfort, PMV error | 0.0547 / 0.0600 | −0.0053 | 0.0733 / 0.0734 | −0.0001 [−0.0040, +0.0045] | **No** |
| ROBOD temperature error, K | 0.154 / 0.165 | −0.012 | 0.204 / 0.203 | +0.001 [−0.011, +0.016] | **No** |
| SolAce presence, Brier score | 0.0488 / 0.0871 | −0.0383 | 0.0733 / 0.1072 | −0.0340 [−0.0365, −0.0315] | **Yes** |
| SolAce comfort, PMV error | 0.0934 / 0.1097 | −0.0163 | 0.1157 / 0.1240 | −0.0083 [−0.0144, −0.0021] | **Yes** |
| SolAce temperature error, K | 0.285 / 0.343 | −0.059 | 0.363 / 0.399 | −0.036 [−0.061, −0.011] | **Yes** |

By horizon, on test, model / persistence. An asterisk marks a 95% interval that excludes zero, for better or worse:

| | 15 min | 30 min | 60 min | 1 day |
| --- | --- | --- | --- | --- |
| ROBOD presence | 0.0233 / 0.0236 | 0.0380 / 0.0419 | 0.0634 / 0.0743 * | 0.0749 / 0.0977 * |
| ROBOD count | 0.277 / 0.278 | 0.485 / 0.484 | 0.801 / 0.819 | 1.051 / 0.858 |
| ROBOD comfort | 0.0177 / 0.0211 * | 0.0346 / 0.0382 * | 0.0599 / 0.0676 * | 0.1811 / 0.1669 * (worse) |
| SolAce presence | 0.0483 / 0.0592 * | 0.0642 / 0.0872 * | 0.0759 / 0.1076 * | 0.1046 / 0.1749 * |
| SolAce comfort | 0.0391 / 0.0435 * | 0.0620 / 0.0701 * | 0.0958 / 0.1109 * | 0.2658 / 0.2714 |

- **ROBOD's count model did not hold up.** Its gain on validation came from the one-day horizon; on test it is worse there, though the interval includes zero.
- **ROBOD's comfort forecast helps up to one hour and is worse than persistence at one day.** Validation showed the same direction without certainty.
- **SolAce's errors are larger than on validation,** in a year with presence in 18.9% instead of 11.3% of the steps. The gain over persistence remains.
- **As a yes/no answer at 0.5, SolAce's presence model has a lower F1 than persistence at every horizon on test:** 0.833 / 0.843, 0.749 / 0.769, 0.655 / 0.715, 0.482 / 0.535. On validation it was higher from 30 minutes on. The probabilities are better than persistence; the threshold misses people more often in a busier year.
- **Count intervals** (nominal 90%) covered 95, 96, 94 and 94% on test, against 90, 93, 90 and 90% on other days in validation.
- **ROBOD rests on 11 days,** and on 8 for the one-day horizon.

**Energy study (simulated).** Complete test days: **ROBOD 9** (44 room-days, 9 to 23 December 2021), **SolAce 260** in 47 ISO weeks (4 July 2022 to 30 June 2023). Nine is below the fixed minimum of 10, so ROBOD gets totals and no test. The Holm correction covers SolAce's five tests.

| SolAce, planned tests | Validation | Test [95%] | Holm p | Answer on test |
| --- | --- | --- | --- | --- |
| H5: full forecast against CURRENT, equal comfort | −2.2% | +0.1% [−0.8, +1.0]; 32 h more outside | 0.83 | not supported |
| H9: CURRENT against ALWAYS_ON | 52.9% | 47.5% [43.3, 51.7]; 782 h more outside | 0.0005 | saves, but less comfortable |
| H11: easing off before departures | 3.1% | 3.8% [2.8, 4.9]; 45 h more outside | 0.0005 | saves, but less comfortable (validation: practically equal comfort) |
| H10a: slow against fast equipment, hours avoided | −43 h | −20 h [−28, −13] | 0.0005 | reversed |
| H10b: heavy against light building, hours avoided | +22 h | +3 h [−3, +8] | 0.73 | not shown |

| Totals, main case | ROBOD validation | ROBOD test (no test made) | SolAce validation | SolAce test |
| --- | --- | --- | --- | --- |
| Occupied hours | 766 | 329 | 1,593 | 2,419 |
| ALWAYS_ON | 1,194 kWh; 0 h outside | 879 kWh; 0.3 h | 2,328 kWh; 0.5 h | 2,090 kWh; 1 h |
| Trained timetable (exploratory) | −10.9%; 0.2 h | −13.2%; 0.3 h | −17.2%; 57 h | −16.3%; 140 h |
| CURRENT | −21.6%; 17.8 h | −31.4%; 17.5 h | −52.9%; 698 h | −47.5%; 782 h |
| S2_ARRIVALS | −21.2%; 11 h | −31.1%; 14.5 h | −51.7%; 645 h | −47.2%; 772 h |
| S2_FULL (margin 0.5 K) | −21.1%; 11 h | −31.1%; 14.5 h | −53.2%; 655 h | −49.2%; 817 h |
| PERFECT_ARRIVALS | −20.8%; 0 h | −30.7%; 1 h | −48.7%; 538 h | −42.6%; 614 h |
| CURRENT against the trained timetable (exploratory) | 12.1% | 21.0% | 43.1% | 37.3% [32.8, 41.7] |
| S2_ARRIVALS against the trained timetable (exploratory) | 11.5% | 20.6% | 41.7% | 36.9% [32.4, 41.3] |

- **The main answer stands:** control by current occupancy saves simulated energy at lower comfort, and forecasts add no saving at equal comfort.
- **The comfort gained by forecast arrivals is much smaller on test.** SolAce: 10 of 782 hours avoided (validation 54 of 698), for 0.6% more electricity. ROBOD: 3 of 17.5 hours (validation 6.8 of 17.8), for 0.4% more.
- **ROBOD's larger percentages are no evidence of a larger saving.** They come from nine December days with fewer occupied hours.

**Activation.** Scoring revealed no defect: no crash, no value that validation did not also lack, none outside its possible range. By the rule above the four models were the ones to activate. That was done on the local stack on 2026-12-26 (section 16).

## 15. Licences

Checked on 2026-12-26 on the official dataset pages. Figshare's API leaves the licence empty for all of them; the page itself states it.

| Dataset | Licence on the page | Page |
| --- | --- | --- |
| ROBOD, version 7 | CC BY 4.0 | https://figshare.com/articles/dataset/ROBOD_Room-level_Occupancy_and_Building_Operation_Dataset/19234530 |
| NEST SolAce, version 2 | CC BY 4.0 | https://figshare.com/articles/dataset/NEST_-_SolAce_Energy_Demand_and_User_Practice_Data/24551971 |

- `contracts/dataset-mappings/robod.yaml` and `nest-solace.yaml` now say CC-BY-4.0. The database keeps the old text until a dataset is registered again.
- **CC BY asks for credit and for a note on changes.** The paper cites both. Our SolAce file is a prepared version (15 minutes, gaps filled), so it must be described as changed.
- The pages of NEST DFAB and UMAR say CC BY 4.0 as well. Those mappings belong to other modules and still say TO_CONFIRM.

## 16. What is complete

Checked on 2026-12-26 against the original specification for Student 2.

| Requirement | Met? | Proof |
| --- | --- | --- |
| **Part A, occupancy.** People per zone in the near future | **Yes** where counts are measured (ROBOD); presence only in SolAce, which has no counter | `POST /v1/occupancy/predict`; section 9 |
| Input: historical occupancy, time, day, calendar, zone | Yes | `occupancy/features.py`; section 2 |
| Input: temperature | Yes, tried; no gain, so the chosen models do not use it | `WITH_TEMPERATURE`; section 9, H4 |
| Input: sensor information | Yes, tried; no gain | `WITH_SENSORS`; sections 3 and 9 |
| Models: random forest, XGBoost, LSTM, GRU | Yes, all four, plus linear; random forest chosen for presence | `occupancy/training.py`, `deep.py`; section 9 |
| Example: 35 people now, 12 in 30 minutes | Yes in form. On ROBOD the count model did not beat "nothing changes" on test | contract example of `occupancy/predict`; sections 9 and 14 |
| **Part B, comfort.** Inputs temperature, humidity, HVAC state | Yes | `occupancy/comfort_forecast.py`; section 11. SolAce has no humidity sensor (50% assumed) |
| Input: occupancy | Partly. Tried as an input, no gain (H8); it sets the limits and says which hours count | section 11; `constraints.py` |
| Input: air velocity, if available | Accepted by `comfort/evaluate`; no building dataset measures it, so 0.1 m/s is assumed | sections 4 and 10 |
| PMV and PPD | Yes | `occupancy/comfort.py`; checked against ISO 7730 reference values |
| Comfort and discomfort level | Yes: class from COLD to HOT, score, PPD, violation, people affected | `comfort/evaluate`, `comfort/forecast` |
| Limits become stricter with more people | Partly. The temperature band is narrower from 20 people; the PMV limit is ±0.5 for any number of people, a project decision | `comfort/constraints`; section 4 |
| **Research question:** how can occupancy information reduce HVAC energy within the comfort range? | **Answered in simulation:** mostly by letting empty rooms drift. At equal comfort no planned saving was shown, on validation or on test | sections 12 to 14 |
| **Deliverable 1:** occupancy prediction model | Built, chosen and scored on test. Presence beats persistence in both buildings, counts do not. Active since 2026-12-26 | `ml.model` `050545f5…`, `701dc31e…` |
| **Deliverable 2:** comfort prediction and calculation | Built, chosen and scored on test. Better than persistence in SolAce; in ROBOD only up to one hour. Active since 2026-12-26 | `33af2550…`, `bbaea95e…` |
| **Deliverable 3:** zone-level comfort score | Yes; occupancy filled in over a gap counts as unknown | `GET /v1/comfort/zones/{zone_id}/score` |
| **Deliverable 4:** occupancy and comfort API | Yes, and three routes through the backend | contract 1.4.0; backend contract 1.2.0; `OccupancyComfortFacadeTest`, `test_backend_routes.py` |
| **Deliverable 5:** interface for Student 5 | Yes | [guide](../integration/S2_FOR_STUDENT_5.md), example client, service account `bm-agentic-ai` |

**Deployed on the local stack on 2026-12-26**, from `main` at `8526916` (pull request #51), by the [runbook](../integration/S2_DEPLOYMENT.md). All eight steps passed, and the end-to-end check had 0 failures. S2 0.5.0, S1 0.5.1 and the new backend run on migration V13. The four chosen models replaced the two earlier S2 models; S1 and S3 answer as before. Sections 6, 9 and 11 describe the time before this, where they call these models not active.

**Still open**

- No strategy has run in a real building. ROBOD is small, and its simulated saving depends on an assumed fan.
- An earlier start for slow equipment, based on the one-day forecast, was not studied.
- The paper is a first draft ([S2_PAPER_DRAFT.md](S2_PAPER_DRAFT.md)); five references are still needed, and two were read only as abstracts.

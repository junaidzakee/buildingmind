# S2 — Occupancy and thermal comfort: method and evaluation

Status: service `occupancy-comfort` 0.2.0, contract 1.1.0. Version 0.2.0 changes what responses say about themselves (filled inputs, end of the data and real lead time, occupied-hour violations), not any prediction or PMV value. The numbers come from models stored in `ml.model`, retrained and evaluated on 2026-12-07 after the PR #2 review fixes (section 7).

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
- **Algorithms:** logistic or ridge regression, random forest, XGBoost. A presence classifier is always fitted, plus a count regressor where counts are measured.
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
2. **Count models do not beat persistence on MAE** on ROBOD test. Static count intervals over-cover (92–96%) and are wide.
3. **SolAce occupancy changed between years.** Presence probabilities are not recalibrated; F1 at 0.5 is below persistence at 60 min and day-ahead.
4. **Defaults drive PMV when inputs are missing,** especially met, clothing and air speed. Most building data lack them, so served PMV relies on those defaults.
5. **The adaptive model uses the outdoor temperature as the running mean** and applies only to spaces without mechanical cooling.
6. **The comfort class is the PMV class.** The learned class did not meet the activation rule.
7. **Current presence can be gap-filled.** On SolAce, "current" presence may be a gap-filled value (quality 1) but is labelled MEASURED_PRESENCE. Targets use measured values only.
8. **Single split and seed;** no cross-validation.
9. **The comfort-class model is trained by CLI** (`occupancy.experiments comfort`). The job API's `TrainRequest` requires a `building_id`, which survey data lack.
10. **Not done yet:** deep occupancy models; service-account tokens for backend → S2 calls.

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

## 9. Phase 2 results

### Recalibration: tried, not adopted

Backtest folds of the chosen SolAce model (random forest, `CALENDAR_LAGS`), Brier score averaged over three seeds:

| Horizon | As it is | Recalibrated | Difference | p |
| --- | --- | --- | --- | --- |
| 15 min | 0.03750 | 0.03756 | +0.00006 | 0.004 |
| 60 min | 0.05001 | 0.05017 | +0.00016 | 0.0007 |
| 1 day | 0.05702 | 0.05725 | +0.00023 | 0.22 |

It is worse at every horizon, so the service has no recalibration code. The probabilities were already right on average in the validation year (mean prediction 0.110 to 0.114, occupied share 0.113), so there was nothing to correct. This does not show whether recalibration would help in a year that is busier than the training data.

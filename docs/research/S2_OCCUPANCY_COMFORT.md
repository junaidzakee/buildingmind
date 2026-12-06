# S2 — Occupancy and thermal comfort: method and evaluation

Status: service `occupancy-comfort` 0.1.0. The numbers come from models stored in `ml.model`, trained and evaluated on 2026-12-06.

## 1. Scope

| Part | What | Data |
| --- | --- | --- |
| Occupancy prediction | Zone presence probability and, where counts are measured, people count; 15, 30, 60 and 1440 min ahead | ROBOD (5 rooms, measured counts), NEST SolAce (2 zones, measured presence) |
| Thermal comfort | PMV/PPD (ISO 7730:2005 or ASHRAE 55-2023), adaptive model (EN 16798-1), comfort class and score | Calculation; validated on ASHRAE Global Thermal Comfort Database II |
| Learned comfort class | Classifier of occupant thermal sensation | ASHRAE DB II, 106,171 records with air temperature and a sensation vote, from 809 buildings |
| Constraints and scores | Occupancy-dependent comfort limits; zone comfort score over a window | Any zone with temperature, and occupancy if available |

Synthetic occupancy (the NEST schedule, quality 2) is never read. Only measured points (`occupancy_count`, `occupancy_presence`) are used, and only measured values (quality 0) are targets.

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
- **Baselines on the same rows:**
  - persistence (occupancy now)
  - same time yesterday
  - training-period profile (mean by zone, weekday or weekend, and time of day)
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

Active model: random forest, `WITH_SENSORS`. It had the lowest mean validation Brier score (0.0492).

| Test (Dec 2021) | Model | Persistence | Yesterday | Profile |
| --- | --- | --- | --- | --- |
| h15 presence Brier | **0.021** | 0.025 | 0.095 | 0.129 |
| h60 presence Brier | **0.056** | 0.075 | 0.095 | 0.130 |
| h1440 presence Brier | **0.077** | 0.095 | 0.095 | 0.128 |
| h15 count MAE | 0.409 | **0.278** | — | 1.837 |
| h60 count MAE | 1.023 | **0.819** | — | 1.853 |
| h1440 count MAE | 1.088 | **0.858** | 0.858 | 1.733 |

- **Presence:** all six ROBOD models beat persistence on Brier at 60 min and 1 day on test. ROC AUC is 0.94–0.99.
- **Counts:** no count model beats persistence on test MAE at any horizon.
  - The test weeks are the semester break: occupied share 0.30 on test against 0.51 on validation. Rooms are often empty, and "same as now or yesterday" is hard to beat on MAE.
  - Squared-error regressors predict fractional counts, which MAE penalises.
- **Count intervals:** test coverage is 92–96% across models (nominal 90%). They are wide: 1.8–1.9 people at 15 min and 4.5–5.4 people day-ahead.
- **Sensor ablation:** sensors give no consistent gain.
  - Mean validation Brier with calendar-and-lags vs sensors: RF 0.0493 → 0.0492, XGBoost 0.0562 → 0.0549, linear 0.0544 → 0.0561.
  - Test h60 Brier is mixed: RF 0.060 → 0.056, XGBoost 0.059 → 0.052, linear 0.054 → 0.062.
  - The zone's own occupancy history already carries most of the signal.

### NEST SolAce (presence only; four years, two zones)

Active model: XGBoost, `CALENDAR_LAGS`. It had the lowest mean validation Brier (0.0356; random forest 0.0364, linear 0.0424).

| Test (Jul 2022 – Jun 2023), Brier | linear | random forest | XGBoost (active) | Persistence | Profile |
| --- | --- | --- | --- | --- | --- |
| h15 | **0.032** | **0.032** | 0.037 | 0.038 | 0.105 |
| h60 | **0.054** | 0.056 | 0.062 | 0.078 | 0.105 |
| h1440 | **0.073** | 0.083 | 0.090 | 0.128 | 0.105 |

- **Models vs baselines:** all three models beat every baseline on test.
- **The selected model is the worst of the three on test.** The occupied share doubled from 7.5% (validation year) to 14.5% (test year), and the linear model held up best. Selection stays on validation as declared; this is reported, not re-picked.
- **F1 at threshold 0.5** is below persistence day-ahead for the tree models (XGBoost 0.39, RF 0.43 vs 0.56). Their probabilities are calibrated to the rarer validation-year occupancy.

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

  When no count is given, the service uses the measured value at the requested time, else the latest prediction, else the strictest band.
- **Zone score:** ISO PMV at each 15-min step with a temperature, over occupied steps (all steps if the zone has no occupancy data). `violation_zone_h` counts the hours with |PMV| > 0.5.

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
3. **SolAce occupancy changed between years.** Presence probabilities are not recalibrated; F1 at 0.5 is below persistence day-ahead for the tree models.
4. **Defaults drive PMV when inputs are missing,** especially met, clothing and air speed. Most building data lack them, so served PMV relies on those defaults.
5. **The adaptive model uses the outdoor temperature as the running mean** and applies only to spaces without mechanical cooling.
6. **The comfort class is the PMV class.** The learned class did not meet the activation rule.
7. **Current presence can be gap-filled.** On SolAce, "current" presence may be a gap-filled value (quality 1) but is labelled MEASURED_PRESENCE. Targets use measured values only.
8. **Single split and seed;** no cross-validation.
9. **The comfort-class model is trained by CLI** (`occupancy.experiments comfort`). The job API's `TrainRequest` requires a `building_id`, which survey data lack.
10. **Not done yet:** deep occupancy models; service-account tokens for backend → S2 calls; CI.

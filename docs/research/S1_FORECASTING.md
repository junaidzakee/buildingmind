# S1 — Energy forecasting: method and evaluation

Status: service `forecasting` 0.2.0. Numbers below come from the models stored in `ml.model`
(building `b-solace`, target `electric_power_gross`, NEST SolAce, kW). They were trained and
evaluated on 2026-12-06, after the fixes for the independent review (H1–H3).

## 1. Task and data

- Direct multi-horizon forecasting: one model per horizon (15, 30, 60, 1440 min ahead) on the canonical 15-min UTC grid.
- Shared NEST split, stored in the dataset mapping:
  - train: 2019-07-01 to 2021-07-01
  - validation: 2021-07-01 to 2022-07-01
  - test: 2022-07-01 to 2023-07-01
- Context sets (the specification's ablation):
  - `ENERGY_ONLY`: lags, rolling means, calendar
  - `ENERGY_WEATHER`: adds weather now and at the target time
  - `ENERGY_WEATHER_OCCUPANCY`: adds measured presence and the synthetic schedule as a known input
- Algorithms: ridge regression, random forest, XGBoost.
- Baseline: seasonal naive (same time yesterday), used for MASE.

## 2. Evaluation protocol

| Split | Used for | Never used for |
| --- | --- | --- |
| Train | Fitting. XGBoost's number of trees is chosen by early stopping on the last 15% of the training rows, with purged labels (§3). | — |
| Validation | Model selection (lowest validation MAE at 15 min, the rule in `registry.find`); static interval calibration; choosing the interval method (§4). | Fitting or early stopping |
| Test | One final evaluation of every model, after selection. | Any choice of model, hyperparameter or interval method |

- **Purge at split boundaries.** A row counts in a split only if both its issue time and its label time (issue + horizon) fall inside that split. Before the fix, 96 day-ahead rows at the end of the training split had labels inside the validation split; the same happened at the end of validation.
- **Interval coverage** is reported on the test split only, because static validation coverage is in-sample by construction. It is reported on all rows, with gap-filled targets (quality 1) included, and again on measured targets only (quality 0). No rows are dropped to raise coverage.

## 3. Review fix H2: XGBoost tuning

- **Before:** XGBoost early-stopped on the validation year. The number of trees was tuned on the same data that then scored the model, selected among models and calibrated its intervals. Its validation metrics were optimistic, and the comparison with the other algorithms was biased in its favour.
- **Now:**
  1. Early stopping uses the last 15% of the training rows (from about 2021-03-12). Training rows whose label falls within one day before that block starts are removed (purge plus one-day embargo).
  2. The model is refit on the whole training split with the tree count found.
  3. The validation year is not seen during fitting. A test spies on every XGBoost fit and asserts this.
- **Finding:** day-ahead XGBoost stops after 8–9 trees. This is genuine overfitting, not a bug:

  | Inner split | Trees | Held-out MAE |
  | --- | --- | --- |
  | Last 15% | 9 | 0.0505 |
  | Last 15% | 800 | 0.0658 |
  | Last 30% | 25 (best at 20) | 0.0676 |
  | Last 30% | 800 | 0.0835 |

  Training MAE at 800 trees is 0.020–0.024. At 15–60 min, 42–133 trees are kept.

## 4. Review fix H3: interval coverage (~79% day-ahead)

### Investigation (test year, models before the fix)

None of these caused the shortfall:

- **Missing data:** no test target and no feature row was missing.
- **Gap-filled targets:** 4.7% of test targets are gap-filled, and these were covered less often (58–73%). Excluding them only moves day-ahead coverage from 78.2–79.5% to 79.2–80.4%.
- **DST:** both DST-change days were fully covered.
- **Window boundaries:** no test row has its label past the test end.

The causes:

1. **The validation figure was in-sample.** Static intervals are quantiles of validation residuals, so they cover exactly 90% of validation by construction. To check this, I calibrated on Jul–Dec 2021 and scored Jan–Jun 2022 (both validation). Day-ahead coverage fell to 83–85% within the validation year itself.
2. **The load shifted in the test year.** Compared with validation, gross power has a higher mean (0.224 vs 0.215 kW), a higher spread (std 0.133 vs 0.103 kW) and a higher 95th percentile (0.478 vs 0.354 kW).
   - Misses were lopsided: 12.7–13.4% above the interval and 7.2–8.4% below it, against a nominal 5% each.
   - They concentrate in daytime: target hours 08–16 local time had 61–73% coverage, while night hours stayed at 88–97%.

### Correction

Served intervals are now **rolling** (`forecasting/intervals.py`): the 5% and 95% quantiles of the model's own residuals over the 56 days before the issue time.

- Only residuals whose target time has already passed are used, and residuals from the training period are excluded (they are in-sample).
- With less than half a window of history, the static interval is used. Every response states which method was used (an `assumptions` entry with field `interval`).

The method was chosen on the validation year alone (calibrate Jul–Dec 2021, score Jan–Jun 2022), comparing five candidates:

- static
- static with hour-of-day quantiles
- rolling over 14, 28 or 56 days

Day-ahead validation coverage for the retrained models:

| Method | Coverage |
| --- | --- |
| Static | 82.7–84.7% |
| Hour-of-day quantiles | 82.9–84.4% (did not help) |
| Rolling 14 days | 85.2–86.9% |
| Rolling 28 days | 85.7–87.4% |
| Rolling 56 days | 87.2–89.4% |

The test year was then scored once.

### Results (test year, 90% nominal, all rows; measured-only in brackets)

| Model | h15 static | h15 rolling | h1440 static | h1440 rolling | h1440 width static → rolling (kW) |
| --- | --- | --- | --- | --- | --- |
| linear, energy only | 88.8 | 89.9 (90.3) | 79.2 (79.5) | 89.2 (89.7) | 0.190 → 0.313 |
| linear, + weather | 88.8 | 89.9 (90.4) | 78.8 (79.1) | 89.2 (89.8) | 0.190 → 0.313 |
| linear, full context | 89.0 | 89.9 (90.4) | 78.9 (79.2) | 89.2 (89.7) | 0.190 → 0.313 |
| random forest, energy only | 87.9 | 89.8 (90.1) | 78.4 (79.2) | 88.3 (89.5) | 0.211 → 0.346 |
| random forest, + weather | 88.0 | 89.8 (90.2) | 78.5 (79.3) | 88.2 (89.5) | 0.211 → 0.345 |
| random forest, full context (ACTIVE) | 87.8 | 89.8 (90.2) | 79.4 (80.4) | 89.1 (90.3) | 0.218 → 0.389 |
| XGBoost, energy only | 88.6 | 89.8 (90.4) | 79.7 (80.5) | 89.0 (90.1) | 0.197 → 0.318 |
| XGBoost, + weather | 88.2 | 89.7 (90.2) | 79.5 (80.3) | 88.8 (89.9) | 0.196 → 0.318 |
| XGBoost, full context | 88.8 | 89.8 (90.2) | 79.6 (80.5) | 89.3 (90.5) | 0.195 → 0.318 |

How to read this:

- Rolling intervals reach close to nominal coverage on the test year (88.2–89.9%).
- **They pay for it with width.** The average day-ahead interval is 0.31–0.39 kW instead of 0.19–0.22 kW, which is 61–78% wider.
- This reflects the higher test-year uncertainty. It does not make the forecast itself more accurate.
- The rolling interval was available for 100% of test rows, because the validation year provides the history.
- Static coverage is kept in the registry (`test_h{h}_coverage_static`) next to the served coverage (`test_h{h}_coverage`).

## 5. Accuracy after the fixes (MAE in kW; validation → test)

| Model | h15 | h60 | h1440 | h1440 MASE (test) |
| --- | --- | --- | --- | --- |
| linear, energy only | 0.0179 → 0.0176 | 0.0286 → 0.0368 | 0.0505 → 0.0690 | 0.898 |
| linear, + weather | 0.0179 → 0.0177 | 0.0287 → 0.0370 | 0.0499 → 0.0700 | 0.911 |
| linear, full context | 0.0179 → 0.0176 | 0.0285 → 0.0373 | 0.0496 → 0.0697 | 0.907 |
| random forest, energy only | 0.0168 → 0.0184 | 0.0293 → 0.0388 | 0.0520 → 0.0762 | 0.991 |
| random forest, + weather | 0.0169 → 0.0184 | 0.0296 → 0.0386 | 0.0518 → 0.0754 | 0.982 |
| random forest, full context (ACTIVE) | 0.0167 → 0.0183 | 0.0293 → 0.0386 | 0.0537 → 0.0772 | 1.004 |
| XGBoost, energy only | 0.0192 → 0.0188 | 0.0295 → 0.0388 | 0.0581 → 0.0750 | 0.976 |
| XGBoost, + weather | 0.0180 → 0.0190 | 0.0291 → 0.0380 | 0.0579 → 0.0749 | 0.975 |
| XGBoost, full context | 0.0180 → 0.0186 | 0.0301 → 0.0402 | 0.0576 → 0.0741 | 0.965 |

### What changed against the first S1 run

- **XGBoost validation MAE rose to its honest level.** Day-ahead went from 0.049 to 0.058, and at 15 min energy-only went from 0.0201 to 0.0192.
  - XGBoost was the best day-ahead model on validation before; it is now the worst.
  - Its day-ahead test MAE is slightly worse: 0.0741–0.0750, against 0.0712–0.0713 before.
  - Its 15-min test MAE improved for energy-only (0.0220 → 0.0188).
- **Random forest and linear changed only through the purge** (≤ 0.0002 kW).
- **The selected model is unchanged:** random forest with full context, chosen on validation. It is ACTIVE for `b-solace`. The nine earlier models are RETIRED.

### Reading the ablation

- **At 15 min,** every model beats the seasonal-naive baseline clearly (MASE about 0.23–0.25), and context barely matters.
- **Day-ahead,** no model beats seasonal naive by much (MASE 0.90–1.00). The ACTIVE model is the one selected at 15 min, and day-ahead it is no better than yesterday's value (MASE 1.004).
- **Weather and occupancy** do not improve day-ahead accuracy on this unit.
- **Linear regression** is the most accurate day-ahead model on the test year.

## 6. Review fix H1: input validation

Every malformed input now returns 400 `VALIDATION_FAILED` with the offending field, instead of a 500. This covers:

- times without a UTC offset, unparseable times, and non-string times
- non-integer, duplicate or unknown horizons
- wrong types for every body field
- non-object bodies
- unknown or out-of-range hyperparameters
- unknown evaluation splits

Two related changes:

- An unknown building returns 404 before any model lookup (it used to return 409).
- Times with an offset are converted to UTC.

Regression tests cover each case (58 forecasting tests in total).

## 7. Remaining S1 limitations (not fixed here)

1. **Perfect weather.** Observed weather at the target time stands in for a weather forecast, so weather-context results are an upper bound.
2. **Gap-filled targets.** 4.7% of test targets are gap-filled (quality 1). They are scored, and they are covered less often by the intervals (see the measured-only figures).
3. **One active model per building,** whatever the target (`ml.model` unique index). A second target cannot be active at the same time.
4. **Single split and seed.** No rolling-origin cross-validation and no seed variation, so differences of about 0.001 kW between models are not shown to be significant.
5. **Wider rolling intervals.** Rolling intervals need 28 days of post-training history; before that, static intervals are served and under-cover. Lower bounds can be negative for a non-negative load, because intervals are not clipped.
6. **Day-ahead skill is close to seasonal naive** (MASE 0.90–1.00).
7. **Not done yet:**
   - deep models (LSTM, GRU, CNN-LSTM, Transformer)
   - the ablation on DFAB and UMAR
   - service-account tokens for backend → forecasting calls
   - CI

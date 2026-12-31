# S1 — Energy forecasting: method and evaluation

Status: service `forecasting` 0.3.0. Numbers below come from the models stored in `ml.model`
(building `b-solace`, target `electric_power_gross`, NEST SolAce, kW; §9 adds DFAB and UMAR). The nine classical models
were trained and evaluated on 2026-12-06, after the fixes for the independent review (H1–H3).
The twelve deep models (§8) were trained and evaluated on 2026-12-22, with the same protocol.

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
- Algorithms: ridge regression, random forest, XGBoost; since 0.3.0 also LSTM, GRU, CNN-LSTM and Transformer (§8).
- Baseline: seasonal naive (same time yesterday), used for MASE.

## 2. Evaluation protocol

| Split | Used for | Never used for |
| --- | --- | --- |
| Train | Fitting. XGBoost's number of trees and the deep models' number of epochs are chosen by early stopping on the last 15% of the training rows, with purged labels (§3, §8). | — |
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

1. **Perfect weather.** Observed weather at the target time stands in for a weather forecast, so `ENERGY_WEATHER` results are an upper bound. Since service 0.5.0 `ENERGY_WEATHER_KNOWN` gives the lower bound (§11). No archived weather forecast covers 2019–2023 for this site, so the real-forecast value in between is not measured.
2. **Gap-filled targets.** On SolAce, 4.7% of test targets are gap-filled (quality 1); on DFAB 15.6% and on UMAR 2.2% (§9). They are scored, and they are covered less often by the intervals (see the measured-only figures).
3. ~~**One active model per building,** whatever the target.~~ Fixed in service 0.4.0 (§10): one ACTIVE forecasting model per building **and target**.
4. **Single split and seed.** The registered models still rest on one split and seed 42. Since §13 a rolling-origin backtest (4 origins in the validation year, seeds 42–44, Diebold-Mariano tests) checks which differences are real. The deep models were backtested on `ENERGY_WEATHER` only.
5. **Wider rolling intervals.** Rolling intervals need 28 days of post-training history; before that, static intervals are served and under-cover. Since service 0.4.0, forecasts and bounds are clipped at 0 for targets that cannot be negative (§10); net loads such as DFAB's are never clipped.
6. **Day-ahead skill is close to seasonal naive** for the classical models on SolAce (MASE 0.90–1.00); on UMAR no classical model beats it (1.04–1.33, §9). The deep models reach MASE 0.80–0.83 (§8); that is better, but still only about 20% below yesterday's value.
7. ~~**Not done yet:** service-account tokens for backend → forecasting calls; CI.~~ Both done: the backend and S3 call S1 with their own Keycloak service-account tokens (scope `forecast:read`, PR #41), and CI runs on every push to `main` and every pull request (PR #42).

## 8. Deep models (service 0.3.0)

### Method

- **Models** (PyTorch 2.15, CPU, 6k–15k parameters each):
  - `lstm` and `gru`: one recurrent layer over the last 32 load values (8 hours)
  - `cnn_lstm`: two 1-D convolutions (kernel 3) before the LSTM
  - `transformer`: a one-layer encoder with a learned position embedding; the last token is used
- **Inputs.** The sequence holds past load only (`seq_lag_000` … `seq_lag_031` = load at the issue time and the 31 steps before it). All other features of the context set (lags, rolling means, calendar, weather, occupancy) enter through a small dense branch. The two branches are joined in a dense head. One model per horizon, as for the other algorithms.
- **Training.** AdamW, L1 loss, gradient clipping 1.0, batch 256, at most 30 epochs, seed 42, deterministic algorithms on.
  - The number of epochs is chosen by early stopping (patience 4) on the last 15% of the training rows, after the same 1-day embargo as XGBoost (`algorithms.inner_split`).
  - The model is then refitted on all training rows for that number of epochs.
  - The validation and test years are never used for fitting or early stopping. Tests spy on every array the network sees and check that all label times fall before the validation split.
- **Scaling.** Features are standardised with the training rows' mean and standard deviation; missing values are replaced by the training median.
- **Everything else is unchanged:** features, purge, splits, rolling intervals, registry, model selection and evaluation.
- **Settings were fixed before any result was seen** and were not tuned on validation or test. Hyperparameters can be changed per request (contract enum `ForecastingAlgorithm`, version 1.1.0).
- **Process isolation.** PyTorch runs in a helper process (`python -m forecasting.nets`), not inside the service or job process. On macOS, PyTorch and XGBoost load different OpenMP runtimes and crash when they share a process. A helper that fails, dies or exceeds its time limit (6 h to fit, 10 min to predict) is killed and restarted on the next call, and the job fails without retry. The first deep-model call in a process pays about 1–2 s to start the helper.
- **Laptop limits.** `sequence_steps` is at most 192 (two days) and `batch_size` at most 2048. For the Transformer, batch_size × sequence_steps² × layers must be at most 2^24; prediction batches shrink for longer windows.

### Results (MAE in kW; validation → test)

| Model | h15 | h60 | h1440 | h1440 MASE (test) | Coverage h15 / h1440 (test) | Training time |
| --- | --- | --- | --- | --- | --- | --- |
| LSTM, energy only | 0.0151 → 0.0152 | 0.0257 → 0.0327 | 0.0448 → 0.0630 | 0.819 | 0.900 / 0.890 | 358 s |
| LSTM, + weather | 0.0152 → 0.0158 | 0.0254 → 0.0327 | 0.0451 → 0.0629 | 0.819 | 0.900 / 0.891 | 443 s |
| LSTM, full context | 0.0152 → 0.0152 | 0.0251 → 0.0336 | 0.0441 → 0.0617 | 0.803 | 0.900 / 0.893 | 414 s |
| GRU, energy only | 0.0160 → 0.0167 | 0.0260 → 0.0330 | 0.0437 → 0.0633 | 0.824 | 0.901 / 0.893 | 363 s |
| GRU, + weather | 0.0154 → 0.0161 | 0.0258 → 0.0335 | 0.0449 → 0.0625 | 0.814 | 0.900 / 0.890 | 270 s |
| GRU, full context | 0.0150 → 0.0153 | 0.0255 → 0.0337 | 0.0449 → 0.0629 | 0.819 | 0.899 / 0.892 | 169 s |
| CNN-LSTM, energy only | 0.0149 → 0.0155 | 0.0268 → 0.0340 | 0.0445 → 0.0631 | 0.821 | 0.899 / 0.890 | 482 s |
| CNN-LSTM, + weather | **0.0147** → 0.0147 | 0.0254 → 0.0328 | 0.0447 → 0.0626 | 0.815 | 0.900 / 0.889 | 488 s |
| CNN-LSTM, full context | 0.0149 → 0.0155 | 0.0259 → 0.0344 | 0.0441 → 0.0618 | 0.804 | 0.900 / 0.891 | 623 s |
| Transformer, energy only | 0.0162 → 0.0172 | 0.0255 → 0.0331 | 0.0451 → 0.0630 | 0.821 | 0.899 / 0.890 | 256 s |
| Transformer, + weather | 0.0162 → 0.0159 | 0.0260 → 0.0344 | 0.0449 → 0.0630 | 0.820 | 0.899 / 0.889 | 293 s |
| Transformer, full context | 0.0167 → 0.0184 | 0.0253 → 0.0354 | 0.0442 → 0.0639 | 0.832 | 0.897 / 0.889 | 297 s |

Training time covers all four horizons, on an 8-core laptop CPU. The classical models train in seconds to about a minute.

### Reading the results

- **At 15 min,** every deep model has a validation MAE at or below the best classical model (random forest, 0.0167). The Transformer with full context only ties with it (0.01666 against 0.01670).
  - On the test year the best deep model by validation, CNN-LSTM + weather, reaches 0.0147. That is 20% below the ACTIVE random forest (0.0183) and 16% below the best classical test MAE (linear, 0.0176).
  - The gap between models is larger than the 0.001 kW noise level of §7.4, but it rests on one split and one seed.
- **At 60 min,** every deep model is better on both validation (0.0251–0.0268 against 0.0285 or more) and test (0.0327–0.0354 against 0.0368 or more).
- **Day-ahead,** every deep model is better on validation (0.0437–0.0451 against 0.0496 or more) and on test (0.0617–0.0639 against 0.0690 or more; MASE 0.80–0.83 against 0.90–1.00).
  - Early stopping keeps only 1 to 8 epochs for the day-ahead models: they start to overfit almost at once.
  - At 15 and 30 min, three runs (GRU + weather at h15 and h30, LSTM + weather at h15) reached the 30-epoch cap without early stopping: there the cap, not early stopping, set the number of epochs. The gain over the best classical model on test (linear, 0.0690) is 7–11%: real but modest.
- **Context barely matters,** as for the classical models. Weather and occupancy do not change any deep model by more than about 0.001 kW at 15 min.
- **The Transformer** is the weakest deep model at 15 min and, with full context, overfits (validation 0.0167 → test 0.0184).
- **Intervals** use the unchanged rolling residual method and stay near the 90% target (0.897–0.901 at 15 min, 0.889–0.893 day-ahead).

### Model selection

- The selection rule is unchanged: the ACTIVE model, otherwise the lowest validation MAE at 15 min.
- The random forest with full context stays ACTIVE for `b-solace`. No deep model was activated.
- Without an ACTIVE model, the rule would choose CNN-LSTM + weather (validation MAE 0.0147 at 15 min).
- Activating it is a separate decision for the building owner.

## 9. DFAB and UMAR ablation (service 0.3.0)

### Target choice (decided before any model was trained, on training-year target values; validation and test quality flags were counted for disclosure only)

The building-level power meters in the mappings, from the training split (2019-07-01 to 2021-07-01, measured or gap-filled rows):

| Building | Meter | Mean (kW) | Negative | 5th–95th percentile (kW) | Decision |
| --- | --- | --- | --- | --- | --- |
| UMAR | `electric_power_total` | 0.274 | 0.0% | 0.13 – 0.58 | **Target**: whole-unit electricity, never negative (like SolAce gross) |
| UMAR | `heating_power`, `cooling_power` | 0.46, 0.48 | 0.0% | 0 – 2.6 | Not used: thermal power, at ≤ 0.001 kW in about 66–72% of rows |
| UMAR | `dhw_power` | 0.214 | 0.0% | — | Not used: hot-water sub-meter, zero in 93% of rows |
| DFAB | `electric_power_total` | −0.227 | 32.6% | −3.71 – 1.00 | **Target**: net grid load (consumption minus PV); the only whole-building electricity meter |
| DFAB | `hvac_power` | 0.242 | 35.8% | −2.64 – 3.36 | Not used: signed thermal HVAC power (heating +, cooling −), not electricity |
| DFAB | `kitchen_power` | 0.027 | 0.0% | — | Not used: kitchen sub-meter, zero in 95% of rows |

- **DFAB has no gross or PV meter**, so its consumption cannot be separated from its PV generation. Its target is therefore the **net load seen by the grid**, and DFAB is a net exporter on average.
  - MAE, RMSE and MASE are meaningful for a net load.
  - MAPE (computed only where |load| ≥ 0.05 kW) and CV(RMSE) (divided by a mean near zero) are not meaningful for DFAB and are not interpreted.
  - Clipping interval lower bounds at 0 (phase C) must never apply to this target.
- **Occupancy.** Neither building has measured presence. `ENERGY_WEATHER_OCCUPANCY` therefore adds only the synthetic schedule as a known input (`schedule_at_target`). It is never a prediction target.
- **Gap-filled targets** (quality 1) are scored, as for SolAce:
  - DFAB: 5.1% of training rows, 2.5% of validation rows, 15.6% of test rows
  - UMAR: 4.5% of training rows, 7.9% of validation rows, 2.2% of test rows
  
  DFAB's test year is the most affected.

### Protocol (unchanged from SolAce)

- **Models:** all seven algorithms × three context sets = 21 models per building, each with four horizons.
- **Unchanged:** splits, purge, features, hyperparameters (the defaults, untuned), seeds, intervals and evaluation.
- **Order:** each model is trained, then evaluated once on the test year, as in the `experiments ablation` CLI.
- **Selection:** the rule is unchanged (ACTIVE, otherwise the lowest validation MAE at 15 min). Neither building has an ACTIVE forecasting model, and none is activated without the owner's decision. The rule's choice is reported.

### Results (MAE in kW; validation → test; test year scored once, right after each model was trained)

Runs: 2026-12-22, 19:06–20:49 UTC, 42 models (21 per building), metrics in `ml.model`. Neither building has an ACTIVE forecasting model, and none was activated.

**DFAB, net grid load** (training year: mean −0.23 kW, 5th–95th percentile −3.7 to +1.0 kW):

| Model | h15 | h60 | h1440 | MASE h15 / h1440 (test) | Coverage h15 / h1440 (test) |
| --- | --- | --- | --- | --- | --- |
| linear, energy only | 0.2174 → 0.2546 | 0.3786 → 0.4131 | 0.5005 → 0.4959 | 0.472 / 0.921 | 0.899 / 0.907 |
| linear, + weather | 0.1692 → 0.1919 | 0.2629 → 0.2731 | 0.3179 → 0.3038 | 0.356 / 0.564 | 0.901 / 0.901 |
| linear, full context | 0.1693 → 0.1920 | 0.2630 → 0.2735 | 0.3179 → 0.3038 | 0.356 / 0.564 | 0.900 / 0.901 |
| random forest, energy only | 0.1935 → 0.2300 | 0.3064 → 0.3333 | 0.4582 → 0.4574 | 0.427 / 0.850 | 0.900 / 0.906 |
| random forest, + weather | 0.1522 → 0.1910 | 0.2352 → 0.2619 | 0.3059 → 0.2900 | 0.354 / 0.539 | 0.899 / 0.900 |
| random forest, full context | 0.1524 → 0.1910 | 0.2347 → 0.2617 | 0.3057 → 0.2900 | 0.354 / 0.539 | 0.899 / 0.900 |
| XGBoost, energy only | 0.1938 → 0.2286 | 0.3030 → 0.3302 | 0.4557 → 0.4491 | 0.424 / 0.834 | 0.900 / 0.903 |
| XGBoost, + weather | 0.1549 → 0.1913 | 0.2340 → 0.2611 | 0.3051 → 0.2947 | 0.355 / 0.547 | 0.900 / 0.900 |
| XGBoost, full context | 0.1559 → 0.1912 | 0.2326 → 0.2592 | 0.3057 → 0.2954 | 0.355 / 0.549 | 0.899 / 0.899 |
| LSTM, energy only | 0.1919 → 0.2284 | 0.3034 → 0.3368 | 0.4524 → 0.4588 | 0.424 / 0.852 | 0.899 / 0.903 |
| LSTM, + weather | 0.1517 → 0.1857 | 0.2302 → 0.2616 | 0.3021 → 0.3025 | 0.345 / 0.562 | 0.900 / 0.900 |
| LSTM, full context | 0.1525 → 0.1898 | 0.2334 → 0.2637 | 0.3003 → 0.2982 | 0.352 / 0.554 | 0.900 / 0.899 |
| GRU, energy only | 0.1971 → 0.2330 | 0.2989 → 0.3310 | 0.4499 → 0.4518 | 0.432 / 0.839 | 0.899 / 0.902 |
| GRU, + weather | 0.1438 → 0.1790 | 0.2169 → 0.2563 | 0.2952 → 0.2965 | 0.332 / 0.551 | 0.900 / 0.899 |
| GRU, full context | 0.1507 → 0.1861 | 0.2399 → 0.2782 | 0.3020 → 0.3122 | 0.345 / 0.580 | 0.900 / 0.898 |
| CNN-LSTM, energy only | 0.1925 → 0.2301 | 0.2922 → 0.3247 | 0.4417 → 0.4480 | 0.427 / 0.832 | 0.899 / 0.903 |
| CNN-LSTM, + weather | 0.1512 → 0.1873 | 0.2240 → 0.2536 | 0.2965 → 0.3031 | 0.348 / 0.563 | 0.901 / 0.898 |
| CNN-LSTM, full context | 0.1485 → 0.1831 | 0.2250 → 0.2566 | 0.2950 → 0.2932 | 0.340 / 0.545 | 0.901 / 0.898 |
| Transformer, energy only | 0.1920 → 0.2286 | 0.2938 → 0.3277 | 0.4473 → 0.4472 | 0.424 / 0.831 | 0.899 / 0.904 |
| Transformer, + weather | 0.1506 → 0.1849 | 0.2321 → 0.2601 | 0.2907 → 0.2867 | 0.343 / 0.533 | 0.900 / 0.899 |
| Transformer, full context | 0.1483 → 0.1813 | 0.2269 → 0.2603 | 0.3083 → 0.3119 | 0.337 / 0.579 | 0.900 / 0.898 |

**UMAR, whole-unit electricity** (mean 0.27 kW):

| Model | h15 | h60 | h1440 | MASE h15 / h1440 (test) | Coverage h15 / h1440 (test) |
| --- | --- | --- | --- | --- | --- |
| linear, energy only | 0.0387 → 0.0577 | 0.0598 → 0.0830 | 0.0710 → 0.0927 | 0.648 / 1.043 | 0.896 / 0.894 |
| linear, + weather | 0.0390 → 0.0579 | 0.0611 → 0.0833 | 0.0710 → 0.0932 | 0.649 / 1.048 | 0.896 / 0.894 |
| linear, full context | 0.0397 → 0.0581 | 0.0627 → 0.0838 | 0.0726 → 0.0934 | 0.653 / 1.050 | 0.897 / 0.893 |
| random forest, energy only | 0.0452 → 0.0618 | 0.0559 → 0.0848 | 0.0860 → 0.1161 | 0.693 / 1.306 | 0.893 / 0.895 |
| random forest, + weather | 0.0456 → 0.0620 | 0.0562 → 0.0856 | 0.0865 → 0.1184 | 0.696 / 1.332 | 0.892 / 0.895 |
| random forest, full context | 0.0456 → 0.0621 | 0.0565 → 0.0854 | 0.0869 → 0.1180 | 0.697 / 1.327 | 0.892 / 0.895 |
| XGBoost, energy only | 0.0397 → 0.0563 | 0.0546 → 0.0791 | 0.0736 → 0.0983 | 0.632 / 1.106 | 0.891 / 0.892 |
| XGBoost, + weather | 0.0386 → 0.0567 | 0.0535 → 0.0770 | 0.0750 → 0.0994 | 0.636 / 1.118 | 0.891 / 0.892 |
| XGBoost, full context | 0.0391 → 0.0570 | 0.0540 → 0.0764 | 0.0767 → 0.1028 | 0.639 / 1.156 | 0.891 / 0.891 |
| LSTM, energy only | 0.0304 → 0.0425 | 0.0324 → 0.0537 | 0.0499 → 0.0660 | 0.477 / 0.743 | 0.890 / 0.892 |
| LSTM, + weather | 0.0307 → 0.0425 | 0.0336 → 0.0536 | 0.0525 → 0.0660 | 0.477 / 0.742 | 0.890 / 0.892 |
| LSTM, full context | 0.0312 → 0.0425 | 0.0323 → 0.0531 | 0.0517 → 0.0661 | 0.477 / 0.743 | 0.889 / 0.890 |
| GRU, energy only | 0.0295 → 0.0421 | 0.0318 → 0.0535 | 0.0506 → 0.0643 | 0.473 / 0.723 | 0.890 / 0.890 |
| GRU, + weather | 0.0303 → 0.0430 | 0.0319 → 0.0533 | 0.0518 → 0.0661 | 0.483 / 0.743 | 0.890 / 0.892 |
| GRU, full context | 0.0297 → 0.0425 | 0.0324 → 0.0532 | 0.0518 → 0.0661 | 0.477 / 0.744 | 0.889 / 0.892 |
| CNN-LSTM, energy only | 0.0323 → 0.0447 | 0.0313 → 0.0529 | 0.0493 → 0.0638 | 0.502 / 0.717 | 0.891 / 0.895 |
| CNN-LSTM, + weather | 0.0322 → 0.0425 | 0.0321 → 0.0533 | 0.0508 → 0.0655 | 0.477 / 0.736 | 0.890 / 0.895 |
| CNN-LSTM, full context | 0.0317 → 0.0430 | 0.0317 → 0.0529 | 0.0500 → 0.0641 | 0.483 / 0.721 | 0.891 / 0.893 |
| Transformer, energy only | 0.0276 → 0.0429 | 0.0313 → 0.0527 | 0.0505 → 0.0646 | 0.482 / 0.727 | 0.892 / 0.893 |
| Transformer, + weather | 0.0275 → 0.0427 | 0.0321 → 0.0531 | 0.0512 → 0.0660 | 0.479 / 0.742 | 0.893 / 0.892 |
| Transformer, full context | 0.0279 → 0.0428 | 0.0326 → 0.0533 | 0.0515 → 0.0652 | 0.481 / 0.734 | 0.892 / 0.894 |

### Reading the results

**DFAB**

- **Weather dominates, through PV.** Every algorithm improves sharply with weather. At 15 min, validation MAE drops from 0.19–0.22 to 0.14–0.17. Day-ahead, it drops from 0.44–0.50 to 0.29–0.32, and test MASE from 0.83–0.92 to 0.53–0.58.
  - The target is net of PV, so the irradiance at the target time is the main input.
  - That irradiance is **observed**, not forecast (§7.1). DFAB's weather results are therefore the most optimistic (loosest) upper bound of the three buildings: with a real day-ahead irradiance forecast, the day-ahead gain will be smaller. The size of that gap is not measured (phase C, archived forecasts).
- **The synthetic schedule adds nothing consistent.** For the classical models, full context and + weather differ by at most 0.002 kW (XGBoost at 60 min). For the deep models it helps some and hurts others: for example, GRU day-ahead test MAE goes from 0.2965 to 0.3122, and Transformer at 15 min from 0.1849 to 0.1813.
- **Deep against classical:**
  - **At 15 min, deep is modestly better.** The best model on validation is GRU + weather (0.1438 → test 0.1790). The best classical model on validation is random forest + weather (0.1522 → 0.1910), so the gain is 6% on test (one split and one seed, not tested for significance, §7.4).
  - **Day-ahead, deep is not clearly better.** The deep models with weather reach a test MAE of 0.287–0.312 against 0.290–0.304 for the classical models. The best test value, Transformer + weather at 0.2867, is 1% below random forest's 0.2900. That is within the noise of one split and one seed.
- **Test MAE is 13–25% higher than validation at 15 min.** One possible contributor: the DFAB test year has 15.6% gap-filled targets, against 2.5% in validation. Test MAE on measured targets only is not computed, so this is not established. Day-ahead coverage on measured targets only stays at 0.902–0.906 (`test_h1440_coverage_measured`).
- **Intervals:** test coverage is 0.898–0.907 at 15 min and day-ahead, for every model.

**UMAR**

- **Deep models are much better at every horizon:**
  - **15 min:** validation 0.0275–0.0323 against 0.0386–0.0456 for the classical models; test 0.0421–0.0447 against 0.0563–0.0621.
  - **Day-ahead:** test MASE 0.72–0.74 against 1.04–1.33.
  - **No classical model beats seasonal naive day-ahead on test.** Random forest is the weakest model at 15 min and day-ahead (day-ahead MASE 1.31–1.33).
- **Context does not matter.** At 15 min, weather and the schedule change no model by more than about 0.001 kW on validation, or 0.002 kW on test. UMAR's load is small (0.13–0.58 kW) and is driven by its own recent values.
- **Test MAE is 32–56% higher than validation at 15 min for every model** (34–69% at 60 min, 26–37% day-ahead). The test year differs from the earlier years for all algorithms alike, so the ranking holds but the absolute values do not transfer.
- **Early stopping keeps only 1–5 epochs for every day-ahead deep model,** as on SolAce.
- **Intervals:** coverage is 0.889–0.897. That is slightly below 90% but within 1.1 points.

### Model selection (rule unchanged; nothing activated)

| Building | Rule's choice (lowest validation MAE at 15 min) | Validation → test MAE at 15 min | Best classical by the same rule |
| --- | --- | --- | --- |
| DFAB | GRU + weather | 0.1438 → 0.1790 | random forest + weather, 0.1522 → 0.1910 |
| UMAR | Transformer + weather | 0.0275 → 0.0427 | XGBoost + weather, 0.0386 → 0.0567 |

- On UMAR's test year, the rule's choice is not the best deep model: GRU energy-only reaches 0.0421. The difference is 0.0006 kW, well inside single-split noise.
- Activating either model is the owner's decision. For DFAB, the choice rests on perfect-weather inputs.

## 10. Serving fixes (service 0.4.0, contract 1.2.0)

### One ACTIVE model per building and target

- **Before:** the unique index `model_one_active_idx` (V5) allowed one ACTIVE model per module and building. A building could therefore not serve, for example, total load and HVAC power forecasts at the same time.
- **Migration V12** changes this for forecasting only:
  - one ACTIVE forecasting model per building **and target** (`metrics ->> 'target'`);
  - a check constraint requires every ACTIVE forecasting model to name its target;
  - every other module keeps the V5 rule unchanged.
- **Activation** (`POST /v1/models/{id}/activate`) demotes only the ACTIVE model with the same building and target.
- **Serving:** the forecast and expected-consumption endpoints already select the ACTIVE model by building and target, so nothing else changes.
- **Contract 1.2.0** describes the new behaviour; no schema changes.
- **Applied** to the local database on 2026-12-23, by Flyway when the backend was recreated from `main` (§14).
- No model was activated.

### Clipping at 0 for targets that cannot be negative

- **Which targets are clipped:** a model's target counts as non-negative when either:
  - its point type cannot be negative by definition: `electric_power_gross`, `heating_power` or `cooling_power`;
  - or it never went below zero in the training split. This applies to `electric_power_total`, which can be a net load with PV.
- **The flag:** it is stored as `metrics.target_nonnegative`. It is set at training. Existing models were flagged by `experiments flag-nonnegative`, which reads the training split only:
  - SolAce gross: yes (by definition);
  - UMAR total: yes (never negative in training);
  - DFAB total: **no** (net load, 33% negative).
- **Serving.** For a flagged target, the forecast value, its lower and upper bounds, and the expected-consumption values are clipped at 0. An assumption with field `clipping` says so.
- **Evaluation** applies the same clipping, so the metrics describe what is served.
  - **Existing models were not re-scored on the test year.** Their stored test metrics are unclipped, which keeps the test year's one-time scoring.
  - For a target that is truly non-negative, clipping can only lower the absolute error, narrow the interval and keep or raise coverage.
  - **Exception: SolAce's measured gross load.** It is negative in 133 of 66,000 training readings (0.2%, down to −1.0 kW). These are measurement artefacts of a quantity that cannot be negative. On such rows a clipped interval can miss the true value where the unclipped one would have covered it. The effect on coverage is at most the share of such rows.

## 11. Weather: upper and lower bound (service 0.5.0, contract 1.3.0)

### Why no archived forecast was used

The plan was to replace the perfect-weather proxy with archived weather forecasts from Open-Meteo. I checked the Historical Forecast API on 2026-12-23 with probe requests of a few kB each.

- **The European models start too late.** The ICON models (DWD) and MeteoSwiss ICON-CH start between November 2022 and July 2025, after our training and validation years.
- **The models that cover 2019–2023 are not forecasts here.** The `ecmwf_ifs` series returns 2019–2023 values, but for this site its solar radiation is **identical**, hour for hour, to the reanalysis archive. I compared 2019-07-01, 2020-07-01, 2021-08-01, 2022-08-01 and 2023-03-01. Temperature differs only by a constant elevation offset of 0.3 K. These values are a stitched near-analysis, not forecasts.
- **Real day-ahead archives start too late.** Forecasts issued one day ahead (the Previous Runs API) mostly start in January 2024, after our test year.

Downloading the series would therefore have changed nothing while appearing to fix the limitation. No file was downloaded, and `data/raw` is unchanged.

### Lower bound: `ENERGY_WEATHER_KNOWN`

- **Inputs:** this context set adds only weather observed **up to the issue time**:
  - the value now;
  - the 24-hour mean;
  - for horizons under one day, the value one day before the target time.
- **No look-ahead:** a test changes all weather after the issue time and checks that the feature row is unchanged.
- `ENERGY_WEATHER`, which uses observed weather at the target time, stays the upper bound. A real weather forecast is expected to lie between the two (not guaranteed: a model trained on noisy forecasts could fall outside).
- **Models:** all seven algorithms were trained on the three buildings with the defaults and the unchanged protocol (2026-12-22, 21:31–22:49 UTC). Each was scored once on the test year.
- Evaluation now also reports MAE on **measured targets only** (`test_h{h}_mae_measured`), so the effect of gap-filled targets is visible.

**Test MAE (kW), with the range over the seven algorithms:**

| Building | Horizon | `ENERGY_ONLY` (§5, §8, §9) | `ENERGY_WEATHER_KNOWN` (lower bound) | `ENERGY_WEATHER`, perfect weather (upper bound; §5, §8, §9) |
| --- | --- | --- | --- | --- |
| DFAB | 15 min | 0.228–0.255 | 0.227–0.248 | 0.179–0.192 |
| DFAB | day-ahead | 0.447–0.496 (MASE 0.83–0.92) | 0.438–0.489 (MASE 0.81–0.91) | 0.287–0.304 (MASE 0.53–0.56) |
| SolAce | 15 min | 0.0152–0.0188 | 0.0160–0.0195 | 0.0147–0.0190 |
| SolAce | day-ahead | 0.0630–0.0762 | 0.0627–0.0750 | 0.0625–0.0754 |
| UMAR | 15 min | 0.0421–0.0618 | 0.0425–0.0626 | 0.0425–0.0620 |
| UMAR | day-ahead | 0.0638–0.1161 | 0.0647–0.1208 | 0.0655–0.1184 |

- **DFAB:**
  - **Almost all of the weather gain comes from knowing the future weather.** With known weather only, the best day-ahead model, CNN-LSTM, reaches a test MAE of 0.438 kW (MASE 0.81). That is 2% better than the best energy-only model (0.447) and far from the 0.287 reached with perfect weather.
  - **At 15 min,** known weather does not help on test: 0.227 against 0.228.
  - **The §9 statement still holds:** DFAB's weather results are an upper bound, and the gap is large. A deployed DFAB forecaster needs a real irradiance forecast. Its value is expected to lie between MASE 0.81 and 0.53 day-ahead and is not measured here.
- **SolAce and UMAR:** the best model with known weather is within 0.0013 kW of the best with perfect weather, and energy only is as close. Weather does not matter for these two units, so their results do not depend on the perfect-weather assumption.
- **Gap-filled targets:** the measured-only MAE is close to the all-row MAE.
  - DFAB's validation-to-test gap is at 15 min (best known-weather model: about 0.193 on validation against 0.229 on test); day-ahead there is almost none (CNN-LSTM 0.4347 → 0.4375).
  - DFAB 15 min on test: 0.2279–0.2500 measured only, against 0.2272–0.2484 on all rows.
  - So DFAB's 15.6% gap-filled test targets do not explain its validation-to-test gap (§9).
- **Like for like:** the SolAce known-weather test MAEs are clipped at 0 (its models are flagged non-negative, §10), while the older SolAce energy-only and perfect-weather test MAEs were scored before clipping and not re-scored. Clipping can only lower MAE, and the effect on SolAce is tiny.

## 12. Day-ahead improvement attempt: validation-selected ensemble (not adopted)

### Method

The aim was to improve accuracy, especially day-ahead, without refitting anything and choosing on the validation year only.

- **Candidates:** the registered models of one building, target and context set, one per algorithm: the ACTIVE one, otherwise the oldest READY one.
- **Selection, for each horizon:**
  - rank the candidates by validation MAE;
  - average the best *k*, for *k* from 1 to 5;
  - keep the *k* with the lowest validation MAE. On a tie the smaller *k* wins, and *k* = 1 means "no ensemble".
- **Registration and scoring:** the ensemble is registered as algorithm `ensemble`, with its members inside the artefact. It is served and evaluated like any other model and was scored **once** on the test year.
- **Runs:** six ensembles, on `ENERGY_WEATHER` and `ENERGY_WEATHER_KNOWN` for the three buildings (2026-12-22, 22:49–22:54 UTC).
- **Optimism:** the ranking and *k* both use the validation year, so the ensemble's validation MAE is slightly optimistic. The test year is the honest check.

### Results (MAE in kW, test year; "single" = the best model on validation at that horizon)

| Building | Context | Horizon | Single (validation → test) | *k* | Ensemble (validation → test) | Test change |
| --- | --- | --- | --- | --- | --- | --- |
| DFAB | perfect weather | 15 min | GRU 0.1438 → 0.1790 | 5 | 0.1420 → 0.1785 | −0.3% |
| DFAB | perfect weather | day-ahead | Transformer 0.2907 → 0.2867 | 3 | 0.2906 → 0.2921 | **+1.9%** |
| DFAB | known weather | 15 min | random forest 0.1927 → 0.2290 | 4 | 0.1882 → 0.2239 | −2.2% |
| DFAB | known weather | day-ahead | CNN-LSTM 0.4347 → 0.4375 | 1 | = single | 0 |
| SolAce | perfect weather | 15 min | CNN-LSTM 0.0147 → 0.0147 | 4 | 0.0146 → 0.0154 | **+4.6%** |
| SolAce | perfect weather | day-ahead | CNN-LSTM 0.0447 → 0.0626 | 3 | 0.0445 → 0.0623 | −0.5% |
| SolAce | known weather | 15 min | LSTM 0.0152 → 0.0160 | 3 | 0.0150 → 0.0159 | −0.6% |
| SolAce | known weather | day-ahead | LSTM 0.0452 → 0.0630 | 3 | 0.0449 → 0.0626 | −0.8% |
| UMAR | perfect weather | 15 min | Transformer 0.0275 → 0.0427 | 1 | = single | 0 |
| UMAR | perfect weather | day-ahead | CNN-LSTM 0.0508 → 0.0655 | 1 | = single | 0 |
| UMAR | known weather | 15 min | Transformer 0.0279 → 0.0431 | 1 | = single | 0 |
| UMAR | known weather | day-ahead | CNN-LSTM 0.0510 → 0.0647 | 1 | = single | 0 |

### Reading

- **Day-ahead, the ensemble does not help.**
  - The test changes are −0.8% to +1.9%, and on DFAB with perfect weather the ensemble is worse.
  - On validation the ensemble gains at most 0.0003 kW day-ahead.
  - For UMAR and for DFAB with known weather, validation already picks *k* = 1.
- **At 15 min** the result is mixed:
  - DFAB with known weather improves by 2.2%; at 60 min the test changes are −1.9% to +1.1%;
  - SolAce with perfect weather is 4.6% worse on test (0.0154 against 0.0147), although validation preferred *k* = 4.
- **None of these differences is tested for significance.**
- **Decision:** the ensemble is **not adopted**. The selection rule and the registered single models stay as they are. The six ensemble models stay READY in the registry as a documented negative result, and none was activated.
  - A READY ensemble is never served by a context-set lookup (`registry.find`), because its validation MAE is optimistic by construction and would otherwise win the lookup. It is served only by explicit `model_id` or once activated.
  - Serving cost: an ensemble calls every member, so one with several deep members multiplies the helper calls per forecast, including the rolling-interval recompute. Weigh this before activating one.
- **No honest day-ahead improvement was found on validation that held on test.** Day-ahead skill stays at:
  - MASE 0.80–0.83 for the deep models on SolAce (§8);
  - 0.72–0.74 on UMAR (§9);
  - 0.81–0.91 on DFAB with known weather (§11).

## 13. Rolling-origin backtest with seeds and significance tests

### Protocol (fixed before any result; `forecasting/backtest.py`)

- **Origins:** four whole-day origins split the validation year (Jul 2021–Jun 2022) into four blocks. Fold *k* fits on the training split plus the validation rows before origin *k*, and scores the next block. The purge between issue and label times is the same as between splits. Fold 0 is the registered models' own setting.
- **The test year is never loaded.** Data end at the end of the validation split, and an assertion checks every label time.
- **Settings:** default hyperparameters for every algorithm, as for the registered models. Seeds 42, 43 and 44 for random forest, XGBoost and the deep models; ridge regression is deterministic and fitted once.
- **Horizons:** 15 min and day-ahead.
- **Loss:** absolute error per row, averaged over seeds. CV MAE pools the four folds. CV MASE divides it by the seasonal-naive MAE on the same rows (the definition of §2).
- **Significance:** a Diebold-Mariano test on daily mean loss differences against the algorithm with the lowest CV MAE.
  - Variance: Newey-West, lag floor(days^(1/3)), with the Harvey-Leybourne-Newbold small-sample correction and two-sided Student-t p-values.
  - Holm correction over the comparisons of one building, context and horizon.
  - One planned comparison more (not Holm-adjusted): the best deep model against the best classical model.
- **Scope (fixed and committed on 2026-12-22 at 21:23 UTC (author date of the scope commit; its committer date changed when the branch was rebased), before any backtest finished; approved by the project owner to save laptop time):**
  - The deep models (LSTM, GRU, CNN-LSTM, Transformer) are backtested on `ENERGY_WEATHER` only, on all three buildings.
  - The classical models (ridge, random forest, XGBoost) are backtested on all three specification context sets.
  - Reason: in the phase A/B ablation (§8, §9) the context set barely changed deep-model accuracy, and `ENERGY_WEATHER` is the set the unchanged selection rule picked for the deep models on all three buildings.
  - **The deep models were not cross-validated on `ENERGY_ONLY` or `ENERGY_WEATHER_OCCUPANCY`.** The best-deep vs best-classical comparison is made on `ENERGY_WEATHER`.
  - The `ENERGY_WEATHER` runs, all seven algorithms, started at 21:02 UTC, before the scope was written into the code (they were already the planned default context). So their JSON files have no `scope` field and their models no `cv_scope` metric; the other six files and their models have both.
- **Outputs:**
  - JSON files with the daily loss series in `data/derived/forecasting/backtests/` (nine files).
  - `cv_*` metrics on the matching READY or ACTIVE models (same building, target, algorithm and context set).
- **Run time:** the `ENERGY_WEATHER` runs took 4.1–4.8 h per building, finishing at 01:09–01:53 UTC on 2026-12-23. The classical runs on the other two context sets took 10–17 min each.

### Results on `ENERGY_WEATHER` (CV MAE in kW, CV MASE in brackets; p = Holm-adjusted Diebold-Mariano p-value against the best)

| Building | Horizon | Best | Not significantly worse than the best (p ≥ 0.05) | Significantly worse (p < 0.05) |
| --- | --- | --- | --- | --- |
| SolAce | 15 min | CNN-LSTM 0.0147 (0.27) | none | GRU 0.0150, LSTM 0.0150, Transformer 0.0157, random forest 0.0163, ridge 0.0180, XGBoost 0.0180 (all p < 0.001) |
| SolAce | day-ahead | GRU 0.0438 (0.81) | CNN-LSTM 0.0440 (p 0.78), LSTM 0.0441 (0.78), Transformer 0.0442 (0.56) | ridge 0.0494, random forest 0.0507, XGBoost 0.0518 (all p < 0.001) |
| DFAB | 15 min | CNN-LSTM 0.1459 (0.29) | random forest 0.1464 (p 0.76), XGBoost 0.1502 (0.08) | GRU 0.1482, LSTM 0.1482, Transformer 0.1485, ridge 0.1682 (all p < 0.001) |
| DFAB | day-ahead | GRU 0.2872 (0.57) | XGBoost 0.2878, Transformer 0.2881, random forest 0.2891, CNN-LSTM 0.2897 (all p 1.00) | LSTM 0.2918 (p 0.002), ridge 0.3145 (p < 0.001) |
| UMAR | 15 min | GRU 0.0248 (0.46) | CNN-LSTM 0.0257 (p 0.19) | Transformer 0.0263, LSTM 0.0280, XGBoost 0.0349, random forest 0.0372, ridge 0.0373 (all p < 0.001) |
| UMAR | day-ahead | CNN-LSTM 0.0479 (0.90) | Transformer 0.0480 (p 0.66) | GRU 0.0488 (p 0.017), LSTM 0.0493 (0.006), ridge 0.0661, XGBoost 0.0700, random forest 0.0778 (all p < 0.001) |

**Best deep vs best classical (planned comparison, `ENERGY_WEATHER`; unadjusted DM p-value):**

| Building | 15 min | Day-ahead |
| --- | --- | --- |
| SolAce | CNN-LSTM 0.0147 vs random forest 0.0163, p < 0.001 | GRU 0.0438 vs ridge 0.0494, p < 0.001 |
| DFAB | CNN-LSTM 0.1459 vs random forest 0.1464, p 0.76 | GRU 0.2872 vs XGBoost 0.2878, p 0.86 |
| UMAR | GRU 0.0248 vs XGBoost 0.0349, p < 0.001 | CNN-LSTM 0.0479 vs ridge 0.0661, p < 0.001 |

**Classical models on the other context sets (best per building and horizon, CV MAE):**

| Building | Horizon | `ENERGY_ONLY` | `ENERGY_WEATHER` | `ENERGY_WEATHER_OCCUPANCY` |
| --- | --- | --- | --- | --- |
| SolAce | 15 min | random forest 0.0163 | random forest 0.0163 | random forest 0.0162 |
| SolAce | day-ahead | ridge 0.0500 | ridge 0.0494 | ridge 0.0490 |
| DFAB | 15 min | random forest 0.1914 | random forest 0.1464 | random forest 0.1465 |
| DFAB | day-ahead | XGBoost 0.4493 | XGBoost 0.2878 | XGBoost 0.2872 |
| UMAR | 15 min | XGBoost 0.0347 | XGBoost 0.0349 | XGBoost 0.0349 |
| UMAR | day-ahead | ridge 0.0658 | ridge 0.0661 | ridge 0.0673 |

**Seed spread:** the standard deviation of CV MAE over the three seeds is at most 0.0036 kW, apart from DFAB LSTM day-ahead (0.0107). For SolAce and UMAR it is at most 0.0023 kW.

### Reading

- **The deep models' advantage is real on SolAce and UMAR, at both horizons.** Every deep model beats every classical model there, and the planned comparison has p < 0.001 on both buildings. On UMAR day-ahead the classical models are worse than seasonal naive (CV MASE 1.24–1.46), while the deep models reach 0.90–0.92. This confirms §8 and §9 with four origins and three seeds instead of one split and one seed.
- **On DFAB the deep models are not better.** Best deep vs best classical gives p 0.76 at 15 min and 0.86 day-ahead. Day-ahead, five of the seven models cannot be told apart. The "modest" deep gain at 15 min in §9 was within the noise.
- **Which deep model is best is settled in only two of six cases.** At 15 min on SolAce and DFAB the best deep model (CNN-LSTM) is significantly ahead of the other deep models (on DFAB, random forest and XGBoost tie with it). Day-ahead on SolAce all four deep models tie; elsewhere one or two deep models tie with the best.
- **The single-split selection is supported on SolAce; on DFAB and UMAR the backtest does not support it, but this is not conclusive:**
  - SolAce: the rule picked CNN-LSTM + weather (§8), and CNN-LSTM is also the backtest's best at 15 min, significantly ahead of all others.
  - DFAB: the rule would pick GRU + weather (§9). At 15 min, the horizon the rule uses, the seed-averaged GRU loses to CNN-LSTM (0.1482 against 0.1459, p < 0.001). CNN-LSTM in turn is not significantly better than random forest.
  - UMAR: the rule would pick Transformer + weather (§9). At 15 min the seed-averaged Transformer loses to GRU (0.0263 against 0.0248, p < 0.001).
  - **Caveat:** the p-values hold for seeds 42–44 averaged; seed-to-seed variance is not in them. In both cases the gap (0.0023 and 0.0015 kW) is about the size of GRU's seed spread (standard deviation 0.0036 on DFAB, 0.0023 on UMAR). So a single seed-42 GRU, as registered, could rank differently. Per-seed MAE was not kept by these runs; the backtest now stores it (`seed_mae`) for future runs.
  - Nothing was activated, and the selection rule is unchanged. The backtest evidence is stored next to each model (`cv_*`), for an activation decision by the project owner.
- **Context for the classical models:** occupancy adds nothing anywhere (the best model changes by at most 0.0012 kW). Weather matters only on DFAB, and that gain is perfect-weather look-ahead (§11).
- **Seeds:** the seed spread (at most 0.0036 kW, apart from DFAB LSTM day-ahead at 0.0107) is small against the gaps between deep and classical models on SolAce and UMAR, so those conclusions do not depend on the seed. It is as large as the gaps between deep models, so rankings among the deep models from one seed are not reliable.
- **Limits:**
  - Four folds within one year cannot show behaviour under a regime change like the test-year load shift (§4).
  - Holm covers only the comparisons of one building, context and horizon; there is no correction across horizons, buildings or context sets. The best-deep vs best-classical p-value is unadjusted.
  - The best model is chosen on the same data it is tested against, so p-values against it are optimistic, and "not significantly worse" does not make a model confidence set. The deep-vs-classical comparison also compares two selected winners.
  - The tests weigh days equally (daily mean loss), while CV MAE pools rows; days with fewer rows weigh a little more in the tests.
  - The Harvey-Leybourne-Newbold correction uses the Newey-West lag as its horizon, which is slightly conservative for daily losses (for example DFAB 15-min XGBoost: p 0.039 instead of 0.036 before Holm).
  - The deep models were not backtested on the other two context sets (scope above).

## 14. Activated models (2026-12-23)

The project owner approved activating one model per building. Selection used the unchanged rule (lowest validation MAE at 15 min, ensembles excluded) within `ENERGY_WEATHER_KNOWN`, the context set that uses only weather observed by the issue time (§11), so the served models need no future weather. Test-year and backtest figures were not used for the choice.

| Building | Target | ACTIVE model | Validation MAE h15 (kW) | Test MAE h15 (kW) | Test MASE h1440 |
| --- | --- | --- | --- | --- | --- |
| `b-solace` | `electric_power_gross` | LSTM | 0.0152 | 0.0160 | 0.821 |
| `b-dfab` | `electric_power_total` | random forest | 0.1927 | 0.2290 | 0.850 |
| `b-umar` | `electric_power_total` | Transformer | 0.0279 | 0.0431 | 0.743 |

- SolAce's previous ACTIVE model (random forest, full context; test MASE h1440 1.004) is now READY. DFAB and UMAR had no ACTIVE model before.
- On DFAB, random forest and the deep models are within 0.0006 kW on validation, in line with the backtest finding that deep models are not better there (§13).
- **How it was done:** the backend route `POST /models/{module}/{model_id}/activate` is in the contract but not implemented, and no service client is allowed scope `ml:train`. Activation therefore ran S1's own `registry.activate` as the `bm_forecasting` login, through `run-ml.sh`: the same code and transaction as S1's activate endpoint.
- **Checked:** the local stack was rebuilt from `main`; Flyway applied V11 and V12; `POST /api/v1/forecasts` returned 200 with context `ENERGY_WEATHER_KNOWN` for all three buildings; `tests/e2e/smoke-backend.sh` passed (12 of 12).

## 15. HVAC status as an input (service 0.6.0, contract 1.4.0)

The project document lists HVAC status among the forecasting inputs; until now no model used it. Lighting load, also listed,
is still not an input: only ROBOD measures it, and ROBOD has no building meter to forecast.

### Protocol (written 2026-12-31, before any model with this input was trained)

- **Input set `ENERGY_WEATHER_KNOWN_HVAC`** = `ENERGY_WEATHER_KNOWN` (§11) plus the building's HVAC status up to the issue time:
  heating, cooling or HVAC power, the mean valve opening of the zones and the share of valves open (each now, mean of the last
  hour, mean of the last 24 hours), and whether the HVAC runs (any power above 0.1 kW or any valve more than 5% open).
  Nothing after the issue time is used. A signal that is itself the forecast target is left out.
- **Models:** all seven algorithms with default settings on SolAce, DFAB and UMAR, trained on the training split and scored on
  validation, as every earlier model. The comparison is with the registered `ENERGY_WEATHER_KNOWN` model of the same algorithm.
- **The test year is not read** for this section. Any test scoring needs the owner's approval first, and happens once.
- **Candidate** per building: the unchanged rule, lowest validation MAE at 15 min within the new set.
- **Recommended instead of the ACTIVE model only if all hold on validation:**
  1. MAE at 15 min at least 2% lower than the ACTIVE model's;
  2. the daily loss difference at 15 min is significant (Diebold-Mariano as in §13, p < 0.05);
  3. no other horizon more than 1% worse;
  4. if the candidate or the ACTIVE model is stochastic, 1 also holds for the mean over seeds 42, 43 and 44.
- **Known weakness:** validation has been used for earlier choices, and the candidate is the best of seven, so its advantage is
  optimistic. The comparison per algorithm is therefore reported for all seven, not only for the best.
- **Expected consumption** (used by anomaly detection) must not use HVAC status: a model that knows the heating is on would call
  wasteful heating normal. Without an explicit `context_set` it falls back to `ENERGY_WEATHER_KNOWN` if the ACTIVE model uses HVAC.

### Results (2026-12-31, validation year; the test year was not read)

**HVAC status does not improve the forecasts.** All 21 models (seven algorithms, three buildings, seed 42) were compared with
the same algorithm without HVAC status, on identical rows (`forecasting.experiments compare`; values stored on the models as
`cmp_*`). "Clear" means p < 0.05 after Holm's correction over the seven algorithms of one building and horizon.

| | Comparisons | Lower error | Higher error | Clearly lower | Clearly higher | Mean change |
|---|---|---|---|---|---|---|
| All | 84 | 22 | 62 | 6 | 22 | +1.0% |
| SolAce | 28 | 5 | 23 | 1 | 10 | +1.3% |
| DFAB | 28 | 12 | 16 | 2 | 4 | +0.2% |
| UMAR | 28 | 5 | 23 | 3 | 8 | +1.5% |

Best new model of each building against the ACTIVE one (change in MAE; negative is better):

| Building | New | ACTIVE | 15 min | 30 min | 60 min | 1 day | Rules |
|---|---|---|---|---|---|---|---|
| SolAce | CNN-LSTM | LSTM | −2.0% (p < 0.001) | −0.6% | 0.0% | +2.5% | fails 1 (−1.97%, needs −2%) and 3 |
| DFAB | CNN-LSTM | random forest | −1.1% (p = 0.09) | +1.2% | −0.9% | −6.6% | fails 1, 2 and 3 |
| UMAR | Transformer | Transformer | +0.5% (p = 0.74) | +4.3% | +4.5% | +1.9% | fails 1, 2 and 3 |

- **No model is recommended.** The ACTIVE models stay. Rule 4 (three seeds) was not reached, so no further seeds were trained.
- DFAB's −6.6% at one day is not an HVAC effect: the CNN-LSTM without HVAC status is already 5.8% better than the ACTIVE model
  there; HVAC status adds −0.9% (not significant).
- **Likely reason:** on validation, the HVAC signals are only weakly correlated with the electrical load (at most 0.34 in size, DFAB's
  HVAC power; 0.20 or less elsewhere). They are thermal power and valve positions, and the load's own history is already an input.
- **Limits:** one seed per model, so a single deep-model difference also contains training randomness; the significance test
  covers days, not seeds. The random forest, XGBoost and linear models, which vary least, show the same picture.
- The input stays available as `ENERGY_WEATHER_KNOWN_HVAC` for buildings where HVAC drives the electrical load.

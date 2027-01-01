# Project status

Last updated: 2026-12-31

## Done

- Requirements, dataset assessment, specification review and decisions (Claude Doc: "BuildingMind — Research & System Requirements Analysis", sections 0–17).
- External datasets downloaded and verified in `data/external/` (ROBOD, ASHRAE DB II, LBNL FDD fan-coil, ElCom tariffs, NEST raw 1-min + metadata).
- System architecture and module API contracts (`docs/architecture/`), five Mermaid diagrams (`docs/diagrams/`), example dataset mapping.
- Repository skeleton.
- Raw data in place and verified: 3 NEST CSVs in `data/raw/`, Open-Meteo hourly weather (`data/raw/weather/`), canton Zurich holidays (`data/raw/calendar/`), UNIGE hourly carbon (`data/raw/carbon/`); all logged in `data/external/README.md`.
- Finding: NEST timestamps are Swiss local time with DST, not UTC; ingestion must convert (see `data/external/README.md`, Time zones).
- **Build step 1 — contracts v1** (branch `feat/contracts-v1`): OpenAPI 3.1 for all nine APIs (`contracts/openapi/`), shared components, 9 event schemas, dataset-mapping schema, validation script (21 examples, 0 failures; negative test catches bad types, ranges, enums, duplicate operationIds, broken `$ref`s, invalid mappings), Prism mock compose file (not yet run).

- **Build step 2 — backend foundation** (branch `feat/backend-foundation`):
  - `docker-compose.yml` with PostgreSQL 16.16 and Keycloak 26.8.2 (realm, roles, frontend and dev clients), backend image pinned by digest; `.env` generator and dev-user script.
  - Flyway migrations V1–V7: 15 schemas, 149 tables, monthly `ts.observation` partitions 2019–2027, least-privilege group roles and grants (verified: backend cannot edit audit entries or write other modules' tables).
  - Spring Boot 4.1 modular monolith: security (Keycloak JWT, issuer + audience checks, role hierarchy), `/me`, buildings, telemetry series, datasets (upload with SHA-256, mapping validation against the contract schema, capability manifest, ingestion job), jobs, audit; RFC 9457 errors with stable codes and trace ids.
  - Tests: 21 backend tests (Testcontainers PostgreSQL, Spring Modulith boundary check) pass; end-to-end smoke test with real Keycloak tokens: 12/12 pass; a valid token from another realm is rejected.
- **Build step 3 — data ingestion** (branch `feat/data-ingestion`):
  - `ml-services/common` (`bm_common`): settings, DB access, service-token checks, service envelope, RFC 9457 errors, job worker, outbox, canonical point-type registry (63 types) with unit conversion.
  - `ml-services/data-ingestion`: adapters `wide_csv`, `per_entity_csv`, `survey_rows`, `scenario_runs`; DST-aware time handling; quality codes; 15-min resampling; FastAPI app (contract endpoints) and job worker; `python -m ingestion.context` for holidays, carbon, tariffs; Docker image and compose profile `ml`.
  - Migration V8 (dataset runs, ingestion grants); `bm_ingestion` login script; nine dataset mappings in `contracts/dataset-mappings/`.
  - Real data loaded through the backend API: NEST ×3 (12.9 M readings), Open-Meteo ×3, ROBOD (123 points), ASHRAE DB II (109,033 records), LBNL (49 runs as Parquet), 45 holidays, 8,760 carbon hours, 315 tariffs.
  - Tests: 22 ingestion tests (real PostgreSQL, run as the least-privilege login), backend 21/21, end-to-end smoke 12/12. Real-data run found and fixed three bugs (empty-bucket sums, run-id sign collision, smoke test touching real data).
- **Build step 4a — S1 forecasting** (PR #1, merged into `main`):
  - `ml-services/forecasting`: direct multi-horizon models (15, 30, 60, 1440 min), context sets ENERGY_ONLY / ENERGY_WEATHER / ENERGY_WEATHER_OCCUPANCY, algorithms linear (ridge), random forest, XGBoost; 90% intervals from validation residuals; model registry in `ml.model` with SHA-256-checked artefacts; train/evaluate jobs; `/v1/forecasts`, `/v1/expected-consumption`, model endpoints; ablation CLI; Docker image and compose services.
  - Assumptions: observed weather at the target time stands in for a weather forecast; synthetic occupancy is used only as a known schedule input.
  - `bm_common.metrics` (MAE, RMSE, MAPE excluding near-zero loads, sMAPE, MASE, CV(RMSE), R²); migration V9 (ML services queue jobs); `bm_forecasting` login; `run-ml.sh`.
  - Real data: context ablation on SolAce gross power, 3 algorithms x 3 contexts, validated and tested (36 horizon models, metrics in `ml.model`); best on validation (random forest, full context) was ACTIVE for `b-solace` until 2026-12-23.
  - Independent review fixes (service 0.2.0), retrained and re-evaluated on 2026-12-06; method and all numbers in [`docs/research/S1_FORECASTING.md`](docs/research/S1_FORECASTING.md):
    - H1: every malformed input is a 400 with the field (times need a UTC offset; types, horizons, hyperparameters, splits checked); unknown building is 404.
    - H2: XGBoost early-stops on the last 15% of the training split (purged, 1-day embargo) and is refit on the full training split; the validation year is used only for selection and calibration, the test year only for final scoring. Labels never cross split boundaries.
    - H3: the ~79% day-ahead coverage came from in-sample calibration plus a higher, more variable test-year load (not from missing data, DST or boundaries). Served intervals are now rolling 56-day residual quantiles (past data only), chosen on validation: test day-ahead coverage 88–89% (static 78–80%), but 61–78% wider. Coverage is stored on all rows and on measured targets only.
    - Day-ahead, XGBoost now stops at 8–9 trees and is the weakest model on validation; linear is the most accurate on test; no model beats seasonal naive by much day-ahead (MASE 0.90–1.00).
  - Tests: 58 forecasting tests (real PostgreSQL, least-privilege login, contract checks, malformed-input, leakage and interval-causality regressions, tampered-artefact refusal, fresh-process startup); ingestion 22/22, backend 21/21, smoke 12/12, contracts 0 failures.
  - Deep models (service 0.3.0, contract 1.1.0, `feat/s1-deep-models`): LSTM, GRU, CNN-LSTM and Transformer in PyTorch (CPU, 6k–15k parameters), each over the last 32 load values plus the context set's features; epochs by early stopping on the purged last 15% of training, then refit; same splits, intervals, registry and selection. PyTorch runs in a helper process (`python -m forecasting.nets`), because PyTorch and XGBoost crash in one process on macOS (different OpenMP runtimes).
    - SolAce, 4 algorithms x 3 contexts trained and tested on 2026-12-22 (48 horizon models, metrics in `ml.model`; research doc §8). At every horizon, validation and test MAE are below every classical model for 11 of 12 deep models (the Transformer with full context ties at 15 min on validation and is worse on test): best by validation, CNN-LSTM + weather, test MAE 0.0147 kW at 15 min (ACTIVE random forest 0.0183); day-ahead test MASE 0.80–0.83 (classical 0.90–1.00). One split and one seed only.
    - Random forest stays ACTIVE; no deep model was activated. Without an ACTIVE model the unchanged rule would select CNN-LSTM + weather.
    - Review of PR #35: helper killed and restarted after any failure or time-out, reply channel moved off fd 1, failed deep jobs not retried, laptop limits (sequence_steps ≤ 192, batch_size ≤ 2048, Transformer memory budget).
    - Tests: 78 forecasting tests (20 new: sequence features are past-only, determinism and pickling, early stopping on the inner split only, spies proving validation and test rows are never seen, serving and evaluation, malformed deep requests, PyTorch kept out of the service process, XGBoost and PyTorch in one job, helper crash and time-out recovery, Transformer memory budget, no retry of failed deep jobs).
  - Serving fixes (service 0.4.0, contract 1.2.0, migration V12, `feat/s1-serving-fixes`; research doc §10): one ACTIVE forecasting model per building and target (other modules unchanged); forecasts, bounds and expected consumption clipped at 0 for targets that cannot be negative (gross, heating and cooling power by definition; total load only if never negative in training: UMAR yes, DFAB no). Existing models flagged from the training split; their test metrics were not re-scored. V12 is applied locally at the next backend start; no model activated.
  - Weather bounds (service 0.5.0, contract 1.3.0, `feat/s1-causal-weather`; research doc §11): Open-Meteo's archived "forecasts" for the site equal the reanalysis for 2019–2023, and real day-ahead archives start in 2024, so nothing was downloaded. New context `ENERGY_WEATHER_KNOWN` (weather observed up to the issue time only) is the lower bound: 21 models trained and tested. DFAB day-ahead test MASE 0.81–0.91 with known weather against 0.53–0.56 with perfect weather, so most of DFAB's weather gain needs a real weather forecast to be usable. SolAce and UMAR are unaffected. Evaluation adds MAE on measured targets only.
  - Day-ahead improvement attempt (`feat/s1-ensemble`; research doc §12): average of the best k registered models, with k chosen on validation, registered as algorithm `ensemble` and scored once on test. Not adopted: day-ahead test change −0.8% to +1.9% against the best single model (worse on DFAB), 15 min −2.2% to +4.6%. Six ensemble models stay READY as a documented negative result.
  - Rolling-origin backtest (`feat/s1-rolling-origin`; research doc §13): 4 origins in the validation year, seeds 42–44, Diebold-Mariano tests with Holm correction; the test year is never loaded. Deep models on `ENERGY_WEATHER` only (scope fixed before results), classical models on all three contexts; 9 JSON files, `cv_*` metrics on the models. Deep beats classical significantly on SolAce and UMAR at both horizons (p < 0.001), not on DFAB (p 0.76 and 0.86). The single-split choice is supported on SolAce (CNN-LSTM); on DFAB (GRU) and UMAR (Transformer) the seed-averaged backtest prefers another deep model, but the gap is about one seed spread, so not conclusive. Nothing activated.
  - ACTIVE models since 2026-12-23 (research doc §14), chosen by the unchanged rule within `ENERGY_WEATHER_KNOWN` (no future weather needed): `b-solace` LSTM, `b-dfab` random forest, `b-umar` Transformer. Activated through S1's `registry.activate` as `bm_forecasting`, because the backend activate route is not implemented and no service client has `ml:train`.
  - HVAC status as an input (service 0.6.0, contract 1.4.0, merged in PR #58, research doc §15; 2026-12-31): context set `ENERGY_WEATHER_KNOWN_HVAC`, 21 models compared on validation only. It does not improve the forecasts (62 of 84 comparisons worse, mean +1.0%), so the ACTIVE models stay. Lighting load remains unused: only ROBOD measures it, without a building meter. The local service has run 0.6.0 since the merge; the earlier image is kept as `buildingmind-forecasting:before-hvac`. Tests: 113 forecasting tests.
  - DFAB and UMAR ablation (`feat/s1-dfab-umar-ablation`; research doc §9): all 7 algorithms x 3 contexts per building, 42 models, defaults, test year scored once (2026-12-22 UTC). Targets fixed on training-year data before any fit: UMAR `electric_power_total` (never negative); DFAB `electric_power_total` = net grid load (no gross or PV meter; 33% negative; MAPE and CV(RMSE) not interpreted). No measured occupancy in either: full context adds only the synthetic schedule.
    - DFAB: weather (via PV) dominates, day-ahead test MASE 0.83–0.92 → 0.53–0.58, but it rests on observed irradiance, so it is an upper bound. Deep models are 6% better at 15 min (GRU + weather test 0.179 kW against random forest + weather 0.191; one split and seed, not tested for significance) and not clearly better day-ahead (0.287–0.312 against 0.290–0.304).
    - UMAR: deep models are much better at every horizon (15-min test 0.042–0.045 against 0.056–0.062 kW; day-ahead MASE 0.72–0.74 against 1.04–1.33, where no classical model beats seasonal naive). Context does not matter. Test MAE at 15 min is 32–56% above validation for every model.
    - Coverage is 0.889–0.907. The rule would choose GRU + weather (DFAB) and Transformer + weather (UMAR). Nothing was activated.

- **Build step 4b — S2 occupancy and comfort** (PR #2, merged into `main`); method and all numbers in [`docs/research/S2_OCCUPANCY_COMFORT.md`](docs/research/S2_OCCUPANCY_COMFORT.md):
  - `ml-services/occupancy-comfort`: zone presence and count prediction (15, 30, 60, 1440 min; feature sets CALENDAR_LAGS / WITH_SENSORS; linear, random forest, XGBoost; baselines persistence, yesterday, profile); PMV/PPD (ISO 7730:2005, ASHRAE 55-2023), adaptive EN 16798-1, comfort class and score with documented defaults; occupancy-dependent comfort constraints; zone comfort score; learned comfort class on ASHRAE DB II; all contract endpoints, train/evaluate jobs, Docker image and compose services.
  - Shared, new in `bm_common` (S1 unchanged): `registry` (SHA-256-checked model registry), `validation` (strict request checks), classification metrics.
  - ROBOD split corrected so every split has every room (the old one left rooms 1-3 without validation data); test weeks unchanged.
  - Real data: ROBOD 3 algorithms x 2 feature sets, SolAce 3 algorithms; ACTIVE by mean validation Brier: ROBOD random forest (calendar and lags), SolAce random forest. Presence models beat persistence on Brier on test at 60 min and day-ahead; count models do not beat persistence on MAE (ROBOD test weeks are the semester break). Learned comfort class beats PMV on macro F1 but not accuracy, so served classes stay PMV-based.
  - Review of PR #2: nine findings fixed with regression tests (presence = anyone present, consistent everywhere; sensor list fixed at training; issue time stored; unseen zones refused; count model skipped when counts are too few; zone score reports `assessed_h`; baselines compared on their own rows). Model files no longer need pyarrow. All occupancy models retrained (research doc section 7).
  - Tests: 52 S2 tests (real PostgreSQL, least-privilege `bm_occupancy` login, contract checks, ISO 7730 reference values, malformed-input, leakage, tamper and fresh-process regressions); forecasting 58/58, ingestion 22/22, backend 21/21, smoke 12/12, contracts 0 failures.

- **S2 phase 1 — correct and align** (PR #44, merged into `main`; service 0.2.0, contract 1.1.0, additions only). No model retrained; predictions and PMV unchanged (a regression test pins them to values recorded before the first change).
  - Occupancy predictions now report every model input that had no value (`assumptions`), where the data end (`data_through`) and the real lead time (`lead_time_min`: the "15-minute" forecast has a lead of 0). Comfort results add `occupied_violation` and `occupancy_basis`.
  - The contract's comfort example was wrong (PMV 0.42; the service gives −0.756); corrected, and a test now runs that example through the service.
  - "Occupied" is defined once (`contracts/README.md`) with shared test cases (`contracts/test-fixtures/occupied.v1.json`) run by S2 and S3. S3 differs in one case, which today's data do not contain; its behaviour is unchanged.
  - S1 (0.5.1) loads only the building's own holiday region; features of the three NEST buildings are identical.
  - Shared `bm_common.jobs`: a background heartbeat, and recovery of jobs whose worker died (after 15 min; `BM_JOB_STALE_AFTER_SECONDS`). **Workers built before this send no background heartbeat, so rebuild and restart all worker images together.** On the local stack, the S1 and S2 workers were rebuilt on 2026-12-26; the S3 and ingestion workers were not.
  - Python images install within `ml-services/constraints.txt`, as CI does; all four built, no version differences, `/health` 200.
  - Evaluation protocol for S2 phases 2–5 fixed before any new result (research doc section 8).
  - Tests: common 6, data-ingestion 24, forecasting 104, occupancy-comfort 101, anomaly-detection 69, digital-twin 2556 (3 skipped), contracts 0 failures.
- **S2 phase 2 — occupancy prediction** (PR #45, merged into `main`; service 0.3.0, contract 1.2.0, additions only). All results are on validation data (research doc section 9). **Nothing scored on test, nothing activated**; stored models predict exactly as before.
  - New inputs (public holidays, season, temperature up to the issue time), LSTM and GRU (PyTorch in a helper process; the image grows from 1.62 to 2.70 GB), count methods chosen by `config.count_method`, and the rule that serves persistence when the count model does not beat it (`count_method` in the response).
  - Experiments no longer touch the test period; a test guards this.
  - Presence: random forest with `CALENDAR_LAGS` stays best on both buildings. Deep models, holidays, temperature and recalibration bring no gain (SolAce rolling-origin backtest).
  - Counts (ROBOD): a linear two-stage median model beats persistence on mean validation MAE (0.804 against 0.897 people; weak evidence, 23 days), but not at 15 and 30 min.
  - Chosen models: ROBOD `050545f5`, SolAce `701dc31e`; active since phase 5.
  - Tests: common 6, data-ingestion 24, forecasting 104, occupancy-comfort 180, anomaly-detection 69, digital-twin 2556 (3 skipped), contracts 0 failures.
- **S2 phase 3 — thermal comfort** (PR #47, merged into `main`; service 0.4.0, contract 1.3.0, additions only). All results are on validation data (research doc sections 10 and 11). **Nothing scored on test, nothing activated**; stored models, `comfort/evaluate`, `comfort/constraints` and the zone score give the same values as before.
  - `POST /v1/comfort/forecast`: per zone and horizon, predicted occupancy, temperature and humidity with an error range, PMV and PPD, the limits, the allowed temperature range, the room to raise and to lower, and the people affected. Without an active comfort-forecast model it serves "conditions stay the same", labelled `PERSISTENCE`. It is a forecast, not a what-if.
  - The forecast beats persistence on mean PMV error on both buildings (SolAce 0.0934 against 0.1097; ROBOD 0.0547 against 0.0600, weak evidence, and not at one day). In the SolAce backtest it is significant up to 60 min, not at one day. HVAC state helps slightly on SolAce (about 2%); occupancy as an input does not help.
  - PMV depends more on assumed air speed, clothing and activity than on any model (section 10, with a proposed main case for Phase 4).
  - Fixed: a zone that is likely occupied but has a predicted count of 0 no longer gets the empty-zone limits. A model can be scored on test only once, through every route; `/v1/evaluate` now scores on validation unless test is asked for.
  - Migration `V13`: one active S2 model per building **and kind**, so an occupancy and a comfort-forecast model can both be active. Other modules keep one per building.
  - Chosen models: ROBOD `33af2550`, SolAce `bbaea95e`; active since phase 5.
  - Tests: common 6, data-ingestion 24, forecasting 104, occupancy-comfort 263, anomaly-detection 69, digital-twin 2556 (3 skipped), backend 28, contracts 0 failures.

- **S2 phase 4 — simulated energy study** (PR #49, merged into `main`; research code only: service, contract, endpoints and stored models unchanged). Research doc section 8 (design, fixed before any result) and section 12 (results). Test period not read.
  - Ten control strategies on the same simulated rooms, driven by real occupancy and weather: ROBOD 61 validation room-days, SolAce 288 validation days. **All savings are simulated.**
  - Control by current occupancy uses 22% (ROBOD) and 53% (SolAce) less electricity than a setpoint kept day and night, but not at equal comfort: 18 of 766 and 698 of 1,592 occupied hours fall outside PMV ±0.5. ROBOD's 22% is mostly the assumed fan (about 6% without its minimum flow).
  - H5 (forecasting saves energy at equal comfort) is **not supported**. ROBOD: the forecast uses 0.6% more, for more comfort. SolAce: no demonstrated saving; 2.2% more at the planned margin, 0.7% less (interval −0.3 to 1.8) at the same margin for both, with 44 fewer hours outside. Adding arrivals alone (S2_ARRIVALS) costs 0.6 and 2.5% and improves comfort. H9 saves but is less comfortable. H10 is not supported (reversed for slow equipment on SolAce). H11: nothing on ROBOD, 3% on SolAce at practically equal comfort.
  - A second, separately written room model confirms the ranking of the occupancy-based strategies, but not the size on ROBOD nor the place of the timetable.
  - Recreate: `./infrastructure/scripts/run-ml.sh occupancy occupancy.energy_study`.
  - Tests: occupancy-comfort 344 (263 before); all other suites unchanged.
- **S2 phase 5 — finish** (PR #51, merged into `main` as `8526916`; service 0.5.0, S2 contract 1.4.0, backend contract 1.2.0, additions only). The test period was scored once on 2026-12-26. **Deployed on the local stack the same day by the runbook, all checks passed:** migration V13, S2 0.5.0, S1 0.5.1, the new backend, Singapore holidays, and the four chosen models active (ROBOD `050545f5`, `33af2550`; SolAce `701dc31e`, `bbaea95e`). The active S1 and twin models are unchanged. S3 and the ingestion service still run their earlier images.
  - Energy study, exploratory additions (research doc section 13), all simulated: against a timetable fitted to past use, control by current occupancy saves 12% (ROBOD) and 43% (SolAce), with less comfort. ROBOD's whole saving arises at night. A setback of 20 to 27 °C keeps every occupied hour of ROBOD inside the limit and still saves 16%.
  - `current.measured` tells a measured presence from a gap-filled one.
  - Service accounts for the backend, S5, the optimiser and the twin, with only the scopes they need; checked on a throw-away Keycloak (`tests/e2e/service-clients.sh`).
  - Backend routes for users: `POST /api/v1/occupancy/predict`, `POST /api/v1/comfort/forecast`, `GET /api/v1/comfort/zones/{id}/score`.
  - For Student 5: guide `docs/integration/S2_FOR_STUDENT_5.md` and a tested example client.
  - **Test beside validation** (section 14; rules published before scoring; model / persistence, mean over the horizons):
    - ROBOD presence, Brier score: 0.0499 / 0.0594 on test, 0.0486 / 0.0666 on validation. Better.
    - ROBOD count, MAE: 0.654 / 0.610 on test, 0.804 / 0.897 on validation. **Not better on test.**
    - ROBOD comfort, PMV error: 0.0733 / 0.0734 on test, 0.0547 / 0.0600 on validation. **Not better on test**; better up to one hour, worse at one day.
    - SolAce presence, Brier score: 0.0733 / 0.1072 on test, 0.0488 / 0.0871 on validation. Better.
    - SolAce comfort, PMV error: 0.1157 / 0.1240 on test, 0.0934 / 0.1097 on validation. Better.
    - Energy study (simulated), SolAce, 260 days: current occupancy saves 47.5% against always on (validation 52.9%), with less comfort; the forecast adds no saving (+0.1%, not significant). ROBOD has 9 complete days, below the fixed minimum of 10: totals only, no test.
  - Fixed: `comfort/constraints` gave the empty-zone limits for a step that was only filled in as empty over a gap; it now gives the limits of unknown occupancy.
  - Fixed: the zone score left such steps out as empty; it now scores every filled step and counts it in `unknown_occupancy_h`. Only measured empty steps are left out. Effect on SolAce: research doc section 6.
  - `occupancy.final_run` refuses a second run. Deployment runbook `docs/integration/S2_DEPLOYMENT.md`, every command rehearsed on a temporary stack.
  - Paper draft `docs/research/S2_PAPER_DRAFT.md`; completion table in section 16. ROBOD and NEST SolAce are CC BY 4.0 (section 15).
  - Tests: common 6, data-ingestion 24, forecasting 104, occupancy-comfort 399 (344 before), anomaly-detection 69, digital-twin 2556 (3 skipped), backend 57 (28 before), contracts 0 failures; both images build.
- **S3 completed: alerts, active models, occupancy direction** (branch `feat/s3-complete-alerts`; S3 0.2.0, backend contract 1.3.0, additions only). Deployed on the local stack on 2026-12-30.
  - Backend modules `anomaly` (detect, list, read, change status), `event` (outbox relay, live stream with tickets) and `agent` (HIGH and CRITICAL anomalies start a decision cycle on S5; on in the local stack since S5 was built; off where `BM_AGENT_URL` is empty).
  - S3: more measured people never lower the expected load; alerts follow the event contract. SolAce and ROBOD models retrained; the context-aware autoencoder is ACTIVE for all four buildings. Research doc section 9.
  - Way back: images `buildingmind-backend:before-s3-alerts` and `buildingmind-anomaly-detection:before-s3-alerts`; no migration was added.
  - Tests: anomaly-detection 70, backend 67, contracts 0 failures; `tests/e2e/check-anomaly-alerts.py` 0 failures on all four buildings; `tests/e2e/service-clients.sh` 0 failures.
- **Build step 4c — S3 anomaly and waste detection** (PR #3, merged into `main` on 2026-12-09 as `8ecc31b`); method and all numbers in [`docs/research/S3_ANOMALY_DETECTION.md`](docs/research/S3_ANOMALY_DETECTION.md):
  - `ml-services/anomaly-detection`: five detectors (statistical threshold, Isolation Forest, One-Class SVM, PyTorch autoencoder and LSTM autoencoder), each with context-aware or energy-only features; context baseline (expected load from weather, time, occupancy or schedule; HVAC state deliberately excluded); waste, HVAC and sensor rules (empty-room load, simultaneous heating and cooling, setpoint unmet with a saturated valve, season mismatch, implausible and frozen readings); events with type, severity, waste estimate and explanation; storage without duplicates, outbox event, status workflow; all contract endpoints, train/evaluate/detect jobs, Docker image (CPU PyTorch) and compose services; optional S1 expected consumption with stated fallback. S1 and S2 unchanged.
  - Labelled (LBNL fan-coil unit, simulated; fitted on fault-free weeks, selected on validation weeks, test weeks scored once): context-aware autoencoder selected, test mean per-run AUC 0.70 at 1.3% false alarms. An ablation shows the gain over energy-only features (+0.04 to +0.18 AUC) comes from the HVAC-state channels, not from weather/schedule context (HVAC state alone: 0.69–0.73). Valve, control and damper faults are detected; coil fouling and filter faults are not (AUC ≈ 0.5).
  - Unlabelled (NEST DFAB, UMAR, SolAce; ROBOD): 40 models, alarm rates, events by type and severity, waste estimates, baseline error and detector agreement; no precision or recall (no labels exist). No model activated; recommendation in the research doc.
  - Fixes found on real data before recording results: signed and net-of-PV meters and idle meters no longer raise sensor faults; SolAce load is gross consumption; robust scaling floored for sparse signals.
  - First review: seven findings fixed (scoring uses exactly the model's meters; omitted `context_aware` no longer overrides the ACTIVE model; overlapping windows and chunks report an incident once; storage lock against concurrent detection; sparse secondary meters left out; S1 source stated; benchmark rule grouping as in the service).
  - Second and final reviews (PR #3): 8 + 4 findings fixed — incidents merged across windows with combined waste and severity; closed events never extended; heating valves only from typed points; humidity loaded; conditional status update; timestamps checked in the benchmark; `context_aware` follows the contract default `true`; LBNL ablation separating context from HVAC channels; rule events counted per rule and `setpoint_unmet` ignores the 2 h after a setpoint change. All 60 models (20 LBNL incl. 10 ablation, 40 buildings) retrained; served LBNL results reproduce exactly.
  - Container check on real DFAB data found percentages against near-zero or negative net-of-PV load; fixed (kW difference instead; absolute load scale), building models retrained.
  - Scientific validation of a real DFAB scoring run (PR #3): a short detector alarm no longer hides a multi-day rule incident (folded in instead); summaries name the alarm's main driver and state net-meter loads as export and waste as ambiguous net import; waste is the net excess over an event (no accumulated noise). The 40 building models were retrained; alarm rates unchanged, DFAB's `setpoint_unmet` incidents now visible (test waste 695–886 kWh, 8 CRITICAL), resting on an unconfirmed DFAB setpoint.
  - Tests: 62 S3 tests (real PostgreSQL, least-privilege `bm_anomaly` login, contract and event-schema checks, injected-fault detection on seeded data, leakage, storage without duplicates, S1 fallback, jobs, LBNL benchmark, tamper, auth and fresh-process regressions); forecasting 58/58, occupancy-comfort 52/52, ingestion 22/22, backend (Maven) pass, smoke 12/12, contracts 0 failures; S3 image builds and runs healthy.
  - S3 image build made robust to Docker Desktop network stalls (pip timeout 120 s, 10 retries, BuildKit download cache outside the image; same pinned packages, `pip freeze` identical). Both S3 containers verified file-for-file against the merged code; `/health` and `/ready` UP; DFAB scoring in the container reproduces the host results.
  - Post-merge regression on `main` (2026-12-09): forecasting 58/58, occupancy-comfort 52/52, anomaly-detection 62/62, ingestion 22/22, contracts 0 failures, backend 21/21 (incl. Spring Modulith boundary check), smoke 12/12. The smoke test's "job is QUEUED" check can race a running ingestion worker (see Open items).

- **Service-account tokens** (Phase D1, `feat/service-account-tokens`; backend contract 1.1.0, common 1.0.2): `create-service-clients.sh` creates the 13 contract scopes as optional Keycloak client scopes and the confidential clients `bm-backend` and `bm-anomaly-detection` (client credentials only, allowed `forecast:read`; secrets in `.env`). The backend's `POST /api/v1/forecasts` facade calls S1 with the backend's own token (Spring Security OAuth2 client, cached, dropped after a 401 or 403); S1's 400, 404, 409 and 422 problems keep their code, detail, field errors and `missing` list; S1 or Keycloak failures are 503 `DEPENDENCY_UNAVAILABLE`. S3 calls S1 expected consumption with its own token (`bm_common.service_token`) and states a fallback when no token is issued; the static `BM_FORECASTING_TOKEN` is gone. Keycloak token requests time out (2 s connect, 10 s read). Tests: backend 28 (7 new, against stub token and S1 servers, including a 403 renewal, a 422 with `missing` and a stalled token endpoint), `bm_common` 5 new, S3 62, S1 99. Live check on the local stack (2026-12-23): real tokens carry `forecast:read` only when asked, a scope outside the client's list and a wrong secret are refused, S1 answers 200 / 403 (no scope) / 401 (no token), and the facade returns S1's forecast, 404 and 400 with the user's token never reaching S1.
- **CI active** (Phase D2, `ci/github-actions`): `.github/workflows/ci.yml` runs contracts, backend (`mvn test`) and every Python service's tests (matrix, editable installs, CPU-only PyTorch, Testcontainers PostgreSQL) on Ubuntu; actions pinned to commit SHAs, read-only token, no secrets. It runs on every push to `main`, on every pull request, and by hand (switched on with the owner's OK). Python packages are installed within `ml-services/constraints.txt` (the local venv's versions). Checked locally: the workflow's install and test steps, each service in its own fresh Python 3.12 venv, all pass (common 5, data-ingestion 23, forecasting 99, occupancy-comfort 52, anomaly-detection 62, digital-twin 2556 with 3 skipped; tests take at most 101 s per service on this laptop). This found and fixed two dependency gaps the shared venv hid: digital-twin's test extras lacked httpx, and S1's fresh-process test also imported the ingestion service (that check now lives in data-ingestion's tests). Not yet run on GitHub.
- **Build step 5 — S4 digital twin, milestone 1 of 6: per-zone RC thermal models** (PR #5, merged into `main` on 2026-12-09 as `5749095`); method and all numbers in [`docs/research/S4_DIGITAL_TWIN.md`](docs/research/S4_DIGITAL_TWIN.md):
  - Contract `digital-twin.v1.yaml` 1.1.0 (approved): `energy_basis` (`HVAC_THERMAL`, `HVAC_ELECTRIC`, `UNAVAILABLE`), nullable energy and peak, `energy_pct` null below a 0.1 kWh baseline, building `hvac_power_kw`; only additions and widening to number-or-null; contracts 10 files, 22 examples, 0 failures. Comfort will come from S2 `/v1/comfort/*` through its contract (no copied comfort logic).
  - `ml-services/digital-twin` (service 0.1.0): data loading on the 15-min grid with plausibility and quality filtering counted per split; 1R1C and 2R2C grey-box models per zone driven by outdoor temperature, sun and valve (mixed valves heat or cool by the 24-h outdoor running mean); output-error fit of 24-h runs with screened starts; causal 72-h warm-up for the mass state; baselines persistence, ARX and direct linear; selection on validation (mean RMSE of 1 h, 6 h and 24 h runs, plausible first, parsimony 2 %); test scored once per model (409 on a second try); `twin.twin_model` rows with training envelope; service envelope, model lifecycle API, job worker, CLI; `bm_twin` login. Twin endpoints, Docker and compose come in later milestones.
  - Real data (test year, RMSE): DFAB 6 h 0.55 K vs persistence 0.81 K, 24 h 0.75 vs 0.87 K, level with direct linear regression; SolAce 6 h 0.97 vs 1.59 K; UMAR no better than persistence at 1 h and 24 h. 12 of 14 zones physically plausible; DFAB valve-mode sign agrees with the HVAC meter in 98.9 % (validation) and 99.4 % (test) of steps. ROBOD not modelled (weekday-only data: 5 complete runs per room, 20 needed).
  - Data handling: UMAR's implausible readings (temperatures to 49.8 °C, setpoints 35–48 °C) are already quality 4 and excluded; zone temperatures are used only where measured (gap-filled flags are row-wide: 15.6 % of DFAB's test temperatures excluded).
  - Tests: 26 S4 tests (real PostgreSQL, least-privilege `bm_twin` login; parameter recovery from synthetic 1R1C and 2R2C zones, split-bounded runs, missing inputs, cooling-only bounds, plausibility, selection rule, filtering counts, gap-filled targets excluded, test-once including a concurrent attempt, same-second trainings (versions carry a random suffix), tamper, contract example, API validation and worker).
  - Post-merge regression on `main` at `5749095` (2026-12-09): forecasting 58/58, occupancy-comfort 52/52, anomaly-detection 62/62, digital-twin 26/26, ingestion 22/22, contracts 0 failures (10 files, 22 examples), backend 21/21 (incl. Spring Modulith boundary check), smoke 12/12.

- **Build step 5 — S4 digital twin, milestone 2 of 6: zone controllers, closed loop and HVAC thermal power** (PR #7, merged into `main` on 2026-12-09 as `8168bec`; PR #6's status record came with it); method and all numbers in section 9 of [`docs/research/S4_DIGITAL_TWIN.md`](docs/research/S4_DIGITAL_TWIN.md):
  - `twin/control.py`, `twin/control_training.py`: P/PI valve controller per zone (mode from the frozen thermal model's switch-over; conditional-integration anti-windup, |ki I| <= 1, reset on mode change; gain sign fixed by physics); closed loop with the frozen milestone-1 thermal model from the same start state, weather, setpoint and horizon as the open loop; DFAB HVAC thermal power P = sum C_z q_z / 0.25 h + p0 (`HVAC_THERMAL`, never electricity); setpoint evidence test; extrapolated what-ifs (setpoint 1 K, valve halved, valve off) checked for direction only. Trained through `POST /v1/models/train` with `algorithm: pi`; no contract change.
  - Milestone-1 thermal models frozen: metrics and artefacts byte-identical after milestone 2; control models store their thermal model id and are not activated (one ACTIVE model per module and building).
  - Real data (test year, scored once): closed-loop air temperature at 24 h beats the open loop in all three buildings (DFAB 0.72 vs 0.75 K) and persistence in the building means; every zone selected P; all 12 controllers stable and plausible; valve prediction worse than valve persistence in DFAB and SolAce; SolAce and UMAR gains near zero. DFAB setpoint evidence consistent with a room setpoint in 7/7 zones (validation) and 6/7 (test) — evidence, not confirmation. DFAB power: 15-min RMSE 0.96 kW vs 1.01 weather-only; 24-h energy RMSE 15.2 kWh vs 9.8 for yesterday's energy (worse).
  - Tests: 14 new (40 S4 in all): PI recovery with anti-windup, mode reset, plausibility and instability flags, evidence rule, power recovery, closed loop on the measured valve equal to the open loop, synthetic controller and meter recovery, leakage, test-once, thermal model untouched, activation refused, request validation.

- **Build step 5 — S4 digital twin, milestone 2.1: valve lag and offset-free DFAB power** (merged into `main` on 2026-12-10 through PR #8 as `80d9579`); section 10 of the research doc:
  - Protocol `m2.1` (default; `m2` reproduces milestone 2, checked: 866 validation metrics identical): first-order valve lag selected per zone by a rule fixed before fitting (valve replay >= 2 % better, closed-loop temperature <= 2 % worse); DFAB power with separate heating/cooling capacities and no offset (6.72 / 3.91 kWh/K; 0 kW with valves closed). Fixes proposed after the milestone-2 test results were seen (disclosed).
  - New control models (test scored once): DFAB `90c0fa5c…`, UMAR `6688670c…`, SolAce `13ce60bb…`. Milestone-1 thermal and milestone-2 control models byte-identical.
  - Test year: valve error down 15 % (DFAB) and 23 % (SolAce; now beats valve persistence; DFAB still does not, 0.33 vs 0.30); 24-h temperature not improved (DFAB 0.724 vs 0.720 K); DFAB 24-h energy RMSE 13.8 kWh (M2 15.2), still worse than yesterday's 9.8; DFAB HVAC_OFF/HVAC_REDUCE energy direction right in 100 % of validation runs (M2 86/91 %).
  - Tests: 11 new (51 S4 in all): alpha = 1 equals milestone 2, lag recovery, lag stability matrix, anti-windup behind a lag, interventions on the delivered valve, split power recovery and 0 kW with closed valves, offset cooling bias, m2.1 vs m2 training, frozen models, test-once, protocol validation.

### S4 limitations still open (milestone 2)

- No intervention ground truth: what-if sizes are extrapolations; DFAB setpoint meaning still unconfirmed.
- Valve prediction weak; SolAce and UMAR controllers near-zero gain; PI/anti-windup validated only on synthetic data.
- DFAB 24-h energy worse than yesterday's energy on test; constant offset remains with valves closed.
- Regression on the PR #7 merge candidate (`feat/twin-controller`, PR #6 folded in; 2026-12-09): forecasting 58/58, occupancy-comfort 52/52, anomaly-detection 62/62, digital-twin 40/40, ingestion 22/22, contracts 0 failures (10 files, 22 examples), backend 21/21 (incl. Spring Modulith boundary check), smoke 12/12. Milestone-1 thermal models byte-identical.
- Review (section 9.8 of the research doc): controllers stable (no oscillatory modes), but the twin's valve reacts at once where real valves lag 2–28 h; DFAB power offset (0.39 kW) is not physical (meter ~0 kW with valves closed) and, with energy as |P|, cancels in heating differences but understates cooling savings by up to 2 × 0.39 kW (~18.6 kWh/day, sign can flip) and adds ~9.3 kWh/day to absolute energy.
- Milestone 3 rules (section 9.9): models chosen by explicit thermal and controller ids, not the ACTIVE flag; DFAB setpoint scenarios assumption-dependent; SolAce and UMAR setpoint what-ifs not usable; UMAR 275/276 and ROBOD excluded.

### S4 diagnostic review and corrections (2026-12-11; research doc sections 12–13)

Read-only review using training and validation data only. No model, result, migration or contract was changed.
- **Corrected descriptions:**
  - SolAce and UMAR have `heating_power` and `cooling_power` meters that the twin does not read, so their energy is `UNAVAILABLE` for lack of a power model, not of a measurement.
  - DFAB and UMAR valves are on/off: the 15-min value is the share of time open, and DFAB zones have 1–7 valves, not 3.
  - Measured meter power and modelled HVAC power are separate result types.
- **DFAB power model:**
  - The M2 'pooled' offset understates cooling savings by up to 2 × 0.39 kW.
  - M2.1 'split' has seasonal bias on validation: winter −0.46 kW, autumn −0.47, summer +0.24. Heat per open valve rises in the cold, and the supply temperature is unobserved.
  - Daily energy is worse than yesterday's measured energy.
- **Valve dynamics:**
  - The measured valve stays open or shut for hours because the thermostat cycles against a slow slab. The actuators respond within about 2 h of a setpoint step.
  - M2 (instant) does not reproduce this persistence, and M2.1's 2.5–27 h lag is a weakly identified statistical relaxation.
  - Temperature over 24 h cannot identify valve timing.
- **Scenario consequences:** energy differences, onset and recovery timing, rebound peaks and `peak_kw` are indicative extrapolations; no intervention accuracy is known.
- **Remediation protocol `m2.2`:**
  - Metrics, including valve average-opening error as a co-primary metric, fixed before any fit.
  - Training-year cross-validation for selection; the validation year for confirmation.
  - Identical runs against persistence and M2.1.
  - Adoption thresholds fixed in advance; freeze, then test once.
  - Leakage disclosed: the hypotheses were formed after the M2 and M2.1 test results were seen.
  - Default-deny (2026-12-14): `m2.2` training and evaluation are refused until a reviewed code change adds it to `RESEARCH_TRAINING_APPROVED` (empty). The API answers 403 FORBIDDEN before any job is queued; the worker, direct calls, the CLI and every evaluation path refuse it too.
- **R1 evaluation framework (done, branch `feat/twin-r1-eval`; research doc 13.9):** `twin/evaluation.py` and `eval-cv` CLI. Training-year cross-validation (A→B, B→A with a 4-day embargo, average), training rows only, every model on identical runs with fingerprints, weekly-block bootstrap, per building, zone, direction and season; M2.1 refitted per fold as the fair reference (the stored M2.1 is in-sample). Decision rules for R2–R6 fixed before any fit: average, both directions and the 95 % interval. Findings: M2.1 beats valve persistence in DFAB and UMAR but not SolAce (directions disagree); DFAB 24-h energy is 22–26 % worse than yesterday's and peaks are underestimated by 1.3–2.1 kW. Results are JSON files under the artefact root, not yet in the database (no migration in R1). 12 tests.
- **R2 meter mode (done, not adopted; branch `feat/twin-r2-mode`; research doc 13.10):** controller mode from the building meter's previous 24 h (clear if |mean| ≥ 0.1 kW and ≥ 80 % one direction, otherwise the switch-over), rules fixed and committed before any fit. Training-year cross-validation failed the adoption rules in every building (V1 vs M2.1 refit: DFAB −0.6 %, SolAce +0.7 %, UMAR −1.8 % against −2 % needed). No candidate was trained, confirmed or test-scored; no model row was created. Spring and autumn direction accuracy rises (e.g. DFAB 90 → 99 %) but is circular and did not improve valve or temperature prediction. The `m2.2` training and test-scoring path (`r2-train`, `r2-test`, frozen M2.1 comparator, test refused after a failed confirmation) exists and is tested on synthetic data only.
- **R3 closure gate (training-year CV done; branch `feat/twin-r3-gate`; research doc 13.11):** an unfitted gate on the M2.1 refit holds the predicted valve at zero when the zone valve was shut for the whole previous 24 h (A), and the building meter was also quiet (B). It is not a plant-availability model and is never used in what-if runs. The rules were committed before any evaluation. Only DFAB candidate B passed all eight rules (V1 −8.5 % [−14.7, −2.4] vs M2.1 refit, operating days +1.6 %, false openings on shut days 43 → 25 %). Every other building and candidate failed. **One-time validation confirmation (13.12, point values): DFAB B passed** (V1 −7.8 % [−18.0, +0.6], 7/7 zones, operating days +1.8 %, summer +4.6 %, false openings 58 → 23 %; energy +4.3 % and peak +3.6 %, secondary). Not adopted: a separate review decides next steps. PR #13 was code-reviewed and merged into main (2026-12-14) as a research experiment; that code review is not the separate review of research doc 13.12, which has not taken place. Adoption remains undecided, and the gate is not a production controller. The V1 interval includes zero, so the gain is not statistically established. Nothing was trained or test-scored. This closure gate is a separate R3 experiment: the original R3 candidate, the valve-dynamics relaxation (research doc 13.5), is deferred, neither rejected nor adopted (13.11).
- **Order:** R0 (docs, done) → R1 (evaluation code, done) → R2 meter mode (done, not adopted) → R3 closure gate (DFAB B passed CV and its one-time validation confirmation; code-reviewed and merged in PR #13; the separate 13.12 review has not taken place; adoption undecided) → R3 valve-dynamics relaxation (deferred: not run, not rejected, not adopted); R4 (DFAB power) after R1; R6 (HVAC_OFF coverage rule) and R5 (SolAce power) need approval; R7 (SolAce and UMAR setpoint support) after R2. Each step is reviewed before the next. **M3 stage 2 is paused** until R2–R4 and R6 are settled (R2 is settled; R3, R4 and R6 are not). Exceptions: stage 2a, the execution-safety foundation only, is authorized (2026-12-14, research doc 13.13; merged and closed); stage 2b-α, synthetic-only engineering and testing of 2b.1–2b.4, is authorized (2026-12-20, research doc 13.14). Real-building scenario execution stays paused.

### S4 limitations still open (milestone 1)

- DFAB `zone_setpoint` meaning unconfirmed; setpoints are not a model input yet, and no result verifies setpoint behaviour.
- Open loop: measured valve drives the model; controller (setpoint to valve) and HVAC power models are milestone 2.
- Zones independent (no inter-zone heat flow); constant internal gains; horizontal irradiance only.
- UMAR poorly captured (2 of 5 zones implausible); ROBOD not modelled.
- Direct linear regression is as accurate; the twin's case is structure and plausibility. BOPTEST deferred.
- Shared registry (`bm_common.registry.save`, all ML services): a failed or rolled-back model insert leaves an unreferenced artefact file on disk; harmless to results, fix belongs in a shared-registry change.

### S3 limitations still open

- The only labels are simulated, run-level and from one fan-coil unit; no real-building accuracy is known. NEST and ROBOD events are candidates for review.
- Coil fouling and filter faults are not detected; `setpoint_unmet` cannot tell a slow recovery from a fault. Rules have no alarm budget and dominate event counts on SolAce and ROBOD.
- The labelled context-aware gain comes from HVAC channels; no labelled data tests occupancy or weather context for detection.
- DFAB has no gross meter (load is net of PV, so its waste is ambiguous net import); its `zone_setpoint` meaning is unconfirmed, and `setpoint_unmet` holds through most of the summer there. SolAce "empty" means both monitored rooms were empty.
- Rolling features lag a spike by up to 45 min; hourly humidity and dew point are imputed between hours (small minute-of-hour effect).
- S1 expected consumption is now called with S3's own token, but no result has been produced or evaluated with it; the outbox announcement keeps an event's first values (GET returns current ones).
- Single split and seed; Isolation Forest and One-Class SVM explanations are approximate (no SHAP).

### S2 limitations still open

- ROBOD is small (13 training days) and its test weeks are the semester break; Singapore's 2021 holidays are in `data/raw/calendar/` but not loaded into the local database.
- The active count model does not beat persistence on MAE; the phase 2 one does on validation, except at 15 and 30 min. Static count intervals over-cover (92–96%) and are wide.
- SolAce presence probabilities are not recalibrated for the busier test year (tried in phase 2, no gain on validation); the validation-selected model is not the best on test day-ahead; F1 at 0.5 is below persistence at 60 min and day-ahead.
- PMV relies on defaults for met, clothing and air speed where data lack them, and these decide whether ROBOD looks too warm (76% of occupied steps at 0.1 m/s, 32% at 0.3 m/s); adaptive model uses outdoor temperature as running mean.
- The comfort forecast knows no future weather and says nothing about setpoint changes (S4's task). SolAce has no humidity sensor, so 50% is assumed. ROBOD evidence is weak (23 validation days).
- Comfort-forecast models are trained by CLI only, and a model that uses predicted occupancy cannot be scored through `/v1/evaluate`. Neither chosen model does.
- SolAce "current" presence can be a gap-filled value (marked by `current.measured` since phase 5); comfort-class model is trained by CLI only (TrainRequest requires a building).

### S1 limitations still open

- Observed weather stands in for a weather forecast (weather results are an upper bound); the lower bound (`ENERGY_WEATHER_KNOWN`) is measured, but no archived forecast for 2019–2023 exists to measure the real value in between.
- 4.7% of test targets are gap-filled; scored, and reported separately for coverage.
- The registered models rest on one split and one seed; the rolling-origin backtest (research doc §13) tests the differences, but the deep models only on `ENERGY_WEATHER`, and it cannot show behaviour under a regime change like the test-year load shift.
- Rolling intervals need 28 days of post-training history (static before that).
- Observed irradiance drives DFAB's net-load forecasts, so its weather results are the most optimistic (loosest) upper bound of the three buildings.
- CI (`.github/workflows/ci.yml`) runs on every push to `main` and every pull request.

## Next (build order, ARCHITECTURE §13)

1. ~~OpenAPI files in `contracts/openapi/` for every service, with Prism mocks.~~ Done; run the mocks once Docker images may be pulled.
2. ~~Flyway migrations; backend modules `building`, `dataset`, `telemetry`, `job`, `security`.~~ Done.
3. ~~Data ingestion service + mappings for NEST (3 units), ROBOD, ASHRAE DB II, LBNL.~~ Done.
4. ~~S1~~, ~~S2~~ and ~~S3~~ (merged; open items under their limitations sections), then **S4 digital twin** (plan approved; milestone 1 merged in PR #5; milestone 2 merged in PR #7; milestone 2.1 (valve lag, offset-free power) merged in PR #8; **milestone 3 scenario engine: design approved 2026-12-10; stage 1 (pairings, V10, CLI) merged in PR #9; stage 2 paused for model remediation `m2.2` (R0 documentation and R1 evaluation framework done; R2 not adopted; R3 closure gate: DFAB B passed CV and validation confirmation, code-reviewed and merged in PR #13, separate 13.12 review not yet held, adoption undecided; stage 2a, the execution-safety foundation only, authorized 2026-12-14, merged in PRs #16–#22 and audited 2026-12-20; the production manifest is empty, so it approves no real model; stage 2b-α (synthetic-only engine engineering, 2b.1–2b.4) authorized 2026-12-20: 2b.1 timeline simulator merged in PR #25, 2b.2 request parsing and validity checks merged in PR #27; 2026-12-21: 2b.3, 2b.4 and an in-memory 2b.5 orchestrator authorized (research doc 13.15); 2b.3 merged in PR #29 and 2b.4 in PR #30 (both 2026-12-21), and 2b.5 in PR #31 (2026-12-22): synthetic-only engineering, no real-building run and no validation of intervention effects; 2b.6 not authorized; status record research doc 13.19)** (see below); **finished and merged on 2026-12-30 in PR #54: section below**), then optimisation.
5. ~~S5 optimiser, LangGraph agent, three policies, experiment runner.~~ Built (below); the agentic policy has run on one of the four weeks, in one building.
6. ~~Frontend features.~~ Dashboard built (below); BOPTEST profile open.

### Dashboard built (2026-12-31, merged in PR #58)

- React app in `frontend/`: overview, buildings, forecast, comfort, alerts, digital twin, decisions, in one dark theme. Plan and rules in [`docs/frontend/DASHBOARD_PLAN.md`](docs/frontend/DASHBOARD_PLAN.md). It calls the backend only and holds no demo data.
- Backend: `GET /models`, which the contract already had, is now implemented (`ai.buildingmind.model`). No contract or schema change.
- Tests: unit tests (`npm test`) and browser tests of every page, four screen sizes, four buildings and the approval workflow (`npm run e2e`, local stack only). CI runs types, unit tests and the build.
- Not built: dataset upload and mapping editor, model training and activation, starting comparisons, limits editor, user administration, audit view, frontend container.

### S5 built (2026-12-30, merged 2026-12-31 in PR #56)

Rules, results and limits in [`docs/research/S5_AGENTIC_AI.md`](docs/research/S5_AGENTIC_AI.md). All savings are simulated.

- **Optimiser** (`ml-services/optimization`): genetic, particle swarm, linear and mixed-integer, exhaustive search over the digital twin. DQN and PPO were investigated and are not used: neither beat search or, on mean reward, doing nothing.
- **Agent** (`agentic-ai`): Energy, Occupancy, Anomaly, Digital Twin and Decision agents on LangGraph; the language model (Claude or Gemini, chosen by the key in `.env`) only plans and explains, all numbers come from the other modules; migration V15.
- **Backend**: recommendations, approval, safety policy with kill switch, simulated actions, evaluation, experiments (contract 1.6.0).
- **Cost, schedules, lighting** (2026-12-31, rules in section 3b, results in 4.3, migration V16): every heating or cooling recommendation and comparison shows Swiss francs, with an assumed 3 units of heat per unit of electricity (`BM_HVAC_COP`) and ElCom prices; `scope: HVAC_SCHEDULE` plans the next 24 hours; `scope: LIGHTING` switches lights off in empty ROBOD rooms (23 past days: rule 16.0%, agent 13.8% with 16 instead of 45 surprises). The comparison below is unchanged.
- **Comparison**, 27 days per building: the rule saves 24.7% (SolAce) and 21.1% (DFAB), the optimiser 28.9% and 24.8% (scored again on 2026-12-30: an action counts only where heating or cooling was measured as running; the earlier 26.7 / 24.1 / 30.9 / 29.7% are replaced). These sizes are optimistic because the twin understates how rooms react. **The agentic policy has one valid week** (SolAce, February, Gemini `gemini-3.5-flash-lite`, 2026-12-31): it saves 14.3%, the rule 11.5% and the optimiser 14.9%, with 1 unnecessary action against 6 and 6. It is close to the optimiser by design, because the optimiser searches every zone. The other three weeks and DFAB are not run. The free Gemini key allows 500 calls a day. With Claude it is tested with a stand-in only.
- Running on the local stack; earlier images kept as `buildingmind-backend:before-module-5` and `buildingmind-digital-twin:before-module-5`.
- Tests: agent 139, optimiser 57, backend 107, digital-twin 2,637 (3 skipped), forecasting 104, occupancy-comfort 399, anomaly-detection 70, data-ingestion 24, common 6, contracts 0 failures; `check-agentic-ai.py` and `check-digital-twin.py` pass.

### S4 finished (2026-12-30, merged in PR #54)

Everything the project document lists for the digital twin; decisions, numbers and limits in research doc 13.20. It replaces the "not authorized", "blocked" and "remaining stages" notes of the milestone-3 record below.

- **Building state** (`twin/state.py`), **what-if scenarios** on the real twins, single and batch, with comfort from S2, training-range check, storage and trajectories (`twin/scenario_service.py`, `twin/comfort.py`), **validation** (`twin/validate.py`) and a **simulated reference building** (`twin/reference.py`). Service 0.2.0, contract 1.2.0, additions only; migration V14.
- **Backend**: `/api/v1/twin/*` (state and stored results for viewers, simulation for researchers), contract 1.4.0. The agent's account may read the state and simulate; the optimiser's may simulate.
- **Docker**: `digital-twin` and `digital-twin-worker`. Running on the local stack since 2026-12-30; the earlier backend image is kept as `buildingmind-backend:before-s4`, the twin tables in `data/derived/backups/before-s4-scenarios`.
- **Tests**: digital-twin 2,623 passed, 3 skipped; backend 84; contracts 0 failures; `tests/e2e/check-digital-twin.py`, `tests/e2e/service-clients.sh` and the backend smoke test 0 failures.
- **Limits**: scenario dates only July 2019 to June 2021; energy and setpoints only for DFAB; ROBOD state only; DFAB's day-ahead energy is worse than yesterday's value; the effect of a setpoint on temperature is understated; no intervention ground truth, so no saving is proven. Open: R4 to R7, stored heat, the 6-hour switch-off rule, BOPTEST.

**Stronger results (amendment 9, research doc 13.21).** Three candidate models, scored once on the test year; DFAB and SolAce are active on the local stack only. DFAB passed: daily energy error 8.7 kWh against 9.8 for yesterday's energy. SolAce passed: power error 0.40 kW against 0.46 for weather only. UMAR failed: power 1.06 kW against 0.97. The fast effect of actions on room temperature is still understated; two remedies failed.

**Better room temperatures (amendment 10, research doc 13.22).** Carrying the last day's model error forward lowers the 24-h temperature error on the validation year: DFAB 0.66 to 0.61 K, SolAce 1.22 to 1.16 K; UMAR failed the rule. Energy and savings are unchanged. Scored once on the test year, both passed: DFAB 0.72 to 0.68 K, SolAce 1.12 to 1.07 K. Active on the local stack only.

### S4 milestone 3 (design approved 2026-12-10; built in stages)

Scope: scenario engine and CLI only; HTTP endpoints and batch stay in milestone 4. No retraining, no change to
M1/M2/M2.1 models, S1–S3, `bm_common`, the registry or migrations V1–V9. Research doc section 11.

- **Stage 1 — pairings, migration V10, CLI** (merged into main in PR #9, with the V11 protocol safeguards):
  - V10 (new file): `twin.model_pairing` with a consistency trigger and one ACTIVE pairing per building; DRAFT
    backfill of every existing control model (deterministic ids); `twin.scenario` gains `pairing_id`, `request`,
    `inputs_sha256`, `engine_version`; `twin.scenario_result.energy_kwh`/`peak_kw` nullable with `energy_basis`
    and `stored_heat`; `bm_r_twin` loses read access to `occ`. Applied to the local database by Flyway.
  - `twin/pairing.py` and CLI commands `pairing-list/create/compose/validate/activate/retire/show`.
  - Local database: M2.1 pairings ACTIVE (DFAB `0ecb5982…`, SolAce `d8313693…`, UMAR `dabf6ada…`), M2 pairings
    DRAFT; all 462 `ml.model` and 6 `twin.twin_model` rows byte-identical.
  - Tests: 12 new (63 S4).
  - Finding for stage 3: training has closed-valve runs of 9–18 days, so the approved 6-h HVAC_OFF rule will be
    rechecked against closed valves under demand; any change goes up for approval.
- **Stage 2a — execution-safety foundation** (authorized 2026-12-14; D3 and D7 approved 2026-12-15; merged
  into main in PRs #16–#22, last merge `a0f7528`; final audit 2026-12-20, research doc 13.13 part 10):
  - New modules in `twin/`: `manifest.py` (empty approved-model manifest; allowlist `m2`, `m2.1`),
    `verified_loader.py` (manifest first, one read, SHA-256 against the manifest, same bytes deserialized),
    `bundle_validation.py` (strict checks, sealed immutable views), and `execution_guard.py`
    (`_compatible`, a pure compatibility check; `run_guarded`, which runs an unlocked preflight, loads
    artefacts with no connection open, then rechecks under `FOR SHARE` locks on pairing, thermal
    `ml.model`, `twin.twin_model` and control `ml.model` with a 3 s lock timeout before calling `fn`; it
    always rolls back, and a connection lost during `fn` fails closed).
  - Not changed: existing files, the registry, migrations (V11 is still the latest), contracts, routes, CLI
    and `twin.scenario*` rows. `run_guarded` is called only from tests.
  - Tests: 6 new files, synthetic fixtures only. Digital-twin suite on `a0f7528`: 1,172 passed (focused:
    manifest and loader 194, bundle validation 569, guard unit 229, guard on PostgreSQL 41); macOS arm64,
    Python 3.12.13, Testcontainers PostgreSQL 16.16. Linux not tested.
  - Status: complete as a safety foundation, **not approved for any real model**: the production manifest is
    empty, so every real pairing is refused until entries are added through a separately reviewed change
    with explicit owner approval. Open limitations (pickle trust boundary, in-memory pins only, `fn` is
    trusted code, writer delay under overlapping runs, no Linux or real-artefact run) are listed in research
    doc 13.13 part 10.
- **Stage 2b-α — synthetic-only engine engineering** (authorized 2026-12-20, owner decision D1 option B;
  research doc 13.14; extended 2026-12-21, research doc 13.15: the owner authorized 2b.3 with its decisions,
  2b.4 and a synthetic-only, in-memory 2b.5 orchestrator; 2b.1–2b.5 merged (PRs #25, #27, #29, #30, #31),
  which completes the authorized synthetic-only engineering; this is software engineering, not research or
  real-world validation: real-building execution stays paused, the production manifest is empty, and no
  intervention effect or energy saving is validated or claimed; 2b.6 is not authorized; research doc 13.19):
  - *Original scope as of 2026-12-20 (historical; extended on 2026-12-21, below; current state: 2b.1–2b.5
    merged).* Authorized then: synthetic-only engineering and testing of 2b.1 timeline simulator, 2b.2
    request parsing, scope and validity checks, 2b.3 historical input builder and split policy, 2b.4
    energy and peak KPIs.
  - Each submilestone needs its own implementation plan and explicit owner approval before implementation,
    and a code review before merging. The design decisions it depends on (for example D4, D5, D6, D9, D12,
    action overlap, hashing and the simulator strategy) are not resolved by this authorization.
  - Not authorized as of 2026-12-20: real-building scenario execution, production manifest entries,
    real-model execution, protocol changes, migrations, persistence, S2 comfort integration, stored-heat
    calculation, orchestration and CLI (2b.5), real-data runs (2b.6), M4 and S5. (On 2026-12-21 only an
    in-memory, synthetic-only 2b.5 orchestrator was added; the CLI and every other item here remain
    unauthorized.)
  - Stage 2a decisions, the empty manifest and all scientific restrictions are unchanged.
  - 2026-12-21 (research doc 13.15): 2b.3, 2b.4 and an in-memory 2b.5 orchestrator are authorized for
    synthetic-only engineering. Still not authorized: real-building scenario execution and 2b.6, production
    manifest entries, allowlist changes, migrations and persistence, S2 comfort, stored heat, D14 hashing,
    D-ENV, D9, HTTP routes and contract changes (M4), S5.
  - **2b.1 timeline simulator — complete** (plan approved 2026-12-20; merged in PR #25, merge `9b1ac82`,
    2026-12-19 21:10 UTC):
    - New `twin/scenario_timeline.py`: an immutable, validated `Timeline` (per-step setpoint shift, valve
      scaling, valve off; NumPy arrays only, finite, exactly the runs' shape) and `simulate_timeline`,
      returning `T` and `u` only. It calls the public `control`/`rc` helpers and copies only the
      `closed_loop` loop body; scaling and off act on delivered heat only, and valve lag and integral state
      continue across timeline changes. Thermal and controller checks match `bundle_validation`
      (`rc.bounds` per valve kind, `d = 0` on single-mode valves, controller keys, bounds and unfitted
      parameter); `ref`, `meter_mode` and `closure_gate` are refused. `u_scale` has no range (D5, 2b.2).
      No I/O, database or model access; nothing outside the tests calls it.
    - Tests: new `tests/test_scenario_timeline.py`, synthetic fixtures only. Byte-exact equality (no
      tolerances) with `control.closed_loop` for constant timelines over all 24 thermal × controller × valve
      kind combinations (plus lag at alpha 1) and 12 interventions; changing timelines checked against a
      shifted-setpoint oracle, causal prefixes and an independent scalar reference loop; validation,
      determinism, import isolation and no I/O; all 21 mutation checks caught. Digital-twin suite on the
      final implementation (`6a8efed`) and on merged `main` (`9b1ac82`): 2,037 passed, 2 skipped (platform
      dtype case), 0 failed; macOS arm64, Python 3.12.13. Linux not tested.
    - Not changed: frozen modules, Stage 2a modules, contracts, migrations (V11 is still the latest), the
      empty manifest and the `m2`/`m2.1` allowlist. Software correctness only: no evidence of intervention
      accuracy or energy savings, and no real-building or real-model run.
  - **2b.2 request parsing and validity checks — complete** (plan approved 2026-12-20 with D5, D6, D12 and
    the action-window rules for overlapping and out-of-horizon actions, for 2b.2's synthetic scope only;
    merged in PR #27, commits `82366d0` and `ffc3b23`, merge `1c611ae`, 2026-12-20 17:34 UTC):
    - New `twin/scenario_request.py`: `parse_request` parses and validates a request in the existing
      contract shape (no contract change) in two stages, syntax then semantics, each raising one
      400 VALIDATION_FAILED with sorted field errors that carry no request values. Unknown fields are
      refused; start, offsets and durations must be on the 15-minute grid and are never rounded; actions
      cover half-open step windows inside the horizon; effectful actions need at least 15 minutes; effectful
      actions on one zone may not overlap, and adjacent actions stay separate. Values: SET_SETPOINT an
      absolute setpoint of 10–30 °C, HVAC_REDUCE the fraction of valve heat kept (0–1), HVAC_OFF and
      NO_ACTION null. The result is frozen and normalized: start in UTC, signed zero folded to +0.0, and
      actions sorted deterministically, so equivalent requests in any action or key order give the same
      result.
    - New `twin/scenario_actions.py`: `check_capability` checks a request against a pairing scope in the
      `compose_scope` shape: building and zones (400), DATA_DRIVEN backend only, any weather override,
      SCHEDULE_SHIFT, unsupported zone actions, the scope protocol against the `m2`/`m2.1` allowlist and
      zone configurations against the 2b.1 simulator (422 CAPABILITY_MISSING). It never widens the scope.
      `assess_validity` applies only the approved 24-h horizon rule (a flag, or 422 OUT_OF_DISTRIBUTION
      when the request asks for rejection). `zone_timeline` converts a zone's actions into the 2b.1
      `Timeline`: SET_SETPOINT as `value − measured setpoint` (the controller sees the requested value, or
      within one ulp of it), HVAC_REDUCE as `u_scale`, HVAC_OFF as `valve_off`, NO_ACTION as nothing.
    - New tests `tests/test_scenario_request.py` (168) and `tests/test_scenario_actions.py` (74), synthetic
      requests and scopes only: validation, capability and validity rules, byte-exact equality with
      `control.closed_loop` through the 2b.1 simulator, signed-zero and order-independent normalization,
      determinism, import isolation and no I/O; all 25 mutation checks caught. Digital-twin suite on the
      final implementation (`ffc3b23`) and on merged `main` (`1c611ae`): 2,279 passed, 2 skipped (the
      platform `longdouble` dtype case in `test_scenario_timeline`), 0 failed; macOS arm64, Python
      3.12.13. Linux not tested.
    - Limitations: the measured setpoint passed to `zone_timeline` is checked for type, dtype, exact shape
      and finiteness only; its alignment with the runs, the request's time steps and the zone is the
      caller's responsibility and cannot be checked from the array. The construction seal on parsed
      requests guards against accidental misuse (direct construction, `dataclasses.replace`) and is not a
      security boundary. The capability check trusts the scope it is given; model identity stays with the
      stage 2a execution guard.
    - Deferred: D9 (the 6-h HVAC_OFF/HVAC_REDUCE rule versus R6) is not applied and stays unapproved;
      SCHEDULE_SHIFT, weather override and other backends stay refused; nothing calls these modules outside
      the tests (orchestration, CLI and HTTP are 2b.5 and M4).
    - Not changed: frozen modules, the 2b.1 simulator, Stage 2a modules, contracts, migrations (V11 is still
      the latest), the empty manifest and the `m2`/`m2.1` allowlists. Software correctness only: no
      evidence of intervention accuracy or energy savings, and no real-building or real-model run.
  - **2b.3 historical input builder and split policy — complete** (plan revision 5; owner decisions of
    2026-12-21: D4 option A, D-2b3-2 to D-2b3-13 as recommended, T2, D-2b3-11 not approved; research doc
    13.15 parts 2 and 5; independent read-only audit: pass with non-blocking findings; merged in PR #29,
    head `822b137`, merge `5f14b58`, 2026-12-21 17:44 UTC; full digital-twin suite on merged `main`:
    2,457 passed, 2 skipped, 0 failed):
    - New `twin/scenario_split.py` (pure split policy: parsing, normalized-instant consistency, read window,
      rules M and X, option A) and `twin/scenario_inputs.py` (metadata, split consistency and policy before
      the single bounded observation query; T2 structural target in memory; frozen run construction; exactly
      one run per zone or the whole request refused; fixed problem payloads; read-only output with
      provenance and the conservative `order_sensitive_aggregation` warning; no `hvac_power`, no outcome).
    - Tests: `tests/test_scenario_split.py` (74) and `tests/test_scenario_inputs.py` (104), synthetic only.
      2b.3 tests 178 passed; full digital-twin suite 2,457 passed, 2 skipped (existing platform case),
      0 failed; macOS arm64, Python 3.12.13. Linux not tested. Mutation checks: 36 of 41 caught; the five
      not caught are masked by another invariant or unreachable (research doc 13.15 part 5).
    - Not changed: the twelve frozen modules, contracts, migrations (V11 latest), the empty manifest and the
      `m2`/`m2.1` allowlists. Software correctness only: no evidence of intervention accuracy or savings.
  - **2b.4 energy and peak KPIs — complete** (authorized 2026-12-21; research doc 13.16; independent
    read-only audit: pass with non-blocking findings; merged in PR #30, head `0ac7e8b`, merge `945feec`,
    2026-12-21 20:09 UTC; full digital-twin suite on merged `main`: 2,510 passed, 3 skipped, 0 failed):
    - New `twin/scenario_kpis.py` (pure): valve heat of the simulated valves, modelled HVAC thermal power
      from the control model's power model, energy (per step |P|·0.25 h, summed over the horizon, kWh) and
      peak (max |P|), byte-equal to the milestone-2
      evaluation arithmetic; HVAC_THERMAL only with a power model, else UNAVAILABLE (null); cost and CO2
      always null; offset caveat for milestone-2 power models; contract delta with `energy_pct` null below a
      0.1 kWh baseline. Inputs are simulated valves only; every result is labelled simulated and not
      validated. No comfort, no stored heat.
    - Tests: `tests/test_scenario_kpis.py` (54, synthetic). Full digital-twin suite 2,510 passed, 3 skipped
      (platform `longdouble` cases), 0 failed; macOS arm64, Python 3.12.13; Linux not tested. Mutation
      checks: 23 of 24 caught (the survivor is equivalent).
  - **2b.5 in-memory scenario orchestrator — complete** (authorized 2026-12-21; research doc 13.17;
    independent read-only audit of `2724d7a`: pass with non-blocking findings, F1 fixed in `d55074b` and
    re-audited, test gap N1 closed in `6ab7f17` and re-audited with no findings; merged in PR #31, head
    `6ab7f17`, merge `dd2fc6e`, 2026-12-22 13:59 UTC; full digital-twin suite on merged `main`: 2,556
    passed, 3 skipped, 0 failed):
    - New `twin/scenario_engine.py`: `run_scenario(raw_request, pairing_id)` = 2b.2 parsing and validity, an
      action gate (SET_SETPOINT refused), the stage 2a execution guard, a cross-check of the stored scope
      against the verified views, 2b.3 inputs, 2b.1 baseline and what-if simulation and 2b.4 KPIs, in
      memory. No persistence, hashing, logging, CLI, HTTP route or contract change; the empty manifest
      refuses every real pairing.
    - Tests as first implemented (`2761704`; same code at the audited head `2724d7a`, historical):
      `tests/test_scenario_engine.py` (36), end to end on the session's synthetic b-twin models through the
      real guard and verified loader with a test-only manifest. Implementer's mutation checks: 22 of 23
      caught (the survivor duplicates guard rule C7). Full digital-twin suite 2,546 passed, 3 skipped, 0
      failed; macOS arm64, Python 3.12.13; Linux not tested.
    - Audit fix F1 (2026-12-22, `d55074b`): `simulate` refuses inputs whose start or zone set differ from
      the request's (before any simulation or KPI); 9 tests added (45). Full suite 2,555 passed, 3
      skipped, 0 failed. Implementer's F1 mutation checks 8 of 8; independent re-audit 10 of 11 (N1).
    - Re-audit N1 (2026-12-22, `6ab7f17`, test only): a same-count zone substitution is refused; 1 test
      added (46). Full suite 2,556 passed, 3 skipped, 0 failed. Implementer's F1 mutation checks 9 of 9;
      independent re-audit 10 of 10, no findings. These are the final 2b.5 figures.
  - **Audit follow-ups** (none blocking; register and statuses in research doc 13.19): from the PR #29
    audit, F1 (frozen `data.py` "building not found" message repeats the caller's building id; deferred,
    needs a frozen-module authorization), F2 (`load_inputs` reports an unknown zone as insufficient
    history, not a capability error; open, optional), F3 (one mapping problem refuses the whole building;
    noted, by design) and F4 (mutation scripts not committed; open, process); from the PR #30 audit, F2 (64-zone limit untested), F3 (zero-step check not tested on its own), F4 (energy wording:
    absolute power per step, then summed; resolved in the docs, the module docstring is unchanged) and F5
    (extended-precision check skipped on macOS; Linux not tested), the others open; from the PR #31 audit, F2–F6 (model versions in the outcome, a power zone without a
    controller, a step-count mismatch, capability notes, the pairing id type check on its own), all open
    and optional.
  - **Blocked** (research doc 13.18): 2b.6 real-data runs; R4–R7; S2 comfort, stored heat, D14, D-ENV,
    persistence, CLI, HTTP and contract work; SET_SETPOINT execution.
- **Remaining stages** (each reviewed before the next; stage 2 paused until remediation R2–R4 and R6 are settled, research doc section 13; stage 2a, above, is closed and stage 2b-α, above, is the only other authorized part; D2 and D8–D11 still unapproved; D4 approved only as option A (a scenario's horizon must lie in the training split, no validation flag) for 2b.3's synthetic-only input builder (research doc 13.15 part 2), which approves no other D4 option, no validation- or test-split scenario dates, no test-year tuning and no lifting of the stage 2 pause; D3 and D7 approved for stage 2a only; and D5, D6 and D12 approved for 2b.2's synthetic scope only; the 2b submilestones 2b.1–2b.6 regroup the stages below as a plan of future work and authorize nothing by themselves: the stage 2b-α authorization covers 2b.1–2b.4 and, since 2026-12-21 (research doc 13.15), an in-memory, synthetic-only 2b.5 orchestrator; 2b.1–2b.5 are merged (synthetic-only engineering), and 2b.6 (real-data runs) is not authorized): 2 timeline simulation (equal to the milestone-2 closed loop
  for constant timelines); 3 inputs and validity checks; 4 results (energy, peak, stored heat); 5 S2 comfort
  client, orchestrator, input hash and `scenario-verify`; 6 real-data runs on training/validation dates and docs;
  then full regression and PR. *Delivered so far* (synthetic-only, merged): 2b.1 timeline simulator, 2b.2
  request and action validation, 2b.3 input loading and split policy, 2b.4 energy and peak KPIs, and 2b.5
  an in-memory orchestrator only. *Not delivered* (planned in the stages above or in section 11 of the
  research doc, still unauthorized or deferred): the S2 comfort client, stored heat, persisted scenario
  requests, the SHA-256 input hash (D14), the scenario CLI, `scenario-verify`, and the HTTP routes and
  batch endpoint (M4).
- Contract additions (`twin_model_id`, `stored_heat`) deferred to milestone 4 (decision 10).

## Open items

- Backend gaps to close in later steps: `Idempotency-Key` is accepted but not yet enforced; module facades (agent, experiments; forecasts, occupancy, comfort, anomalies and twin exist) come with their modules; the backend does not yet call ingestion's `/v1/mappings:validate` for deep (file-level) validation — it validates against the schema and the worker re-validates before ingesting.

- Carbon: Electricity Maps free CSVs were discontinued (Mar 2026); using the UNIGE typical-year hourly Swiss CO2 file in `data/raw/carbon/` instead. Optional: apply for Electricity Maps academic access for dated hourly series.
- Confirm licences for NEST raw data and ROBOD.
- Agentic comparison: the other three SolAce weeks and all of DFAB (up to 21 calls a day and building; 500 free Gemini calls a day).
- `GET /internal/telemetry/series` (backend-internal contract) is not built; nothing uses it.
- Git: GitHub repository `junaidzakee/buildingmind` (remote `origin`); S1, S2 and S3 merged into `main` through PRs #1–#3 (status record PR #4); S4 milestone 1 merged through PR #5 (status record PR #6, folded into PR #7); S4 milestone 2 merged through PR #7; milestone 2.1 merged through PR #8; M3 stage 1 through PR #9; remediation R0–R3 through PRs #10–#13; M3 stage 2a authorization and decisions through PRs #14–#15, its code through PRs #16–#22 and its final audit record through PR #23; stage 2b-α authorization through PR #24; 2b.1 through PR #25 (closure record PR #26), 2b.2 through PR #27 (closure record PR #28), 2b.3 through PR #29, 2b.4 through PR #30 and 2b.5 through PR #31. A CI workflow runs on every push to `main` and every pull request.
- Timing-sensitive S4 tests: `test_execution_guard_db.py` counts database sessions straight after a connection closes and sometimes sees one that is still ending (`assert 1 == 0`), mostly on a busy machine. Also on the code before S2 phase 1 (11 of 14 runs under load). The test should wait for the count.
- End-to-end smoke test: when the ingestion worker is running it can claim the smoke test's ingestion job (which fails by design on a missing file) before the "job is QUEUED" check, failing that check and the following 409 check. Not a backend defect; the test should tolerate a claimed job.

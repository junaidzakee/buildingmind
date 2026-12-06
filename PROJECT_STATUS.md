# Project status

Last updated: 2026-12-05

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
- **Build step 4a — S1 forecasting** (branch `feat/forecasting`):
  - `ml-services/forecasting`: direct multi-horizon models (15, 30, 60, 1440 min), context sets ENERGY_ONLY / ENERGY_WEATHER / ENERGY_WEATHER_OCCUPANCY, algorithms linear (ridge), random forest, XGBoost; 90% intervals from validation residuals; model registry in `ml.model` with SHA-256-checked artefacts; train/evaluate jobs; `/v1/forecasts`, `/v1/expected-consumption`, model endpoints; ablation CLI; Docker image and compose services.
  - Assumptions: observed weather at the target time stands in for a weather forecast; synthetic occupancy is used only as a known schedule input.
  - `bm_common.metrics` (MAE, RMSE, MAPE excluding near-zero loads, sMAPE, MASE, CV(RMSE), R²); migration V9 (ML services queue jobs); `bm_forecasting` login; `run-ml.sh`.
  - Real data: context ablation on SolAce gross power, 3 algorithms x 3 contexts, validated and tested (36 horizon models, metrics in `ml.model`); best on validation (random forest, full context) is ACTIVE for `b-solace`.
  - Tests: 12 forecasting tests (real PostgreSQL, least-privilege login, contract checks, tampered-artefact refusal, fresh-process startup); ingestion 22/22. Fixed a startup crash in `bm_common` logging that only appeared outside pytest.

## Next (build order, ARCHITECTURE §13)

1. ~~OpenAPI files in `contracts/openapi/` for every service, with Prism mocks.~~ Done; run the mocks once Docker images may be pulled.
2. ~~Flyway migrations; backend modules `building`, `dataset`, `telemetry`, `job`, `security`.~~ Done.
3. ~~Data ingestion service + mappings for NEST (3 units), ROBOD, ASHRAE DB II, LBNL.~~ Done.
4. ~~S1~~ (done) and S2, then S3 and S4, then optimisation. S1 open: deep models (LSTM, GRU, CNN-LSTM, Transformer), ablation on DFAB/UMAR, service-account tokens so the backend can call it.
5. S5 LangGraph agent, three policies, experiment runner.
6. Frontend features; BOPTEST profile.

## Open items

- Backend gaps to close in later steps: `Idempotency-Key` is accepted but not yet enforced; the SSE event stream, outbox relay and module facades (forecasts, anomalies, twin, agent, experiments) come with their modules; the backend does not yet call ingestion's `/v1/mappings:validate` for deep (file-level) validation — it validates against the schema and the worker re-validates before ingesting.

- Carbon: Electricity Maps free CSVs were discontinued (Mar 2026); using the UNIGE typical-year hourly Swiss CO2 file in `data/raw/carbon/` instead. Optional: apply for Electricity Maps academic access for dated hourly series.
- Confirm licences for NEST raw data and ROBOD.
- Claude API key for the agentic-ai service (needed from S5 onward).
- Git: first commit `94d48bf` is on `feat/contracts-v1`; `main` has no commits yet and there is no remote.

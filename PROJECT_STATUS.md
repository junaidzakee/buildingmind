# Project status

Last updated: 2026-12-05

## Done

- Requirements, dataset assessment, specification review and decisions (Claude Doc: "BuildingMind — Research & System Requirements Analysis", sections 0–17).
- External datasets downloaded and verified in `data/external/` (ROBOD, ASHRAE DB II, LBNL FDD fan-coil, ElCom tariffs, NEST raw 1-min + metadata).
- System architecture and module API contracts (`docs/architecture/`), five Mermaid diagrams (`docs/diagrams/`), example dataset mapping.
- Repository skeleton.
- **Build step 1 — contracts v1** (branch `feat/contracts-v1`): OpenAPI 3.1 for all nine APIs (`contracts/openapi/`), shared components, 9 event schemas, dataset-mapping schema, validation script (21 examples, 0 failures; negative test catches bad types, ranges, enums, duplicate operationIds, broken `$ref`s, invalid mappings), Prism mock compose file (not yet run).

## Next (build order, ARCHITECTURE §13)

1. ~~OpenAPI files in `contracts/openapi/` for every service, with Prism mocks.~~ Done; run the mocks once Docker images may be pulled.
2. Flyway migrations; backend modules `building`, `dataset`, `telemetry`, `job`, `security`.
3. Data ingestion service + mappings for NEST (3 units), ROBOD, ASHRAE DB II, LBNL.
4. S1 and S2, then S3 and S4, then optimisation.
5. S5 LangGraph agent, three policies, experiment runner.
6. Frontend features; BOPTEST profile.

## Open items

- Copy the three prepared NEST CSVs from Downloads into `data/raw/`.
- Fetch Open-Meteo humidity for Dübendorf; generate canton Zurich holidays.
- Electricity Maps carbon data (needs the user's free account).
- Confirm licences for NEST raw data and ROBOD.
- Claude API key for the agentic-ai service (needed from S5 onward).
- First commit: git is initialised, nothing committed yet (so `main` has no commits).

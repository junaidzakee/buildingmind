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

## Next (build order, ARCHITECTURE §13)

1. ~~OpenAPI files in `contracts/openapi/` for every service, with Prism mocks.~~ Done; run the mocks once Docker images may be pulled.
2. Flyway migrations; backend modules `building`, `dataset`, `telemetry`, `job`, `security`.
3. Data ingestion service + mappings for NEST (3 units), ROBOD, ASHRAE DB II, LBNL.
4. S1 and S2, then S3 and S4, then optimisation.
5. S5 LangGraph agent, three policies, experiment runner.
6. Frontend features; BOPTEST profile.

## Open items

- Carbon: Electricity Maps free CSVs were discontinued (Mar 2026); using the UNIGE typical-year hourly Swiss CO2 file in `data/raw/carbon/` instead. Optional: apply for Electricity Maps academic access for dated hourly series.
- Confirm licences for NEST raw data and ROBOD.
- Claude API key for the agentic-ai service (needed from S5 onward).
- Git: first commit `94d48bf` is on `feat/contracts-v1`; `main` has no commits yet and there is no remote.

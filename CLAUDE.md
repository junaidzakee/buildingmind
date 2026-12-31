# CLAUDE.md

Guidance for Claude Code in this repository.

## Read first

- `docs/architecture/ARCHITECTURE.md` — architecture decisions AD-1 to AD-10 are binding.
- `docs/architecture/API_CONTRACTS.md` — module contracts; change contracts before code.
- `PROJECT_STATUS.md` — what exists and what is next.

## Rules

- **Contracts first.** Any API change starts in `contracts/` (OpenAPI 3.1 / JSON Schema). Within `/v1`, additive changes only. Generated code (Pydantic models, Java clients, TS types) is never edited by hand.
- **Module boundaries.** A module never imports another module's code or reads another module's tables. Allowed calls are listed in ARCHITECTURE §1. `ml-services/common` holds infrastructure only, never module logic.
- **Canonical data only.** Services read canonical point types and capabilities, never dataset column names. New dataset → new mapping in `contracts/dataset-mappings/`.
- **Agent safety.** The agent never writes setpoints; only the backend action service does, after the safety policy. LLM output is schema-validated; all numbers come from S1–S4 and the optimiser.
- **Language model.** Claude (official `anthropic` Python SDK) or Gemini (Google's REST API through `httpx`), called only from `agentic.tools.llm` inside LangGraph nodes. `BM_LLM_PROVIDER` picks one (default: the one whose key is set, Claude if both), `BM_LLM_MODEL` the model (defaults `claude-opus-5-5`, `gemini-3.8-flash`). Both must keep working. No third-party LLM wrappers. Name the model with every agentic result.
- **Data.** Never modify files in `data/external/` or `data/raw/`. Respect the shared split (train Jul 2019–Jun 2021, validation Jul 2021–Jun 2022, test Jul 2022–Jun 2023 for NEST). Synthetic occupancy (`quality=2`) is never a prediction target.
- **Laptop compute.** CPU-friendly defaults; keep deep models small.
- **Diagrams.** Edit `docs/diagrams/*.mmd`; the blocks in ARCHITECTURE.md are copies and must be regenerated from them.
- **Results and reports.** Keep metrics in the database and job results; write reports only when asked.

## Commands

- Contracts: `python contracts/scripts/validate_contracts.py` (deps in `contracts/scripts/requirements.txt`).
- Backend: `cd backend && mvn test` (Testcontainers PostgreSQL; needs Docker). Includes the Spring Modulith boundary check.
- Local stack: see README "Run locally"; end-to-end check `./tests/e2e/smoke-backend.sh`.
- Python services use Python 3.12 (`.python-version`), one venv at `ml-services/.venv`. Tests: `cd ml-services/<service> && ../.venv/bin/python -m pytest` (Testcontainers; needs Docker).
- Run an ML module locally as its own DB login: `./infrastructure/scripts/run-ml.sh <service> <module> [args]` (e.g. `forecasting forecasting.experiments ablation --building b-solace --target electric_power_gross`).
- Dashboard: `cd frontend && npm run typecheck && npm test && npm run build`; browser tests against the running local stack: `npm run e2e`. API types: `npm run generate:api`, never edited by hand.
- Point types and canonical units: `ml-services/common/bm_common/points.py` — add a type there before using it in a mapping.

## Conventions

- Time in UTC, SI units, 15-minute canonical step.
- Errors as RFC 9457 problem+json with a stable `code`.
- Every service exposes `/health`, `/ready`, `/v1/info`, `/metrics` (the backend: `/actuator/health`, `/actuator/prometheus`).
- New SQL goes in a new Flyway file `infrastructure/database/migrations/V<n>__<name>.sql`; never edit an applied migration.

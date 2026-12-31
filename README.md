# BuildingMind

An agentic AI system for autonomous energy optimisation in smart buildings. Five research modules work together:

| Module | What it does | Service |
| --- | --- | --- |
| S1 | Energy consumption forecasting (15 min to 24 h) | `ml-services/forecasting` |
| S2 | Occupancy and thermal comfort prediction (PMV/PPD) | `ml-services/occupancy-comfort` |
| S3 | Context-aware, explainable anomaly and waste detection | `ml-services/anomaly-detection` |
| S4 | Data-driven digital twin and what-if simulation | `ml-services/digital-twin` |
| S5 | Agentic AI (LangGraph) and optimisation (SciPy, HiGHS) | `agentic-ai`, `ml-services/optimization` |

**Status:** contracts, backend foundation and data ingestion built; all datasets loaded. S1 forecasting, S2 occupancy/comfort and S3 anomaly detection built and evaluated on real data (S3 also on the labelled LBNL fault benchmark); S2 is complete for now: its four chosen models are active on the local stack, and the backend serves its occupancy and comfort answers to users. S4 digital twin in progress. See [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Documentation

- [System architecture](docs/architecture/ARCHITECTURE.md) — decisions, components, frontend, backend, ML services, agent, twin, database, communication, security, deployment
- [Module API contracts](docs/architecture/API_CONTRACTS.md) — endpoints, payloads, events, dataset adapter contract
- S2, occupancy and comfort: [method and results](docs/research/S2_OCCUPANCY_COMFORT.md), [guide for Student 5](docs/integration/S2_FOR_STUDENT_5.md), [deployment](docs/integration/S2_DEPLOYMENT.md), [paper draft](docs/research/S2_PAPER_DRAFT.md)
- S5, agentic AI and optimisation: [rules, results and limits](docs/research/S5_AGENTIC_AI.md)
- [Diagrams](docs/diagrams/) — Mermaid sources
- [External datasets](data/external/README.md) — sources, versions, licences, checksums

## Stack

React + TypeScript · Java 21 + Spring Boot 4.1 · Python 3.12 + FastAPI · scikit-learn, XGBoost, PyTorch · LangGraph + Claude or Gemini API · SciPy, HiGHS · PostgreSQL 16 · Keycloak · Docker Compose

## Continuous integration

`.github/workflows/ci.yml` runs the contract check, the backend tests and every Python service's tests on GitHub's Ubuntu runners. It runs on every push to `main`, on every pull request, and by hand (Actions → CI → Run workflow).

## Run locally

Needs Docker Desktop, Java 21, Maven 3.9 and Python 3 (for scripts).

```bash
./infrastructure/scripts/init-env.sh
```

```bash
docker compose up -d postgres keycloak
```

```bash
./infrastructure/scripts/create-dev-users.sh
```

Service accounts for service-to-service calls (Keycloak clients `bm-backend`, `bm-anomaly-detection`, `bm-agentic-ai`, `bm-optimization` and `bm-digital-twin`; secrets are added to `.env`; `./tests/e2e/service-clients.sh` checks the script on a throw-away Keycloak):

```bash
./infrastructure/scripts/create-service-clients.sh
```

```bash
docker compose --profile app up -d --build backend
```

```bash
./tests/e2e/smoke-backend.sh
```

With the `ml` services running, the digital twin's building state and what-if answers (setpoint 23 or 24 °C, HVAC reduced for 30 minutes) can be shown and checked with:

```bash
python3 tests/e2e/check-digital-twin.py
```

### The dashboard

Needs Node.js 22 and Google Chrome (for the browser tests only). With the `app` and `ml` services running:

```bash
npm --prefix frontend install
```

```bash
npm --prefix frontend run dev
```

Open `http://localhost:5173` and sign in as `viewer`, `researcher`, `operator` or `admin` (password `BM_DEV_USER_PASSWORD` in `.env`). The dashboard replays the recorded data: the time control in the top bar sets the moment every page shows. Predictions, simulations and measurements are drawn differently on purpose. Design and limits: [dashboard plan](docs/frontend/DASHBOARD_PLAN.md).

Checks: `npm test` (logic) and `npm run e2e` (browser, against the running local stack; it starts, rejects and approves decisions in simulation), both in `frontend/`.

### The decision agent

With the `ml` services running, one decision can be shown from start to end: the agent looks at the building, recommends an action, an operator approves it, it is applied in simulation and evaluated.

```bash
python3 tests/e2e/check-agentic-ai.py
```

This uses the optimiser without a language model. The agentic policy needs one key in `.env`; set it in the file, not on the command line:

| Provider | Setting in `.env` | Default model | Cost |
| --- | --- | --- | --- |
| Gemini | `GEMINI_API_KEY` ([Google AI Studio](https://aistudio.google.com)) | `gemini-3.8-flash` | Free tier with daily limits; Google may use what is sent |
| Claude | `ANTHROPIC_API_KEY` ([Claude Console](https://platform.claude.com)) | `claude-opus-5-5` | Billed |

If both keys are set, Claude is used; `BM_LLM_PROVIDER=gemini` or `claude` decides otherwise. `BM_LLM_MODEL` picks another model of that provider. After a change, restart the two containers and run a decision with the agentic policy:

```bash
docker compose --profile ml up -d agentic-ai agentic-ai-worker
```

```bash
python3 tests/e2e/check-agentic-ai.py b-solace 2020-07-06T10:00:00Z AGENTIC
```

With a key set, every HIGH or CRITICAL anomaly also starts an agentic cycle. The comparison of the rule, the optimiser and the agent on one building and period, and the table of all finished comparisons:

```bash
python3 tests/e2e/compare-policies.py run b-solace 2020-08-17 2020-08-24 RULE_BASED OPTIMISATION
```

```bash
python3 tests/e2e/compare-policies.py table
```

Rules, results and limits: [S5, agentic AI and optimisation](docs/research/S5_AGENTIC_AI.md).

### Datasets

Load the datasets (expects `data/raw/` and `data/external/`, see `data/external/README.md`):

```bash
./infrastructure/scripts/create-service-logins.sh
```

```bash
python3 -m venv ml-services/.venv && ml-services/.venv/bin/pip install -e ml-services/common -e "ml-services/data-ingestion[test]"
```

```bash
ml-services/.venv/bin/python infrastructure/scripts/load_datasets.py
```

```bash
./infrastructure/scripts/run-ingestion-worker.sh --drain
```

The worker can also run in Docker: `docker compose --profile ml up -d --build`.

- `init-env.sh` writes `.env` with random local passwords (git-ignored).
- `create-dev-users.sh` creates the users `viewer`, `researcher`, `operator`, `admin` (one per role) with the password `BM_DEV_USER_PASSWORD` from `.env`.
- API: `http://localhost:8080/api/v1` · Keycloak: `http://localhost:8081` (admin user `admin`, password `KEYCLOAK_ADMIN_PASSWORD` in `.env`).
- Backend tests (start their own PostgreSQL with Testcontainers): `cd backend && mvn test`.

## Repository layout

```text
frontend/          React SPA
backend/           Spring Boot modular monolith (the only public API)
ml-services/       FastAPI services: data-ingestion, forecasting, occupancy-comfort,
                   anomaly-detection, digital-twin, optimization, common (shared library)
agentic-ai/        LangGraph agent service: agents, workflows, tools, evaluation
contracts/         OpenAPI, event schemas, dataset mappings (source of truth for all APIs)
infrastructure/    Dockerfiles, proxy and Keycloak config, Flyway migrations
data/              datasets (not committed)
docs/              architecture, diagrams, research
tests/             contract, integration and end-to-end tests
```

## Data

`data/external/` holds the downloaded public datasets. The three prepared NEST CSVs (DFAB, SolAce, UMAR) are expected in `data/raw/`.

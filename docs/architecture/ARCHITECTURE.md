# BuildingMind — System Architecture

Status: **Design v1.0 — approved requirements, no implementation yet** · Date: 2026-12-05
Companion documents: [API contracts](API_CONTRACTS.md) · diagrams in [`docs/diagrams/`](../diagrams/) (Mermaid sources; the copies embedded below are generated from them).

BuildingMind is built as **one Spring Boot backend that owns users, workflow and persistence, six independent Python services that own the science, and one LangGraph agent service that reasons across them**. Every module talks to every other module only through versioned contracts in [`contracts/`](../../contracts/), and every dataset enters through an adapter that maps it to one canonical data model. That is what lets each research module change its internals, and lets new dataset formats arrive, without breaking the others.

The five research modules keep the names from the specification: **S1** forecasting, **S2** occupancy and comfort, **S3** anomaly detection, **S4** digital twin, **S5** agentic AI and optimisation.

---

## 0. Architecture decisions

| ID | Decision | Why |
| --- | --- | --- |
| AD-1 | The Spring Boot backend is the **only entry point** for the frontend. Python services are never exposed publicly. | One place for authentication, authorisation, audit, rate limits and persistence of user-facing state. |
| AD-2 | Each research module is a **separate FastAPI service** with its own container, schema and model artefacts. | Modules evolve and deploy independently; a failing module degrades one capability, not the system. |
| AD-3 | **Contract-first**: OpenAPI 3.1 and JSON Schema files in `contracts/` are the source of truth. Java, Python and TypeScript clients and models are generated from them. | Modules depend on contracts, never on each other's code. Mock servers let a module be built before its dependencies exist. |
| AD-4 | **Canonical data model + dataset adapters** (building → zone → equipment → point → observation, SI units, UTC). Each dataset declares a **capability manifest**. | New dataset formats need a mapping file, not code changes in five modules. Modules negotiate on capabilities (e.g. "real occupancy") instead of column names. |
| AD-5 | **One PostgreSQL cluster, one schema per module**, all DDL in Flyway migrations under `infrastructure/database/migrations`. Each service has its own database role. | Simple to run on a laptop; ownership stays clear; least-privilege access. |
| AD-6 | **Synchronous REST** for request/response; **async jobs** (202 + job resource) for training and long simulations; **events** via a transactional outbox in PostgreSQL. No message broker in v1. | Laptop-only compute (decision 17 in the requirements doc). A broker can replace the outbox relay later without changing contracts. |
| AD-7 | **The agent never writes to the building.** It produces recommendations; the backend's action service applies them after the safety guard and the approval rules. | Hard comfort and safety limits stay outside the LLM. |
| AD-8 | The digital twin has a **pluggable simulation backend** (data-driven model, BOPTEST, later EnergyPlus). | Same scenario contract whether the twin is learned from NEST data or validated against BOPTEST. |
| AD-9 | The LLM is used **only to plan candidate actions and explain decisions**. All numbers come from S1–S4 and the optimiser. LLM output is schema-validated against an action catalogue. | Reproducible numbers, bounded cost, and resistance to prompt injection or hallucinated setpoints. |
| AD-10 | **15-minute canonical resolution**, UTC timestamps, SI units, one shared train/validation/test split per dataset. | Matches the NEST data and prevents leakage between modules. |

---

## 1. High-level architecture

<!-- generated from docs/diagrams/01-system-architecture.mmd - edit the .mmd file, not this block -->
```mermaid
%% BuildingMind - overall system architecture
flowchart TB
  UI["React + TypeScript SPA"]

  subgraph EDGE["Edge"]
    direction LR
    PX["Reverse proxy - TLS, routing"]
    KC["Keycloak - OIDC identity provider"]
  end

  subgraph BE["Spring Boot backend"]
    direction LR
    API["REST API v1 + SSE stream"]
    MODS["Domain modules: building, dataset, telemetry, forecasting, occupancy, anomaly, twin, optimization, agent, experiment, job, audit"]
    ACT["Action service + safety policy"]
  end

  subgraph AG["S5 Agentic AI - LangGraph"]
    direction LR
    GRAPH["Decision graph: Energy, Occupancy, Anomaly, Twin, Decision agents"]
    TOOLS["Contract-typed tool adapters"]
  end

  subgraph ML["Python ML services - FastAPI"]
    direction LR
    ING["Data ingestion - dataset adapters"]
    FC["S1 Forecasting"]
    OC["S2 Occupancy and comfort"]
    AD["S3 Anomaly detection"]
    DT["S4 Digital twin"]
    OPT["Optimization - SciPy, HiGHS"]
  end

  subgraph DATA["Data"]
    direction LR
    PG[("PostgreSQL - schema per module")]
    ART[("Model artefact store")]
    RAW[("Dataset files - read-only")]
  end

  LLM["Claude or Gemini API"]
  BOP["BOPTEST emulator - optional"]

  UI --> PX
  UI -. "OIDC login with PKCE" .-> KC
  PX --> API
  API -. "JWT validation" .-> KC
  API --> MODS
  MODS --> ACT

  MODS -- "REST v1 contracts" --> ML
  MODS -- "start cycle, resume after approval" --> GRAPH
  GRAPH --> TOOLS
  TOOLS -- "REST v1 contracts" --> ML
  TOOLS -- "recommendations" --> API
  GRAPH -- "plan and explain only" --> LLM

  AD -- "expected consumption" --> FC
  DT -- "comfort evaluation" --> OC
  OPT -- "batch scenarios" --> DT
  DT -. "simulation backend" .-> BOP

  BE --> PG
  AG --> PG
  ML --> PG
  ML --> ART
  ING --> RAW
```

Source: [`01-system-architecture.mmd`](../diagrams/01-system-architecture.mmd)

**Layers**

| Layer | Technology | Responsibility |
| --- | --- | --- |
| Presentation | React + TypeScript SPA | Dashboards, scenario builder, approvals, experiments, dataset mapping |
| Edge | Reverse proxy (nginx), Keycloak | TLS, routing, single sign-on, token issuance |
| Application | Spring Boot (Java 21) | API, security, workflow, persistence of operational state, orchestration of ML and agent calls, action application, audit |
| Intelligence | Python FastAPI services | Data ingestion, S1–S4 models, optimisation (SciPy, HiGHS) |
| Agentic | Python FastAPI + LangGraph | S5 decision graph, specialist agents, tool adapters, language-model calls (Claude or Gemini) |
| Data | PostgreSQL, artefact volume, dataset files | Canonical time series, model registry, results, decisions, audit |
| Simulation (optional) | BOPTEST container | Closed-loop ground truth for twin validation and the S5 comparison |

**Allowed call graph** (anything not listed is forbidden and caught by contract tests and network policy):

| Caller | May call |
| --- | --- |
| Frontend | Backend only |
| Backend | All ML services, agentic-ai, Keycloak |
| Agentic-ai | S1, S2, S3, S4, optimisation; backend `/internal/agent/*` |
| S3 anomaly | S1 `expected-consumption` |
| S4 digital twin | S2 `comfort/evaluate`; BOPTEST |
| Optimisation | S4 `scenarios:batch`; S2 `comfort/constraints` |
| S1, S2, data-ingestion | Nobody (leaf services) |

The graph has no cycles, so modules can start and be tested bottom-up: ingestion → S1/S2 → S3/S4 → optimisation → S5.

---

## 2. Component-level architecture

| Component | Container | Owns (DB schema) | Main responsibilities | Key dependencies |
| --- | --- | --- | --- | --- |
| Frontend | `frontend` | — | UI, OIDC login, live updates | Backend API |
| Backend | `backend` | `core` (write), `agent`, `exp`, `ops`, `iam`, `audit`, `ctx` | API gateway/BFF, dataset registry, telemetry queries, orchestration, approvals, action service, experiments, jobs, SSE | All services via generated clients |
| Data ingestion | `data-ingestion` | `ts`, `core` (topology via backend API) | Run dataset adapters, unit/time normalisation, quality flags, capability manifest | Dataset files |
| S1 Forecasting | `forecasting` | `ml` (forecast rows, model registry) | Feature pipelines, LR/RF/XGBoost/LSTM/GRU/CNN-LSTM/Transformer models, context ablation, forecasts with intervals, expected consumption | Reads `ts`, `core` |
| S2 Occupancy & comfort | `occupancy-comfort` | `occ` | Zone occupancy prediction, PMV/PPD, comfort classes and scores, occupancy-dependent comfort constraints | Reads `ts`, `core` |
| S3 Anomaly detection | `anomaly-detection` | `anom` | Thresholding, Isolation Forest, One-Class SVM, autoencoders; context-aware scoring; numeric explanations; waste cases | S1 expected consumption |
| S4 Digital twin | `digital-twin` | `twin` | Building state, simulation backends, what-if scenarios, validity envelope, calibration and validation | S2 comfort; BOPTEST |
| Optimisation | `optimization` | `opt` | J = αE + βC + γD solvers: differential evolution / GA, PSO, MILP (SciPy with HiGHS); DQN and PPO as an offline study (`optimization.rl`); weight sweeps | S4 batch scenarios; S2 constraints |
| S5 Agentic AI | `agentic-ai` | `agent_graph` (LangGraph checkpoints) | Decision graph, specialist agents, policies (rule-based, optimisation-only, agentic), experiment runner, evaluation | S1–S4, optimisation, backend, Claude API |
| ML worker | `ml-worker` | `ops.job` (claims) | Runs async jobs (training, backtests, batch simulation) using the same service images | Same as the job's service |

**Module boundary rules**

1. A module's internals (model classes, feature code, tables) are private. Other modules see only its API and its events.
2. Shared code in `ml-services/common` contains **only** infrastructure (auth, logging, canonical data access, job runner, generated contract models). It never contains module logic.
3. Every service exposes the same **service envelope**: `GET /health`, `GET /ready`, `GET /v1/info` (version, contract version, loaded models, required capabilities), `GET /metrics`.
4. Every model-backed module exposes the same **model lifecycle** endpoints: `POST /v1/models/train` (async job), `GET /v1/models`, `POST /v1/models/{id}/activate`, `POST /v1/evaluate` (async job). See [API contracts §2](API_CONTRACTS.md#2-shared-endpoints-every-service).

---

## 3. Frontend architecture

**Stack:** React 18 + TypeScript (strict), Vite, React Router, TanStack Query (server state), Zustand (UI state), MUI component library, Apache ECharts for time series, `oidc-client-ts` for login (authorization code + PKCE), API types generated from the backend OpenAPI with `openapi-typescript` + `openapi-fetch`.

**Structure (feature-sliced).** *As built: features `buildings`, `forecasting`, `comfort`, `anomalies`, `twin`, `agent`; see [dashboard plan](../frontend/DASHBOARD_PLAN.md). `datasets`, `models` and `admin` are not built.*

```text
frontend/src/
  app/            providers, router, auth guard, query client, theme
  pages/          route-level composition only
  features/
    overview/     building KPIs, live energy vs forecast, active alerts
    datasets/     upload, adapter + mapping editor, capability report, ingestion jobs
    forecasting/  horizon charts, context-ablation comparison, model metrics
    occupancy/    zone occupancy forecast, PMV/PPD heatmap, comfort scores
    anomalies/    event list, explanation panel, waste cost
    twin/         building state view, scenario builder, scenario comparison
    agent/        decision-cycle timeline, reasoning trace, approvals queue, autonomy settings
    experiments/  rule-based vs optimisation vs agentic table, weight-sweep curves
    models/       model registry, training jobs, activation
    admin/        users, roles, audit log
  shared/
    api/          generated client, query keys, error mapping (RFC 9457)
    auth/         OIDC client, role hooks
    ui/           charts, tables, layout, status chips
    lib/          units, time zones, formatting
```

**Rules**

- Pages call **only** the backend. No direct calls to Python services or Keycloak beyond login.
- All server data goes through TanStack Query hooks per feature (`useForecast`, `useScenario`, …); caching and refetch policies are per query key.
- **Live updates** use Server-Sent Events from `/api/v1/events/stream`. SSE cannot send headers, so the client first gets a 60-second single-use ticket from `POST /api/v1/events/ticket`. Events invalidate the matching query keys.
- **Role-based UI**: routes and actions are hidden by role (VIEWER, RESEARCHER, OPERATOR, ADMIN); the backend still enforces every rule.
- Units and time zones are formatted in `shared/lib`; the API always returns SI units and UTC.
- Long-running actions (training, experiments) show job progress from `GET /api/v1/jobs/{id}` plus SSE job events.

---

## 4. Spring Boot backend architecture

**Stack:** Java 21, Spring Boot 4.1, Spring Web MVC (REST), Spring Security (OAuth2 resource server), Spring JDBC (`JdbcClient`), Flyway, Spring Modulith (module boundaries and verification), Resilience4j, Micrometer + Prometheus, Testcontainers. *As built in step 2: plain JDBC instead of JPA, because Flyway SQL owns the schema and queries stay explicit; the contract files, not springdoc, document the API.* HTTP clients to Python services are generated from `contracts/openapi` with openapi-generator (Spring `RestClient`).

**Style:** a modular monolith with hexagonal layering inside each module.

```text
backend/src/main/java/ai/buildingmind/
  shared/           error handling (RFC 9457), correlation id, paging, time/units
  security/         resource server config, role mapping, method security
  building/         buildings, zones, equipment, points (canonical topology)
  dataset/          dataset registry, uploads, mappings, capability manifests, ingestion jobs
  telemetry/        observation queries, aggregation, downsampling for charts
  forecasting/      facade over S1: request, cache, persist forecasts shown in UI
  occupancy/        facade over S2: occupancy, comfort forecast, zone score
  remote/           shared HTTP client for the Python services: service token, timeouts, error mapping
  anomaly/          facade over S3: detect, list, read, acknowledge or resolve
  twin/             facade over S4: scenarios requested from the UI
  optimization/     facade over the optimisation service
  agent/            cycles started by anomaly events (built); decision cycles, recommendations, approvals, autonomy policy, action service
  experiment/       experiment designs, runs, metrics (S5 comparison table)
  job/              job table, status API, scheduler (decision-cycle cadence, retraining)
  event/            transactional outbox, relay (LISTEN/NOTIFY), SSE broadcaster and tickets
  audit/            append-only audit log
  context/          tariffs, carbon intensity, holidays
```

Each module keeps its controllers, use-case services, records and JDBC repositories package-private; only types in the module's root package that are meant for other modules are public (for example `JobService`, `AuditService`, `CurrentUser`). Modules talk to each other through application services or domain events, never through another module's repositories; Spring Modulith tests enforce this.

**Key backend responsibilities**

| Concern | Design |
| --- | --- |
| Orchestration | The backend triggers decision cycles (schedule, anomaly event, or user) by calling `POST /v1/cycles` on agentic-ai, and stores the returned trace. |
| Action service | The only code path that changes a setpoint. Validates the action against the **safety policy** (action catalogue, Tmin–Tmax, rate limits, max concurrent actions, kill switch), checks autonomy mode, records approval, then applies it through an `ActuationPort`: `SimulationActuator` (twin or BOPTEST) in this project, `BmsActuator` reserved for a live building. |
| Resilience | Resilience4j per downstream service: timeouts (2 s for predictions, 30 s for scenarios), retries only for idempotent calls or calls with `Idempotency-Key`, circuit breakers, bulkheads. A failed module returns a degraded response (`"status":"degraded"`) instead of failing the page. |
| Persistence | Spring JDBC (`JdbcClient`) with explicit SQL. Flyway runs all migrations on startup as the schema owner (`bm_owner`); the application connects as the least-privilege `bm_backend` role. Migrations live in `infrastructure/database/migrations` and are copied into the jar at build time. |
| Jobs | `ops.job` table used as a queue (`SELECT … FOR UPDATE SKIP LOCKED`); Python workers claim jobs of their type. |
| Events | Domain events are written to `ops.outbox` in the same transaction; a relay publishes them via PostgreSQL `LISTEN/NOTIFY` to the SSE broadcaster and to agentic-ai triggers. As built: `event.OutboxRelay`, `event.EventStreams` and `agent.AnomalyCycleTrigger` (off until `BM_AGENT_URL` is set); one backend instance is assumed. |
| Observability | Correlation id (W3C `traceparent`) on every request and log line; Micrometer metrics; Actuator health groups per downstream service. |

---

## 5. Python ML service architecture

All Python services share one template and one library, so each module only writes its science.

**Stack:** Python 3.12, FastAPI + Uvicorn, Pydantic v2 (models generated from `contracts/` with `datamodel-code-generator`), pandas / NumPy, scikit-learn, XGBoost, PyTorch (CPU builds on laptops), SciPy (with the HiGHS MILP solver), pythermalcomfort for PMV/PPD, SQLAlchemy Core + psycopg for database access, joblib / `torch.save` for artefacts, structlog, prometheus-client, pytest + schemathesis.

**Service template**

```text
ml-services/<module>/
  <package>/           one importable name per service (e.g. `ingestion`), so all
                       services can share one container in laptop mode
    main.py            FastAPI app from bm_common.service.create_app: envelope, auth, routers
    worker.py          job handlers for the shared worker (python -m <package>.worker)
    domain/            ports: e.g. Forecaster, Detector, SimulationBackend
    models/            algorithm plugins registered by name (sklearn, xgboost, torch)
    features/          feature builders working on canonical frames
    pipelines/         train, evaluate, backtest (run as jobs)
    inference/         model loading, caching, prediction services
    jobs/              job handlers for the shared worker
  tests/               unit tests, Testcontainers PostgreSQL tests (as the service's own
                       least-privilege login), contract tests
  pyproject.toml       Dockerfile lives in infrastructure/docker/
```

*As built in step 3:* responses are checked against `contracts/openapi` in the tests (JSON Schema validation with cross-file references) instead of through generated Pydantic models; generated models remain an option once a service has many endpoints.

**Shared library `ml-services/common` (`bm_common`)**

| Package | Purpose |
| --- | --- |
| `bm_common.canonical` | `CanonicalFrame` (time-indexed frame of points with units and quality), readers over `ts.observation`, resampling, split helpers using the shared split |
| `bm_common.capabilities` | Capability names, manifest reader, `require()` / `optional()` checks that return structured `assumptions` |
| `bm_common.registry` | Model registry client: register, activate, load by id with SHA-256 check |
| `bm_common.jobs` | Job worker: claim, background heartbeat, progress, result, retry, recovery of jobs whose worker died |
| `bm_common.auth` | JWT verification (Keycloak JWKS, cached), scope checks as FastAPI dependencies |
| `bm_common.http` | Outbound client with timeouts, retries (tenacity), `traceparent` propagation |
| `bm_common.metrics` | MAE, RMSE, MAPE, sMAPE, MASE, CV(RMSE), R², F1, precision/recall, comfort-violation hours |
| `bm_common.obs` | structlog setup, Prometheus metrics, request logging |

**Plugin model registry.** Algorithms implement a small interface per module (for S1: `fit(frame, config)`, `predict(context) -> ForecastResult`, `required_capabilities`, `feature_set`). They are registered by name (`xgboost`, `lstm`, …), so adding a model never changes the API. Trained models are rows in `ml.model` with metrics, the dataset and split they used, and an artefact path plus SHA-256 hash.

**Dataset-format independence (AD-4).** Services read only canonical frames. They ask for **point types** (`electric_power_total`, `zone_air_temperature`, `occupant_count`, …), never dataset column names. If a needed capability is missing, the service either returns `422 CAPABILITY_MISSING` or proceeds with a documented default and lists it in the response's `assumptions` (for example PMV with assumed humidity 50%).

**Laptop mode.** The same packages can run in one container (`ml-services-all`) that mounts every router under its module prefix, selected by `BM_MODULES=forecasting,occupancy,…`. Production runs one container per module. Torch is CPU-only by default; deep models are kept small (decision on compute).

**Data ingestion service.** Runs **adapters** chosen by the dataset's mapping file (`contracts/dataset-mappings/*.yaml`):

| Adapter | Handles |
| --- | --- |
| `wide_csv` | One timestamp column, one column per sensor (NEST prepared and raw files) |
| `per_entity_csv` | One file per room/zone (ROBOD) |
| `long_csv` | Rows of (timestamp, point, value) |
| `survey_rows` | Non-time-series records (ASHRAE DB II) into `occ.comfort_survey`, one JSON record per row with canonical field names |
| `scenario_runs` | One file per labelled run (LBNL FDD), read from the zip in place; each run becomes a Parquet file (canonical point types as columns, SI, UTC, 15 min) under `data/derived/<dataset>/runs/` registered in `core.dataset_run` — too large for `ts.observation` |
| `api_timeseries` | Pulled series (Open-Meteo, Electricity Maps exports) |

Reference data that is not a building time series (public holidays, the UNIGE typical-year carbon intensity, ElCom tariffs) is loaded into `ctx` by `python -m ingestion.context`.

Point types and their canonical units, aggregation and capability live in one registry (`bm_common.points`); a mapping may only use registered point types. Each mapping declares column → point type, unit, zone, timezone, resampling rule, quality flags (for example `occupancy_is_synthetic` → `quality=SYNTHETIC`), and the capability manifest. A new dataset format needs a new mapping, and only a new adapter if its *shape* is new. Example: [`contracts/dataset-mappings/nest-solace.yaml`](../../contracts/dataset-mappings/nest-solace.yaml).

---

## 6. Agentic AI architecture (S5)

<!-- generated from docs/diagrams/03-agentic-workflow.mmd - edit the .mmd file, not this block -->
```mermaid
%% BuildingMind - S5 agentic decision workflow - LangGraph state graph
flowchart TD
  START(["Trigger: schedule, anomaly event, or operator request"])
  OBS["OBSERVE - Digital Twin Agent: building state snapshot"]

  subgraph REASON["REASON - parallel specialist agents"]
    EA["Energy Agent - S1: forecast vs actual"]
    OA["Occupancy Agent - S2: predicted occupancy, comfort limits"]
    AA["Anomaly Agent - S3: active anomalies, waste alerts"]
  end

  TRIAGE{"Anything worth acting on? deviation, anomaly, low occupancy"}
  NOACT["Record no-action decision"]
  PLAN["PLAN - LLM planner: candidate actions from action catalogue, schema-validated"]
  SIM["SIMULATE - Digital Twin Agent: batch what-if per candidate + baseline"]
  COMF["VALIDATE COMFORT - PMV within 0.5 per zone, Tmin to Tmax hard limit"]
  FEAS{"Any feasible candidate?"}
  OPTN["OPTIMISE - Decision agent calls optimization over all zones: minimise J = aE + bC + gD"]
  DEC{"DECIDE - saving above threshold?"}
  EXPL["EXPLAIN - LLM writes rationale from tool evidence"]
  GUARD{"SAFETY GUARD - deterministic policy check"}
  MODE{"Autonomy mode"}
  WAIT["Interrupt: wait for operator approval"]
  ACT["RECOMMEND or ACT - backend action service"]
  EVAL["EVALUATE - after duration: predicted vs realised saving and comfort"]
  MEM["Store outcome, update agent memory"]
  FALLBACK["LLM unavailable: fall back to optimization-only policy"]
  END_(["End of cycle"])

  START --> OBS
  OBS --> EA
  OBS --> OA
  OBS --> AA
  EA --> TRIAGE
  OA --> TRIAGE
  AA --> TRIAGE
  TRIAGE -- "no" --> NOACT --> END_
  TRIAGE -- "yes" --> PLAN
  PLAN -- "LLM error or refusal" --> FALLBACK --> SIM
  PLAN --> SIM --> COMF --> FEAS
  FEAS -- "no: search without a starting point" --> OPTN
  FEAS -- "yes: as starting points" --> OPTN --> DEC
  DEC -- "no" --> NOACT
  DEC -- "yes" --> EXPL --> GUARD
  GUARD -- "blocked" --> NOACT
  GUARD -- "passed" --> MODE
  MODE -- "recommend only" --> WAIT
  WAIT -- "approved" --> ACT
  WAIT -- "rejected or expired" --> MEM
  MODE -- "auto within limits" --> ACT
  ACT --> EVAL --> MEM --> END_
```

Source: [`03-agentic-workflow.mmd`](../diagrams/03-agentic-workflow.mmd)

**Stack:** Python 3.12, FastAPI, LangGraph (state graph, checkpoints in PostgreSQL via its Postgres checkpointer), a language model, either Claude (official **Anthropic Python SDK**, `claude-opus-5-5`) or Gemini (Google's REST API, `gemini-3.8-flash`), both configurable, Pydantic for state and tool schemas.

**Graph state** (one Pydantic model, persisted at every step): `cycle_id`, `building_id`, `trigger`, `policy`, `autonomy_mode`, `weights`, `observation` (building state), `findings` (per agent), `candidates`, `simulations`, `feasible`, `optimisation`, `decision`, `recommendation`, `evaluation`, `trace[]`, `errors[]`, `llm_usage`.

**Agents → nodes**

| Agent (spec) | Node(s) | Calls | LLM? |
| --- | --- | --- | --- |
| Digital Twin Agent | `observe`, `simulate` | S4 `state`, `scenarios:batch` | No |
| Energy Agent | `reason.energy` | S1 `forecasts`, backend telemetry | No (deterministic findings) |
| Occupancy Agent | `reason.occupancy` | S2 `occupancy/predict`, `comfort/constraints` | No |
| Anomaly Agent | `reason.anomaly` | S3 `anomalies` | No |
| Decision/Optimisation Agent | `triage`, `plan`, `validate_comfort`, `optimise`, `decide`, `explain`, `guard`, `act`, `evaluate` | Optimisation `optimize`, backend `/internal/agent/*` | Yes in `plan` and `explain` only |

**Why this split.** The specialist agents produce structured findings with numbers; the LLM sees those findings and an **action catalogue** (`SET_SETPOINT`, `HVAC_REDUCE`, `HVAC_OFF`, `SCHEDULE_SHIFT`, `NO_ACTION`) with per-zone bounds, for the next hour's heating and cooling (a day's schedule is searched by the optimiser and `LIGHTING_OFF` is decided from measured occupancy, without the LLM), and returns candidate actions as **structured output** validated against a strict schema. The optimiser starts from these candidates, searches every zone of the catalogue and sets exact numbers (for a zone the LLM names, the LLM's action type and duration hold), the twin checks them, and a deterministic guard has the last word. A cheap `triage` node skips the LLM when nothing deviates, which keeps cost and response time down.

**Policies (for the specification's main experiment).** `RuleBasedPolicy` (IF occupancy < 5 THEN reduce HVAC), `OptimisationPolicy` (optimiser only, no LLM), and `AgenticPolicy` (full graph) implement one `Policy` interface. The experiment runner (`agentic-ai/evaluation`) replays the same test periods and scenarios through each policy in the twin or BOPTEST and writes the comparison metrics (energy, savings %, comfort violations, peak demand, unnecessary actions, decision accuracy, response time) to `exp.*`.

**Human in the loop.** In `RECOMMEND` mode the graph pauses at `act` with a LangGraph interrupt; the backend stores the recommendation and resumes the same thread when an OPERATOR approves or rejects it. `AUTO_WITHIN_LIMITS` skips the pause but still passes the guard.

**Language model usage** (Claude or Gemini; same prompts, schemas and checks)

| Setting | Value |
| --- | --- |
| Provider | `BM_LLM_PROVIDER`: `claude` or `gemini`; empty takes the one whose key is set, Claude if both are |
| Access | Claude: `anthropic` (official Python SDK). Gemini: Interactions API over `httpx`, `store: false`. Called from LangGraph nodes; no third-party LLM wrappers |
| Model | `claude-opus-5-5` or `gemini-3.8-flash`; other ones with `BM_LLM_MODEL` |
| Thinking / effort | Claude: adaptive thinking; effort (Gemini: thinking level) `medium` for `plan`, `low` for `explain` |
| Output | Structured outputs with strict schemas; validated again with Pydantic before use |
| Refusals and limits | Claude: `stop_reason` checked, server-side fallback enabled. Gemini: `status` checked; waits and repeats at a per-minute limit or overload, not at the daily limit. On failure the cycle falls back to `OptimisationPolicy` and records why |
| Caching | Claude: prompt caching on the stable system prompt and action catalogue |
| Cost guard | Max LLM calls and tokens per cycle; usage stored in `agent.decision_step` |
| Key handling | `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` only in the agentic-ai containers, from a secret |
| Prompt injection | Tool outputs are passed as data blocks, never as instructions; the LLM cannot call write endpoints — only `act` (deterministic) can, after the guard |

**Evaluation and memory.** After an action's duration, `evaluate` asks S4 (or BOPTEST) for the realised outcome, computes realised vs predicted saving and comfort, and marks unnecessary actions. Outcome statistics per action type and zone are stored and fed back to `plan` as context in later cycles.

**As built** (rules, limits and results: [`S5_AGENTIC_AI.md`](../research/S5_AGENTIC_AI.md)). `agentic-ai/agentic`: `agents/specialists.py` (findings), `workflows/cycle.py` (the graph), `workflows/runner.py` (starts, pauses, resumes; a poller picks up cycles whose process died), `tools/` (services, language model), `evaluation/experiment.py`. The three policies are three paths through one graph. The backend's `agent` module holds the policy, recommendations, approvals and the action service. It decides from the *stored* recommendation and asks S4 for the scenario behind it, so an agent cannot get other values applied than the ones that were simulated. Only the actuator `SIMULATION` exists. BOPTEST is not connected. Without a usable language model a comparison that includes `AGENTIC` is refused (`MODEL_NOT_READY`), and a single `AGENTIC` cycle is decided by the optimiser and marked with a `fallback_reason`; the other two policies need no language model.

---

## 7. Digital twin architecture (S4)

```mermaid
flowchart LR
  subgraph TWIN["digital-twin service"]
    TOPO["Building model - topology from core schema"]
    SYNC["State synchroniser - latest observations, freshness"]
    STATE["BuildingState"]
    SCN["Scenario engine - action timeline, horizon, KPIs"]
    PORT{{"SimulationBackend port"}}
    DD["DataDrivenBackend - per-zone RC thermal model + HVAC power model + ML residual"]
    BT["BoptestBackend - REST adapter"]
    EP["EnergyPlusBackend - future"]
    VAL["Validity checker - training envelope"]
    CAL["Calibration and validation pipelines"]
  end
  OC["S2 comfort evaluate"]
  TOPO --> STATE
  SYNC --> STATE
  STATE --> SCN
  SCN --> PORT
  PORT --> DD
  PORT --> BT
  PORT --> EP
  SCN --> VAL
  SCN -- "zone conditions" --> OC
  CAL --> DD
```

| Part | Design |
| --- | --- |
| Building model | Built from the canonical topology: zones, HVAC equipment, controllable points (setpoints, valves), sensors, weather. |
| State | `BuildingState` = latest value and timestamp per zone (temperature, setpoint, occupancy and its source, HVAC power, humidity if available), weather, data freshness. |
| Simulation backends | **DataDriven** (default): per zone, a grey-box RC model of temperature response to HVAC power, outdoor temperature and solar gain, plus a learned HVAC power model and an ML residual correction; trained on the shared train split. **BOPTEST**: wraps the BOPTEST REST API for closed-loop ground truth. **EnergyPlus**: reserved for the advanced phase (spec lists EnergyPlus/OpenStudio/Modelica). |
| Scenario engine | Applies an action timeline (setpoint change, HVAC reduction for N minutes, schedule shift) over a horizon at 15-min steps; returns energy, peak power, per-zone temperature trajectory, PMV/PPD via S2, comfort-violation zone-hours, cost (tariffs) and CO2 (carbon intensity), each versus a baseline run. |
| Model pairing | A scenario names a **pairing** (`twin.model_pairing`, migrations V10 and V11): one frozen thermal model (milestone 1) and one controller/power model fitted against it (milestones 2/2.1). Pairings are checked (same building, controller fitted on that thermal model, artefact hashes, both models test-scored before activation; controller protocol approved: `m2` or `m2.1`, never `m2.2` or an unknown one), composed (supported zones and actions, energy availability, training-split envelope) and activated explicitly, at most one ACTIVE per building. Controller protocols are enforced in two layers. The application (`APPROVED_CONTROL_PROTOCOLS` in `twin/pairing.py`) refuses `m2.2` and unknown protocols at creation, composition, validation and activation. The database (V11) restricts ACTIVE pairings to `m2` and `m2.1` (constraint `model_pairing_active_protocol_ck` and trigger `twin.check_model_pairing`) and requires a pairing's protocol to equal its control model's stored protocol (missing or null = `m2`); DRAFT `m2.2` pairings are permitted at the database level and refused only by the application. The database compares against the control model row as stored, so it does not detect a model row whose protocol was relabelled. The application and database allow-lists change together, through a reviewed new migration. Nothing resolves a model from the newest row or from `ml.model`'s ACTIVE flag. Managed by CLI in milestone 3; HTTP endpoints follow in milestone 4. |
| Validity | Each twin model stores its **training envelope** (setpoint ranges, outdoor conditions); each pairing stores a training-split envelope (1st/99th percentiles per zone and heating/cooling mode). Scenarios outside it are flagged `in_distribution=false`; the agent's guard rejects those by default (spec review issue 4). |
| Batch mode | `scenarios:batch` evaluates many candidates against one cached baseline, vectorised, for the optimiser. |
| Validation | Energy, temperature and HVAC-load prediction error on the test year; scenario accuracy measured against BOPTEST for the same interventions. Results stored in `twin.twin_model.validation_metrics`. |

---

## 8. Database architecture

<!-- generated from docs/diagrams/04-database-er.mmd - edit the .mmd file, not this block -->
```mermaid
%% BuildingMind - database ER diagram (main entities; schema prefix in entity name)
erDiagram
  CORE_BUILDING ||--o{ CORE_ZONE : contains
  CORE_BUILDING ||--o{ CORE_EQUIPMENT : has
  CORE_ZONE ||--o{ CORE_EQUIPMENT : serves
  CORE_BUILDING ||--o{ CORE_POINT : has
  CORE_ZONE ||--o{ CORE_POINT : located_in
  CORE_EQUIPMENT ||--o{ CORE_POINT : measures
  CORE_DATASET ||--o{ CORE_DATASET_CAPABILITY : declares
  CORE_DATASET ||--o{ CORE_DATASET_MAPPING : uses
  CORE_DATASET ||--o{ CORE_POINT : defines
  CORE_POINT ||--o{ TS_OBSERVATION : records
  CORE_BUILDING ||--o{ CTX_TARIFF : priced_by

  ML_MODEL ||--o{ ML_TRAINING_RUN : trained_by
  CORE_DATASET ||--o{ ML_TRAINING_RUN : trains
  ML_MODEL ||--o{ ML_FORECAST : produces
  CORE_ZONE ||--o{ OCC_PREDICTION : predicted_for
  CORE_ZONE ||--o{ OCC_COMFORT_ASSESSMENT : assessed_for
  ML_MODEL ||--o{ ANOM_EVENT : detected_by
  CORE_ZONE ||--o{ ANOM_EVENT : occurs_in

  CORE_BUILDING ||--o{ TWIN_MODEL : simulated_by
  TWIN_MODEL ||--o{ TWIN_SCENARIO : runs
  TWIN_MODEL ||--o{ TWIN_MODEL_PAIRING : thermal_model_of
  ML_MODEL ||--o{ TWIN_MODEL_PAIRING : control_model_of
  TWIN_MODEL_PAIRING ||--o{ TWIN_SCENARIO : used_by
  TWIN_SCENARIO ||--o{ TWIN_SCENARIO_ACTION : applies
  TWIN_SCENARIO ||--|| TWIN_SCENARIO_RESULT : yields

  CORE_BUILDING ||--o{ AGENT_DECISION_CYCLE : decides_for
  AGENT_DECISION_CYCLE ||--o{ AGENT_DECISION_STEP : traces
  AGENT_DECISION_CYCLE ||--o{ AGENT_RECOMMENDATION : proposes
  AGENT_RECOMMENDATION ||--o| AGENT_APPROVAL : reviewed_by
  AGENT_RECOMMENDATION ||--o| AGENT_ACTION : executed_as
  AGENT_ACTION ||--o| AGENT_ACTION_OUTCOME : measured_by
  TWIN_SCENARIO ||--o{ AGENT_RECOMMENDATION : evidence_for
  ANOM_EVENT }o--o{ AGENT_DECISION_CYCLE : triggers

  EXP_EXPERIMENT ||--o{ EXP_RUN : contains
  EXP_RUN ||--o{ EXP_METRIC : reports
  EXP_RUN ||--o{ AGENT_DECISION_CYCLE : generates

  IAM_USER ||--o{ AGENT_APPROVAL : gives
  IAM_USER ||--o{ AUDIT_LOG : acts_in
  OPS_JOB ||--o| ML_TRAINING_RUN : executes

  CORE_BUILDING {
    uuid id PK
    text name
    text timezone
    text climate_zone
    jsonb metadata
  }
  CORE_ZONE {
    uuid id PK
    uuid building_id FK
    text code
    text zone_type
    float8 floor_area_m2
  }
  CORE_EQUIPMENT {
    uuid id PK
    uuid building_id FK
    uuid zone_id FK
    text equipment_type
  }
  CORE_POINT {
    bigint id PK
    text building_id FK
    text zone_id FK
    text equipment_id FK
    text dataset_id FK
    text point_type
    text unit
    text kind
  }
  CORE_DATASET {
    uuid id PK
    text name
    text source_uri
    text license
    text version
    text status
  }
  CORE_DATASET_MAPPING {
    uuid id PK
    uuid dataset_id FK
    text adapter
    jsonb mapping
    text checksum
  }
  CORE_DATASET_CAPABILITY {
    uuid dataset_id FK
    text capability
    text status
    text note
  }
  TS_OBSERVATION {
    bigint point_id FK
    timestamptz ts
    float8 value
    smallint quality
  }
  CTX_TARIFF {
    uuid id PK
    uuid building_id FK
    date valid_from
    date valid_to
    float8 price_per_kwh
    text currency
  }
  ML_MODEL {
    uuid id PK
    text module
    text name
    text version
    text algorithm
    text status
    jsonb metrics
    text artefact_uri
    text artefact_sha256
  }
  ML_TRAINING_RUN {
    uuid id PK
    uuid model_id FK
    uuid dataset_id FK
    uuid job_id FK
    jsonb config
    jsonb metrics
  }
  ML_FORECAST {
    uuid model_id FK
    uuid building_id FK
    uuid zone_id FK
    timestamptz issued_at
    timestamptz target_ts
    int horizon_min
    float8 value
    float8 lower
    float8 upper
  }
  OCC_PREDICTION {
    uuid id PK
    uuid zone_id FK
    timestamptz target_ts
    float8 count
    float8 presence_prob
    text source
  }
  OCC_COMFORT_ASSESSMENT {
    uuid id PK
    uuid zone_id FK
    timestamptz ts
    float8 pmv
    float8 ppd
    float8 comfort_score
    jsonb assumptions
  }
  ANOM_EVENT {
    uuid id PK
    uuid zone_id FK
    uuid model_id FK
    text anomaly_type
    text severity
    timestamptz started_at
    timestamptz ended_at
    float8 observed_kw
    float8 expected_kw
    float8 deviation_pct
    jsonb explanation
  }
  TWIN_MODEL {
    uuid id PK
    uuid building_id FK
    text backend
    text version
    jsonb validation_metrics
    jsonb training_envelope
  }
  TWIN_MODEL_PAIRING {
    uuid id PK
    text building_id FK
    uuid thermal_model_id FK
    uuid control_model_id FK
    text status
    text protocol "ACTIVE only m2 or m2.1, equal to the control model (V11)"
    jsonb scope
    jsonb scenario_envelope
  }
  TWIN_SCENARIO {
    uuid id PK
    uuid twin_model_id FK
    uuid pairing_id FK
    jsonb request
    text inputs_sha256
    text engine_version
    timestamptz start_ts
    int horizon_min
    text requested_by
  }
  TWIN_SCENARIO_ACTION {
    uuid id PK
    uuid scenario_id FK
    uuid zone_id FK
    text action_type
    float8 value
    int duration_min
  }
  TWIN_SCENARIO_RESULT {
    uuid scenario_id FK
    float8 energy_kwh
    float8 peak_kw
    float8 comfort_violation_zone_h
    float8 cost
    boolean in_distribution
    text trajectory_uri
    text energy_basis
    jsonb stored_heat
  }
  AGENT_DECISION_CYCLE {
    uuid id PK
    uuid building_id FK
    uuid experiment_run_id FK
    text trigger
    text policy
    text status
    timestamptz started_at
    int response_time_ms
  }
  AGENT_DECISION_STEP {
    uuid id PK
    uuid cycle_id FK
    text node
    jsonb input
    jsonb output
    int duration_ms
  }
  AGENT_RECOMMENDATION {
    uuid id PK
    uuid cycle_id FK
    uuid scenario_id FK
    jsonb action
    float8 expected_saving_pct
    text rationale
    text status
  }
  AGENT_APPROVAL {
    uuid id PK
    uuid recommendation_id FK
    uuid user_id FK
    text decision
    timestamptz decided_at
  }
  AGENT_ACTION {
    uuid id PK
    uuid recommendation_id FK
    text target
    timestamptz applied_at
    timestamptz reverted_at
  }
  AGENT_ACTION_OUTCOME {
    uuid action_id FK
    float8 realised_saving_pct
    float8 comfort_violation_zone_h
    boolean unnecessary
  }
  EXP_EXPERIMENT {
    uuid id PK
    text name
    jsonb design
  }
  EXP_RUN {
    uuid id PK
    uuid experiment_id FK
    text policy
    jsonb weights
    text environment
  }
  EXP_METRIC {
    uuid run_id FK
    text metric
    float8 value
  }
  OPS_JOB {
    uuid id PK
    text job_type
    text status
    jsonb payload
    jsonb result
    int attempts
  }
  IAM_USER {
    uuid id PK
    text subject
    text email
  }
  AUDIT_LOG {
    bigint id PK
    uuid user_id FK
    text actor_type
    text action
    jsonb detail
    timestamptz at
  }
```

Source: [`04-database-er.mmd`](../diagrams/04-database-er.mmd)

**PostgreSQL 16, one database `buildingmind`, schema per owner:**

| Schema | Owner (writes) | Readers | Contents |
| --- | --- | --- | --- |
| `core` | backend | all | building, zone, equipment, point, dataset, dataset_mapping, dataset_capability |
| `ts` | data-ingestion | all ML services, backend | `observation` (point_id, ts, dataset_id, value, quality), range-partitioned by month |
| `ctx` | backend | twin, optimisation, agent | tariffs, carbon intensity, holidays |
| `ml` | S1 (forecast tables); every module (own rows in `model`, `training_run`) | backend | model registry, training runs, forecasts (partitioned) |
| `occ` | S2 | backend | occupancy predictions, comfort assessments, comfort survey records (S4 uses S2's API; V10 revoked the twin's read access) |
| `anom` | S3 | backend, agent | anomaly events with explanations, detector runs |
| `twin` | S4 | backend, agent, optimisation | twin models, model pairings, scenarios (request, input hash), actions, results |
| `opt` | optimisation | backend, agent | optimisation runs and candidate sets |
| `agent` | backend | agentic-ai (read) | decision cycles, steps, recommendations, approvals, actions, outcomes, autonomy policy |
| `agent_graph` | agentic-ai | — | LangGraph checkpoints |
| `exp` | backend (stores the results of agentic-ai experiment jobs) | all | experiments, runs, metrics |
| `ops` | backend | workers | job queue, outbox |
| `iam`, `audit` | backend | — | user mirror of Keycloak subjects, append-only audit log |

**Conventions**

- UUID primary keys; `created_at` / `updated_at` in UTC; SI units in column names (`_kw`, `_kwh`, `_degc`).
- Time series: `ts.observation` primary key `(point_id, ts)` — each point belongs to one dataset, so the dataset is not repeated per row — BRIN index on `ts`, monthly partitions (2019-01 to 2027-12 plus a default partition). Large result trajectories (scenario time series) are stored as Parquet in the artefact volume and referenced by URI.
- `quality` codes: 0 measured, 1 gap-filled, 2 synthetic, 3 outlier-flagged, 4 out-of-range. Modules filter on quality, which is how synthetic NEST occupancy is kept out of prediction targets.
- **Least privilege:** each service connects with its own role: write on its schema, read on `core`, `ts`, `ctx`. `audit` grants INSERT only.
- **Migrations:** Flyway, versioned SQL in `infrastructure/database/migrations`, applied by the backend at startup; Python services never run DDL.
- **Optional:** the TimescaleDB extension can turn `ts.observation` and `ml.forecast` into hypertables without changing the contracts.

---

## 9. API communication architecture

<!-- generated from docs/diagrams/02-data-flow.mmd - edit the .mmd file, not this block -->
```mermaid
%% BuildingMind - data flow: ingestion, training, decision loop
flowchart TB
  subgraph SRC["1. Sources - any format"]
    S1["NEST CSV - wide, 15 min"]
    S2["ROBOD CSV - per room, 5 min"]
    S3["ASHRAE DB II - survey rows"]
    S4["LBNL FDD - per fault run, US units"]
    S5["Weather, tariffs, carbon, holidays"]
  end

  subgraph INGEST["2. Ingestion - adapter + mapping YAML"]
    DET["Detect format, load mapping"]
    MAP["Map columns to canonical points, convert units to SI, convert time to UTC"]
    QC["Quality checks: gaps, flatlines, outliers, synthetic flags"]
    CAP["Build capability manifest"]
  end

  subgraph CANON["3. Canonical store - PostgreSQL"]
    TOPO["core: building, zone, equipment, point, dataset"]
    OBS["ts: observation - point, time, value, quality"]
    MAN["core: dataset_capability"]
  end

  subgraph TRAIN["4. Offline training - async jobs"]
    FEAT["Feature pipelines - shared split"]
    TR["Train and evaluate S1, S2, S3 models, calibrate S4 twin"]
    REG["ml: model registry + artefacts"]
  end

  subgraph ONLINE["5. Decision loop - per cycle"]
    STATE["S4 builds building state"]
    PRED["S1 forecast, S2 occupancy and comfort, S3 anomalies"]
    AGENT["S5 agents: reason, plan, simulate, optimise, decide"]
    REC["Recommendation"]
    APPR{"Autonomy mode and approval"}
    APPLY["Action applied - simulation or BMS adapter"]
    EVAL["Outcome evaluated"]
  end

  DASH["Dashboard - React via backend REST and SSE"]

  S1 --> DET
  S2 --> DET
  S3 --> DET
  S4 --> DET
  S5 --> DET
  DET --> MAP --> QC --> CAP
  MAP --> TOPO
  QC --> OBS
  CAP --> MAN

  OBS --> FEAT
  MAN --> FEAT
  FEAT --> TR --> REG

  OBS --> STATE
  REG --> PRED
  STATE --> PRED --> AGENT --> REC --> APPR
  APPR -- "approved or auto within limits" --> APPLY
  APPR -- "rejected" --> EVAL
  APPLY --> EVAL
  EVAL -- "outcome stored, feeds next cycle" --> OBS

  PRED --> DASH
  REC --> DASH
  EVAL --> DASH
```

Source: [`02-data-flow.mmd`](../diagrams/02-data-flow.mmd)

| Pattern | Used for | Mechanism |
| --- | --- | --- |
| Synchronous request/response | Predictions, comfort evaluation, small scenarios, state reads | REST/JSON over HTTP, OpenAPI 3.1, path-versioned `/v1` |
| Async job | Training, evaluation, backtests, batch simulation, experiments, ingestion | `POST` returns `202 Accepted` + `Location: /v1/jobs/{id}`; progress via polling or SSE |
| Domain events | Anomaly detected, forecast published, recommendation created, action applied, outcome evaluated | CloudEvents 1.0 envelope; transactional outbox in `ops.outbox`; relay via PostgreSQL `LISTEN/NOTIFY` |
| Push to browser | Live dashboards, approvals, job progress | Server-Sent Events from the backend |

**Cross-cutting rules**

- **Contracts:** `contracts/openapi/<service>.v1.yaml`, `contracts/events/*.schema.json`. Generated code: Java clients (backend), Pydantic models (all Python services), TypeScript types (frontend).
- **Versioning:** semantic versions per contract. Within `/v1` only additive changes (new optional fields, new endpoints). Breaking changes get `/v2`, served alongside `/v1` for one release. Every response carries `contract_version`.
- **Errors:** RFC 9457 `application/problem+json` with a stable `code`: `VALIDATION_FAILED`, `CAPABILITY_MISSING`, `MODEL_NOT_READY`, `OUT_OF_DISTRIBUTION`, `DEPENDENCY_UNAVAILABLE`, `CONFLICT`, `NOT_FOUND`, `UNAUTHORIZED`, `FORBIDDEN`.
- **Idempotency:** every `POST` that creates or triggers something accepts `Idempotency-Key`; duplicates return the first result.
- **Tracing:** W3C `traceparent` propagated from frontend through backend, agent and ML services; one trace per decision cycle.
- **Timeouts and degradation:** callers set explicit timeouts; on `DEPENDENCY_UNAVAILABLE` the caller degrades (for example the agent skips the anomaly finding and records it) instead of failing the cycle.
- **Independent development:** each contract has a mock server (Prism, from the OpenAPI file) and recorded examples, so S3 can be built against a mocked S1, S5 against mocked S1–S4, and the frontend against a mocked backend.
- **Contract tests:** schemathesis against every FastAPI service; generated-client compile checks in the backend build; a consumer test suite per caller in `tests/contract/`.

---

## 10. Authentication and security architecture

| Area | Design |
| --- | --- |
| Identity provider | Keycloak (realm `buildingmind`), its own database schema; local users in development, federation (LDAP/SSO) possible later. |
| User login | Authorization code flow with PKCE from the SPA; short-lived access tokens (5 min), refresh via silent renew; tokens kept in memory, not local storage. |
| Backend | Spring Security OAuth2 resource server: validates issuer, audience `buildingmind-api`, signature (JWKS), expiry. Realm roles map to authorities; `@PreAuthorize` on use cases. |
| Roles | `VIEWER` (read dashboards) · `RESEARCHER` (+ datasets, training, scenarios, experiments) · `OPERATOR` (+ approve/reject recommendations, autonomy mode per zone) · `ADMIN` (+ users, safety policy, kill switch). |
| Service-to-service | OAuth2 client credentials: each service has a Keycloak client and requests tokens with only the scopes it needs (`forecast:read`, `comfort:evaluate`, `twin:simulate`, `optimize:run`, `ml:train`, `agent:recommend`). Python services verify JWTs with `bm_common.auth`. As built: `infrastructure/scripts/create-service-clients.sh` creates one optional client scope per contract scope and the confidential clients (client credentials only, secrets in `.env`): `bm-backend` (`forecast:read`, `occupancy:read`, `comfort:evaluate`, `anomaly:read`, `anomaly:write`, `twin:read`, `twin:simulate`, `agent:run`), `bm-anomaly-detection` (`forecast:read`), `bm-agentic-ai` (`forecast:read`, `occupancy:read`, `comfort:evaluate`, `anomaly:read`, `twin:read`, `twin:simulate`, `optimize:run`, `agent:recommend`), `bm-optimization` (`comfort:evaluate`, `twin:read`, `twin:simulate`) and `bm-digital-twin` (`comfort:evaluate`). The backend gets tokens through Spring Security's OAuth2 client (`security.ServiceTokens`), Python callers through `bm_common.service_token`; tokens are cached until shortly before expiry and dropped after a 401 or 403. Service tokens carry no application role and no `buildingmind-api` audience, so they cannot call the backend's public API. The backend's `/internal/**` routes have a security chain of their own that accepts only a token with the scope `agent:recommend`, which only `bm-agentic-ai` may ask for (`security.InternalApiSecurity`). |
| Network | Only the proxy is published. Backend, agent and ML services sit on an internal Docker network; PostgreSQL on a separate data network. TLS terminates at the proxy; mTLS between services is an option for multi-host deployments. |
| Secrets | `.env` for local development (git-ignored, `.env.example` committed); Docker secrets in deployment. The Claude and Gemini API keys exist only in the agentic-ai containers. Database passwords per service role. |
| Data access | Per-service PostgreSQL roles with least privilege; `audit` table INSERT-only; occupancy stored as anonymous counts. |
| Input handling | Bean Validation and Pydantic on every request; upload limits (size, CSV/Parquet only); parsing in the ingestion worker, never in the backend; no unpickling of user-supplied files — model artefacts load only from the registry after a SHA-256 check. |
| Agent safety | Action catalogue whitelist; per-zone bounds (Tmin–Tmax); rate limit on actions per zone and hour; max concurrent actions; autonomy mode per zone; global kill switch; approvals by OPERATOR; every decision, approval and action in the audit log. The LLM has no write tools. |
| Web security | CORS limited to the frontend origin; bearer tokens, so no cookie CSRF surface; security headers (CSP, HSTS, X-Content-Type-Options) at the proxy; rate limits per user at the proxy. |
| Supply chain | Pinned dependencies (Maven, `uv`/pip lock, npm lock); image scanning (Trivy) and dependency audit in CI; non-root containers with read-only file systems where possible. |
| Audit | Who did what, when, from which trace: logins, dataset changes, model activation, approvals, applied actions, safety policy changes. |

---

## 11. Deployment architecture

<!-- generated from docs/diagrams/05-deployment.mmd - edit the .mmd file, not this block -->
```mermaid
%% BuildingMind - deployment architecture - Docker Compose, laptop and single host
flowchart TB
  USER["Browser"]

  subgraph HOST["Docker host"]
    subgraph EDGE_NET["network: edge"]
      PROXY["proxy - nginx, TLS :443"]
      FE["frontend - nginx static SPA"]
      KC["keycloak :8081"]
    end

    subgraph APP_NET["network: internal - not published"]
      BE["backend - Spring Boot :8080"]
      AGT["agentic-ai - FastAPI + LangGraph :8200"]
      subgraph MLS["ML services - one container each, or one combined container on laptops"]
        ING["data-ingestion :8100"]
        FC["forecasting :8101"]
        OC["occupancy-comfort :8102"]
        AD["anomaly-detection :8103"]
        DT["digital-twin :8104"]
        OPT["optimization :8105"]
        WRK["ml-worker - async jobs, same images"]
      end
      BOP["boptest - profile sim"]
    end

    subgraph DATA_NET["network: data"]
      PG[("postgres :5432")]
    end

    V1[("volume: pgdata")]
    V2[("volume: model-artifacts")]
    V3[("bind mount: ./data read-only")]
    V4[("volume: keycloak-data")]
  end

  ANTH["Claude or Gemini API - outbound HTTPS"]

  USER --> PROXY
  PROXY -- "/" --> FE
  PROXY -- "/api, /events" --> BE
  PROXY -- "/auth" --> KC

  BE --> AGT
  BE --> ING
  BE --> FC
  BE --> OC
  BE --> AD
  BE --> DT
  BE --> OPT
  AGT --> FC
  AGT --> OC
  AGT --> AD
  AGT --> DT
  AGT --> OPT
  AGT --> BE
  DT -.-> BOP
  AGT -- "API key from secret" --> ANTH

  BE --> PG
  AGT --> PG
  ING --> PG
  FC --> PG
  OC --> PG
  AD --> PG
  DT --> PG
  OPT --> PG
  WRK --> PG
  KC --> PG

  PG --- V1
  FC --- V2
  OC --- V2
  AD --- V2
  DT --- V2
  WRK --- V2
  ING --- V3
  WRK --- V3
  KC --- V4
```

Source: [`05-deployment.mmd`](../diagrams/05-deployment.mmd)

| Profile (`docker compose --profile …`) | Services | Use |
| --- | --- | --- |
| `core` | postgres, keycloak, backend, frontend, proxy | UI and API |
| `ml` | data-ingestion, forecasting, occupancy-comfort, anomaly-detection, digital-twin, optimization, ml-worker | Modelling |
| `ml-lite` | one `ml-services-all` container + ml-worker | Laptops |
| `agent` | agentic-ai | S5 |
| `sim` | boptest | Twin validation and the S5 comparison |
| `obs` | prometheus, grafana | Monitoring (optional) |

Volumes: `pgdata`, `model-artifacts`, `keycloak-data`; `./data` is bind-mounted **read-only** into ingestion and workers. Each image is multi-stage, runs as a non-root user and exposes `/health` for compose health checks; services start in dependency order (postgres → keycloak → backend → ML → agent).

---

## 12. Repository layout

```text
BuildingMind/
├── frontend/                   React + TypeScript SPA
├── backend/                    Spring Boot modular monolith
├── ml-services/
│   ├── common/                 bm_common shared library (infrastructure only)
│   ├── data-ingestion/         dataset adapters (added: ingestion is its own service)
│   ├── forecasting/            S1
│   ├── occupancy-comfort/      S2
│   ├── anomaly-detection/      S3
│   ├── digital-twin/           S4
│   └── optimization/           SciPy / HiGHS solvers
├── agentic-ai/                 S5: agents/, workflows/, tools/, evaluation/
├── contracts/                  (added) single source of truth for APIs
│   ├── openapi/                one file per service, versioned
│   ├── events/                 CloudEvents data schemas
│   └── dataset-mappings/       adapter mappings + capability manifests
├── infrastructure/
│   ├── docker/                 Dockerfiles, proxy config, Keycloak realm export
│   └── database/migrations/    Flyway SQL
├── data/external/              downloaded datasets (read-only, not in git)
├── docs/                       architecture/, diagrams/, research/
├── tests/                      contract/, integration/, e2e/
├── docker-compose.yml
├── CLAUDE.md
├── PROJECT_STATUS.md
└── README.md
```

Three additions to the requested tree: `contracts/` (AD-3), `ml-services/data-ingestion/` (AD-4), and `infrastructure/database/migrations/` (AD-5).

---

## 13. Build order

1. `contracts/` v1 for all services, with mock servers.
2. Database migrations + backend `building`, `dataset`, `telemetry`, `job`, `security`.
3. Data ingestion with NEST, ROBOD, ASHRAE, LBNL mappings.
4. S1 and S2 (leaf services), then S3 and S4, then optimisation.
5. S5 graph with the three policies; experiment runner.
6. Frontend features in the same order; BOPTEST profile last.

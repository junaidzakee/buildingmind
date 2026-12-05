# BuildingMind

An agentic AI system for autonomous energy optimisation in smart buildings. Five research modules work together:

| Module | What it does | Service |
| --- | --- | --- |
| S1 | Energy consumption forecasting (15 min to 24 h) | `ml-services/forecasting` |
| S2 | Occupancy and thermal comfort prediction (PMV/PPD) | `ml-services/occupancy-comfort` |
| S3 | Context-aware, explainable anomaly and waste detection | `ml-services/anomaly-detection` |
| S4 | Data-driven digital twin and what-if simulation | `ml-services/digital-twin` |
| S5 | Agentic AI (LangGraph) and optimisation (SciPy, PuLP) | `agentic-ai`, `ml-services/optimization` |

**Status:** architecture designed, implementation not started. See [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Documentation

- [System architecture](docs/architecture/ARCHITECTURE.md) — decisions, components, frontend, backend, ML services, agent, twin, database, communication, security, deployment
- [Module API contracts](docs/architecture/API_CONTRACTS.md) — endpoints, payloads, events, dataset adapter contract
- [Diagrams](docs/diagrams/) — Mermaid sources
- [External datasets](data/external/README.md) — sources, versions, licences, checksums

## Stack

React + TypeScript · Java 21 + Spring Boot 3 · Python 3.12 + FastAPI · scikit-learn, XGBoost, PyTorch · LangGraph + Claude API · SciPy, PuLP · PostgreSQL 16 · Keycloak · Docker Compose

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

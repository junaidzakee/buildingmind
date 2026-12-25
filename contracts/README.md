# Contracts

The single source of truth for how BuildingMind modules talk to each other (AD-3). Change a contract before changing code that depends on it.

| Folder | Contents |
| --- | --- |
| `openapi/` | OpenAPI 3.1, one file per service, plus `common.v1.yaml` (shared schemas, errors, security, service endpoints) |
| `events/` | CloudEvents envelope and one JSON Schema per event type |
| `dataset-mappings/` | `dataset-mapping.schema.json` and one mapping per dataset |
| `mocks/` | Prism mock servers for every service |
| `test-fixtures/` | Shared test cases for definitions that several modules implement |
| `scripts/` | Contract validation |

| Service | Contract | Port |
| --- | --- | --- |
| Data ingestion | `openapi/data-ingestion.v1.yaml` | 8100 |
| S1 Forecasting | `openapi/forecasting.v1.yaml` | 8101 |
| S2 Occupancy and comfort | `openapi/occupancy-comfort.v1.yaml` | 8102 |
| S3 Anomaly detection | `openapi/anomaly-detection.v1.yaml` | 8103 |
| S4 Digital twin | `openapi/digital-twin.v1.yaml` | 8104 |
| Optimisation | `openapi/optimization.v1.yaml` | 8105 |
| S5 Agentic AI | `openapi/agentic-ai.v1.yaml` | 8200 |
| Backend, public (frontend) | `openapi/backend.v1.yaml` | 8080, `/api/v1` |
| Backend, internal (agent only) | `openapi/backend-internal.v1.yaml` | 8080, `/internal` |

## Rules

- Within `/v1`, only additive changes: new optional fields, new endpoints, new enum values where the schema says values may be added. Anything else is `/v2`, served alongside `/v1`.
- Bump `info.version` on every change (minor for additions, patch for documentation).
- Every request and response body that has an example must validate; the script enforces it.
- Generated code (Pydantic, Java, TypeScript) comes from these files and is never edited by hand.
- In YAML, quote values such as `'ON'`, `'OFF'`, `'YES'`, `'NO'` and timestamps; unquoted they become booleans or dates.

## What "occupied" means

**Occupied means anyone was present at any time during the 15-minute step.** For one zone and one step:

1. If a count exists at that step, it decides: occupied is count > 0.
2. Otherwise presence fills the gap: occupied is presence > 0. A presence of 0.33 (5 of 15 minutes) is occupied.
3. Otherwise occupancy is **unknown**. Unknown is not empty.

Synthetic occupancy (quality 2, `occupancy_synthetic`) is never measured occupancy and never makes a step occupied or empty.

`test-fixtures/occupied.v1.json` holds the shared cases. How the modules stand today:

| Module | Behaviour |
| --- | --- |
| S2 occupancy and comfort | Follows the definition (`features.occupied`), tested on every case. |
| S3 anomaly detection | Known difference: if a zone has any count in the window it reads, only the count is used, so a step without a count stays unknown even when presence is known. Otherwise it agrees. Both are tested. |
| S1 forecasting | Uses no occupied flag. Its input is presence as a **share of the step** (0 to 1; for a building, the highest share of its zones), plus the count where measured. Do not read it as occupied or not. |

## Validate

```bash
python -m pip install -r contracts/scripts/requirements.txt
```

```bash
python contracts/scripts/validate_contracts.py
```

## Run mock servers

```bash
docker compose -f contracts/mocks/docker-compose.mocks.yml up
```

Mocks listen on the service ports in the table above (backend internal on 8081 to avoid clashing with the public backend mock). They return the contract examples and reject requests that break the contract.

## Generate code (used from build step 2 on)

| Target | Tool |
| --- | --- |
| Python services | `datamodel-code-generator` → `app/contracts/` |
| Spring Boot clients | `openapi-generator` (`java`, library `restclient`) |
| Frontend | `openapi-typescript` from `backend.v1.yaml` |

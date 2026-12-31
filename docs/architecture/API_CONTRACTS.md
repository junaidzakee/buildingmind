# BuildingMind — Module API Contracts (v1)

Status: **Design v1.0** · Date: 2026-12-05 · Companion: [ARCHITECTURE.md](ARCHITECTURE.md)

These contracts are the **only** thing modules know about each other. This document explains them; the **source of truth is the machine-readable files** in [`contracts/`](../../contracts/README.md): one OpenAPI 3.1 file per service in `contracts/openapi/`, event schemas in `contracts/events/`, and the dataset-mapping schema in `contracts/dataset-mappings/`. Where this page and a file differ, the file wins. The files also define a few operations not listed here (for example `GET /v1/adapters`, `GET /v1/twin/scenarios/{id}`) and the backend's public API for the frontend (`backend.v1.yaml`). Generated Pydantic, Java and TypeScript types come from those files; nobody hand-writes a client.

Modules: **S1** forecasting · **S2** occupancy and comfort · **S3** anomaly detection · **S4** digital twin · **OPT** optimisation · **S5** agentic AI · **ING** data ingestion · **BE** backend.

---

## 1. How modules stay independent

| Mechanism | What it guarantees |
| --- | --- |
| **Contract-first** | A module's API is a reviewed file in `contracts/`. Internals (algorithms, features, tables) can change freely as long as the contract tests pass. |
| **Canonical vocabulary** | Requests use canonical ids (`building_id`, `zone_id`), canonical **point types** and **capabilities**, never dataset column names or another module's model ids. |
| **Provenance, not coupling** | Every result carries `provenance` (module, model id/version, dataset, generated_at). Consumers may log it but must not branch on another module's model id. |
| **Capability negotiation** | Each service lists `required_capabilities` in `GET /v1/info`. A request on data without them gets `422 CAPABILITY_MISSING`, or a result with an `assumptions` list when a documented default exists. |
| **Additive evolution** | Within `/v1`: new optional fields and endpoints only. Consumers ignore unknown fields. Breaking change → `/v2` alongside `/v1`. |
| **Mocks and contract tests** | Prism mock per contract for development; schemathesis on providers; consumer tests in `tests/contract/` per caller. |
| **Graceful degradation** | Every caller handles `DEPENDENCY_UNAVAILABLE` and `503` with a documented fallback (table in §10). |
| **Fixed call graph** | Only the calls in [ARCHITECTURE §1](ARCHITECTURE.md#1-high-level-architecture) are allowed; others fail contract review and are blocked by network policy. |

---

## 2. Shared endpoints (every service)

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness |
| GET | `/ready` | Readiness: database reachable, active model loaded |
| GET | `/v1/info` | Service name, version, `contract_version`, active models, `required_capabilities`, `optional_capabilities` |
| GET | `/metrics` | Prometheus metrics |
| GET | `/v1/jobs/{job_id}` | Job status (for services that accept async jobs) |

**Model lifecycle** (S1, S2, S3, S4):

| Method | Path | Body / result |
| --- | --- | --- |
| POST | `/v1/models/train` | `{ "dataset_id", "building_id", "algorithm", "config": {…}, "split": "default" }` → `202` + `Location: /v1/jobs/{id}` |
| GET | `/v1/models` | List with `id`, `algorithm`, `version`, `status` (`TRAINING`, `READY`, `ACTIVE`, `RETIRED`), `metrics`, `dataset_id` |
| POST | `/v1/models/{model_id}/activate` | Make this model serve requests for its building |
| POST | `/v1/evaluate` | `{ "model_ids": [...], "split": "test" }` → `202`; job result holds the metric table |

---

## 3. Common types

```json
{
  "TimeRange": { "start": "2022-07-01T00:00:00Z", "end": "2022-07-02T00:00:00Z" },

  "Series": {
    "point_type": "electric_power_total",
    "unit": "kW",
    "step_min": 15,
    "timestamps": ["2022-07-01T00:00:00Z", "2022-07-01T00:15:00Z"],
    "values": [0.57, 0.69],
    "quality": [0, 0]
  },

  "Provenance": {
    "module": "forecasting",
    "model_id": "6f1c…",
    "model_version": "xgboost-2026.12.1",
    "dataset_id": "nest-dfab-prepared",
    "generated_at": "2026-12-05T10:00:00Z",
    "contract_version": "1.0.0"
  },

  "Assumption": {
    "field": "relative_humidity",
    "value": 50,
    "unit": "%",
    "reason": "CAPABILITY indoor_humidity missing for dataset nest-dfab-prepared"
  },

  "Problem": {
    "type": "https://buildingmind.ai/problems/capability-missing",
    "title": "Required capability missing",
    "status": 422,
    "code": "CAPABILITY_MISSING",
    "detail": "occupancy_measured is required for context_set ENERGY_WEATHER_OCCUPANCY",
    "missing": ["occupancy_measured"],
    "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736"
  }
}
```

**Enumerations**

| Name | Values |
| --- | --- |
| `quality` | `0` measured · `1` gap-filled · `2` synthetic · `3` outlier-flagged · `4` out-of-range |
| `occupancy_source` | `MEASURED_COUNT` · `MEASURED_PRESENCE` · `PREDICTED` · `SYNTHETIC_SCHEDULE` |
| `capability` | `electric_power_total` · `electric_power_gross` · `hvac_power` · `heating_power` · `cooling_power` · `pv_power` · `lighting_power` · `zone_air_temperature` · `zone_setpoint` · `valve_position` · `indoor_humidity` · `co2` · `occupancy_measured` · `occupancy_presence` · `occupancy_synthetic` · `outdoor_temperature` · `outdoor_humidity` · `solar_irradiance` · `window_state` · `blind_position` · `comfort_votes` · `fault_labels` · `tariff` · `carbon_intensity` · `holidays` |
| `action_type` | `SET_SETPOINT` · `HVAC_REDUCE` · `HVAC_OFF` · `SCHEDULE_SHIFT` · `NO_ACTION` · `LIGHTING_OFF` |
| `anomaly_type` | `EMPTY_ROOM_LOAD` · `UNEXPECTED_CONSUMPTION` · `HVAC_INEFFICIENCY` · `SENSOR_FAULT` · `OTHER` |
| `severity` | `LOW` · `MEDIUM` · `HIGH` · `CRITICAL` |
| `autonomy_mode` | `OFF` · `RECOMMEND` · `AUTO_WITHIN_LIMITS` |
| `policy` | `RULE_BASED` · `OPTIMISATION` · `AGENTIC` |

**Occupied** means anyone was present at any time during the 15-minute step. A count at that step decides (count > 0); without one, presence decides (presence > 0, so 5 of 15 minutes is occupied); without either, occupancy is unknown, which is not the same as empty. Synthetic occupancy is never measured occupancy. The definition, each module's current behaviour (S3 has a known difference; S1 uses the share of the step, not a flag) and the shared test cases are in [`contracts/README.md`](../../contracts/README.md#what-occupied-means).

**Headers on every call:** `Authorization: Bearer <jwt>`, `traceparent`, `Idempotency-Key` (on creating `POST`s), `Accept: application/json`. Responses include `contract_version` in the body and `X-Contract-Version`.

---

## 4. S1 Forecasting — `forecasting:8101`

Consumers: **BE** (dashboards), **S5** Energy Agent, **S3** (expected consumption).

Callers authenticate with their own client-credentials token (scope `forecast:read` for forecasts and expected consumption, `ml:train` for training, evaluation and activation): the backend as Keycloak client `bm-backend` (facade `POST /api/v1/forecasts`, backend contract 1.1.0), S3 as `bm-anomaly-detection`. The backend never forwards the user's token.

### `POST /v1/forecasts`

Forecast a target at one or more horizons.

```json
{
  "building_id": "b-dfab",
  "zone_id": null,
  "target": "electric_power_gross",
  "issue_time": "2022-07-15T08:00:00Z",
  "horizons_min": [15, 30, 60, 1440],
  "context_set": "ENERGY_WEATHER_OCCUPANCY",
  "include_intervals": true,
  "model_id": null
}
```

- `context_set`: `ENERGY_ONLY` · `ENERGY_WEATHER` · `ENERGY_WEATHER_OCCUPANCY` (the spec's ablation) · `ENERGY_WEATHER_KNOWN` (since 1.3.0: weather observed up to the issue time only, no weather forecast) · `ENERGY_WEATHER_KNOWN_HVAC` (since 1.4.0: the same plus HVAC status up to the issue time). `null` → the active model's own set.
- `model_id`: `null` uses the active model; set it only for experiments.

```json
{
  "building_id": "b-dfab",
  "target": "electric_power_gross",
  "unit": "kW",
  "issue_time": "2022-07-15T08:00:00Z",
  "forecasts": [
    { "horizon_min": 15,   "target_time": "2022-07-15T08:15:00Z", "value": 1.82, "lower": 1.41, "upper": 2.25 },
    { "horizon_min": 1440, "target_time": "2022-07-16T08:00:00Z", "value": 1.64, "lower": 0.95, "upper": 2.40 }
  ],
  "interval_level": 0.9,
  "context_set": "ENERGY_WEATHER_OCCUPANCY",
  "occupancy_source": "MEASURED_PRESENCE",
  "assumptions": [],
  "provenance": { "module": "forecasting", "model_version": "xgboost-2026.12.1", "contract_version": "1.0.0" }
}
```

### `POST /v1/expected-consumption`

What consumption *should* have been for a past window, given its actual context. Used by S3 for "x% above expected".

```json
{
  "building_id": "b-dfab",
  "zone_id": null,
  "target": "electric_power_gross",
  "window": { "start": "2022-07-15T00:00:00Z", "end": "2022-07-15T12:00:00Z" },
  "context_set": "ENERGY_WEATHER_OCCUPANCY"
}
```
Response: `{ "expected": Series, "residual_std": 0.21, "provenance": … }`.

Errors: `422 CAPABILITY_MISSING` (e.g. occupancy context without `occupancy_measured` / `occupancy_presence`), `409 MODEL_NOT_READY`.

---

## 5. S2 Occupancy and comfort — `occupancy-comfort:8102`

Consumers: **BE**, **S5** Occupancy Agent, **S4** (comfort per scenario step), **OPT** (constraints).

Callers use their own client-credentials token: `bm-backend` and `bm-agentic-ai` may ask for `occupancy:read` and `comfort:evaluate`, `bm-optimization` and `bm-digital-twin` for `comfort:evaluate`. No client may ask for `ml:train`. How to use S2 as a client: `docs/integration/S2_FOR_STUDENT_5.md`; how it is deployed: `docs/integration/S2_DEPLOYMENT.md`. The backend offers three of the routes to users (backend contract 1.2.0): `POST /api/v1/occupancy/predict`, `POST /api/v1/comfort/forecast` and `GET /api/v1/comfort/zones/{zone_id}/score`; it keeps S2's code and detail for 400, 404, 409 and 422 and answers 503 when S2 or Keycloak fails.

### `POST /v1/occupancy/predict`

A real answer from ROBOD's validation period (horizons 15 and 30 left out here; the full one is in the contract file):

```json
{
  "building_id": "b-robod",
  "zone_ids": ["z-robod-room1"],
  "issue_time": "2021-09-29T04:00:00Z",
  "horizons_min": [15, 30, 60]
}
```
```json
{
  "data_through": "2021-09-29T04:15:00Z",
  "predictions": [
    {
      "zone_id": "z-robod-room1",
      "current": { "count": 19.0, "presence": true, "source": "MEASURED_COUNT", "measured": true },
      "forecast": [
        { "horizon_min": 60, "lead_time_min": 45, "target_time": "2021-09-29T05:00:00Z", "presence_prob": 0.9665, "count": 14.87, "count_lower": 12.19, "count_upper": 17.43, "count_method": "MODEL" }
      ],
      "assumptions": []
    }
  ],
  "provenance": { "module": "occupancy-comfort", "contract_version": "1.4.0", "model_version": "random_forest-20261225154201-53fb09ad", "dataset_id": "robod" }
}
```
**`current.measured`** (since 1.4.0) is false when ingestion filled this step in over a gap in the data. `source` only names the series. A filled value is a guess: never use it as proof that a zone is empty.

Counts are returned only when the dataset has `occupancy_measured`; otherwise only `presence_prob`. `count_method` says how the count was made: `MODEL`, or `PERSISTENCE` (the current count) when the trained count model did not beat persistence on validation.

**Time.** A 15-minute step is labelled by its start: the step 09:00 covers 09:00 to 09:15 and is complete only at 09:15. Live callers should therefore pass the start of the **last completed step** as `issue_time` (at 09:15, pass 09:00). `horizon_min` counts from the start of that step; `data_through` is where the data end (`issue_time` floored to the step, plus 15 minutes) and `lead_time_min` is the real time ahead (`horizon_min` − 15), so the "15-minute" forecast has a lead of 0.

`assumptions` lists, per zone, the model inputs that had no value (a dead sensor, a gap in the history), with the horizons they affect and how the model treats them. It is empty when nothing was missing.

**Feature sets** (`config.feature_set` in training): `CALENDAR_LAGS` (default), `WITH_SENSORS`, `CALENDAR_HOLIDAYS` (public holidays and, with a full year of training data, the season), `WITH_TEMPERATURE` (indoor and outdoor temperature up to the issue time) and `CALENDAR_HOLIDAYS_TEMPERATURE`. No weather forecast is used. A set that would add nothing for the building is refused with `422 CAPABILITY_MISSING`.

**Evaluation.** `POST /v1/evaluate` scores on validation when `split` is absent. A model is scored on `test` once; a second request is refused with `409 CONFLICT`.

### `POST /v1/comfort/forecast`

Future comfort per zone at 15, 30, 60 and 1440 minutes. Permission `comfort:evaluate`. The request is that of `occupancy/predict`, plus optional `standard`, `air_velocity_mps`, `metabolic_rate_met` and `clothing_clo`. One entry of `forecasts[].forecast[]` (without `limits` and `assumptions`; the full example is in the contract file):

```json
{
  "horizon_min": 60,
  "lead_time_min": 45,
  "target_time": "2021-09-29T05:00:00Z",
  "presence_prob": 0.9665,
  "count": 14.87,
  "count_lower": 12.19,
  "count_upper": 17.43,
  "count_method": "MODEL",
  "forecast_method": "MODEL",
  "air_temperature_degc": 25.55,
  "air_temperature_lower_degc": 25.22,
  "air_temperature_upper_degc": 25.89,
  "relative_humidity_pct": 80.35,
  "relative_humidity_lower_pct": 78.13,
  "relative_humidity_upper_pct": 82.55,
  "pmv": 0.013,
  "ppd": 5.0,
  "comfort_class": "ACCEPTABLE",
  "comfort_score": 0.9958,
  "within_limits": true,
  "allowed_range": {
    "t_min_degc": 24.15,
    "t_max_degc": 26.86,
    "position": "INSIDE",
    "room_to_raise_k": 1.31,
    "room_to_lower_k": 1.4,
    "reason": "lower end from the comfort limit, upper end from the comfort limit"
  },
  "expected_dissatisfied": 0.74,
  "expected_dissatisfied_reason": null
}
```

- **A forecast is not a what-if.** It assumes the building goes on being operated as before. It must not be used to say what happens if a setpoint changes; that is S4's task.
- **`allowed_range`** holds the temperatures where PMV stays within ±0.5 and the zone's band is respected. It follows from the comfort formula. It does not say how the building will respond, or how much energy is saved. When the two do not overlap, its values are null and `reason` says why.
- **`room_to_raise_k` and `room_to_lower_k`** are both given. S2 does not decide which applies.
- **Occupancy** values equal those of `occupancy/predict` for the same request. A likely occupied zone (`presence_prob` ≥ 0.5) keeps the occupied limits even if its predicted count is 0; `expected_dissatisfied` is then null, with the reason.
- **`forecast_method`** is `PERSISTENCE` (temperature and humidity stay as they are) without an active comfort-forecast model, or when the model did not beat persistence on validation. Without an active model the error range is null.
- **All zones or none:** `409 MODEL_NOT_READY` without an active occupancy model; `422 CAPABILITY_MISSING` when a zone has no temperature at `issue_time`.

### `POST /v1/comfort/evaluate`

Pure calculation plus learned comfort class. Accepts many zone conditions in one call (S4 sends whole trajectories).

```json
{
  "items": [
    {
      "ref": "z-room1@2021-10-05T09:30:00Z",
      "air_temperature_degc": 24.0,
      "mean_radiant_temperature_degc": null,
      "relative_humidity_pct": null,
      "air_velocity_mps": null,
      "metabolic_rate_met": null,
      "clothing_clo": null,
      "occupancy_count": 12,
      "outdoor_temperature_degc": 29.5
    }
  ],
  "standard": "ISO7730_PMV",
  "dataset_id": "nest-solace-prepared"
}
```
```json
{
  "results": [
    {
      "ref": "z-room1@2021-10-05T09:30:00Z",
      "pmv": -0.756,
      "ppd": 17.03,
      "comfort_class": "COOL",
      "comfort_score": 0.748,
      "within_limits": false,
      "occupied_violation": true,
      "occupancy_basis": "OCCUPIED",
      "assumptions": [
        { "field": "mean_radiant_temperature", "value": 24.0, "unit": "degC", "reason": "set equal to air temperature" },
        { "field": "relative_humidity", "value": 50.0, "unit": "%", "reason": "not provided; dataset nest-solace-prepared has no indoor_humidity" },
        { "field": "air_velocity", "value": 0.1, "unit": "m/s", "reason": "not provided; dataset nest-solace-prepared has no air_velocity" },
        { "field": "metabolic_rate", "value": 1.2, "unit": "met", "reason": "not provided; seated office work assumed" },
        { "field": "clothing", "value": 0.46, "unit": "clo", "reason": "not provided; Schiavon and Lee (2013) model from outdoor temperature" }
      ]
    }
  ],
  "provenance": { "module": "occupancy-comfort", "contract_version": "1.4.0" }
}
```
`comfort_class`: `COLD` · `COOL` · `ACCEPTABLE` · `WARM` · `HOT`.

`occupied_violation` says whether the step counts as a comfort violation, because an uncomfortable **empty** room does not. PMV itself never depends on occupancy.

| `occupancy_count` | `occupancy_basis` | `occupied_violation` |
| --- | --- | --- |
| greater than 0 | `OCCUPIED` | `not within_limits` |
| 0 | `UNOCCUPIED` | `false` |
| null or absent | `UNKNOWN_ASSUMED_OCCUPIED` | `not within_limits` |

A caller that knows only presence sends 1 or 0. Counting the violating 15-minute steps gives the same hours as `violation_zone_h` of the zone score, if steps filled in over a gap are sent without occupancy.

Why 24 °C is "cool" here: at 29.5 °C outdoors the service assumes light summer clothing (0.46 clo). A test compares this example, and the one in the contract file, with what the service returns.

### `GET /v1/comfort/constraints?zone_id=…&occupancy_count=…&time=…`

Occupancy-dependent limits used by the agent's comfort check and the optimiser (decision: PMV target ±0.5, temperature band as hard limit).

```json
{
  "zone_id": "z-room1",
  "pmv_min": -0.5,
  "pmv_max": 0.5,
  "t_min_degc": 20.0,
  "t_max_degc": 26.0,
  "hard_t_min_degc": 18.0,
  "hard_t_max_degc": 28.0,
  "strictness": "OCCUPIED_HIGH",
  "basis": "occupancy_count=35 >= 20"
}
```

Only a **measured** empty step gets the wide `UNOCCUPIED` limits. An empty step that was filled in over a gap is a guess: it gets the limits of unknown occupancy (`OCCUPIED_HIGH`), and `basis` gives the reason. A step filled in as occupied keeps the limits of that value.

### `GET /v1/comfort/zones/{zone_id}/score?window=…`

Zone-level comfort score over a window: `{ "comfort_score": 0.91, "violation_zone_h": 0.75, "mean_pmv": 0.12 }`. Occupancy filled in over a gap counts as unknown: such steps are scored and reported in `unknown_occupancy_h`. Only measured empty steps are left out.

---

## 6. S3 Anomaly detection — `anomaly-detection:8103`

Consumers: **BE** (alerts), **S5** Anomaly Agent. Calls: **S1** `expected-consumption`.

### `POST /v1/anomalies/detect`

Run detection on a window (also run by a scheduled job every 15 minutes).

```json
{
  "building_id": "b-dfab",
  "window": { "start": "2022-07-15T00:00:00Z", "end": "2022-07-15T12:00:00Z" },
  "detector": "isolation_forest",
  "context_aware": true
}
```
`detector`: `threshold` · `isolation_forest` · `one_class_svm` · `autoencoder` · `lstm_autoencoder` · `null` (active).

### `GET /v1/anomalies?building_id=…&since=…&status=OPEN`

```json
{
  "events": [
    {
      "id": "a-91c2",
      "building_id": "b-dfab",
      "zone_id": "z-474",
      "anomaly_type": "EMPTY_ROOM_LOAD",
      "severity": "HIGH",
      "started_at": "2022-07-15T02:00:00Z",
      "ended_at": null,
      "observed_kw": 2.31,
      "expected_kw": 1.63,
      "deviation_pct": 41.7,
      "wasted_kwh": 3.4,
      "context": {
        "occupancy_count": 0,
        "occupancy_source": "MEASURED_PRESENCE",
        "outdoor_temperature_degc": 18.2,
        "hvac_state": "ON",
        "lighting_state": null
      },
      "explanation": {
        "summary": "Energy consumption is 42% higher than expected for the current occupancy and weather conditions.",
        "evidence": [
          { "factor": "occupancy", "value": 0, "effect": "expected load near base load" },
          { "factor": "hvac_power", "value": 1.9, "unit": "kW", "effect": "HVAC running with zone empty" }
        ],
        "expected_from": { "module": "forecasting", "model_version": "xgboost-2026.12.1" }
      },
      "status": "OPEN",
      "provenance": { "module": "anomaly-detection", "model_version": "iforest-2026.12.1" }
    }
  ]
}
```

### `PATCH /v1/anomalies/{id}` — `{ "status": "ACKNOWLEDGED" | "RESOLVED" | "FALSE_POSITIVE", "note": "…" }` (BE only; feeds evaluation labels).

Event emitted: `anomaly.detected` (§11).

The backend offers S3 to users (backend contract 1.3.0): `POST /api/v1/anomalies/detect` (RESEARCHER), `GET /api/v1/anomalies` and `GET /api/v1/anomalies/{id}` (VIEWER), `PATCH /api/v1/anomalies/{id}` (OPERATOR, audited). It calls S3 as `bm-backend` with `anomaly:read` and `anomaly:write`; `bm-agentic-ai` may ask for `anomaly:read`.

---

## 7. S4 Digital twin — `digital-twin:8104`

Consumers: **BE**, **S5** Digital Twin Agent, **OPT**. Calls: **S2** `comfort/evaluate`, BOPTEST.

### `GET /v1/twin/state?building_id=…&at=…`

`at` is optional (default: latest). Replays history in experiments. Every value is the last measurement within two hours, never model output; what is not measured is `null`. Zones also carry humidity, CO2, illuminance and `equipment` (lighting, plugs, fans, window, blinds) where a building has them. `building.occupancy_synthetic` is the synthetic schedule under its own name. `twin_model` is `null` for a building without an active twin (ROBOD).

```json
{
  "building_id": "b-dfab",
  "at": "2022-07-15T08:00:00Z",
  "freshness_s": 120,
  "weather": { "outdoor_temperature_degc": 21.4, "solar_irradiance_wm2": 412 },
  "zones": [
    {
      "zone_id": "z-474",
      "air_temperature_degc": 23.1,
      "setpoint_degc": 22.0,
      "hvac_mode": "COOLING",
      "hvac_power_kw": 1.2,
      "valve_position": 0.6,
      "occupancy": { "count": null, "presence": true, "source": "MEASURED_PRESENCE" },
      "relative_humidity_pct": null
    }
  ],
  "building": { "electric_power_kw": 2.4, "pv_power_kw": -0.8 },
  "twin_model": { "id": "t-11", "backend": "DATA_DRIVEN", "version": "rc-2026.12.1" }
}
```

### `POST /v1/twin/scenarios`

One what-if scenario against a baseline.

```json
{
  "building_id": "b-dfab",
  "start": "2022-07-15T08:00:00Z",
  "horizon_min": 120,
  "actions": [
    { "zone_id": "z-474", "action_type": "SET_SETPOINT", "value": 24.0, "start_offset_min": 0, "duration_min": 60 }
  ],
  "backend": null,
  "include_trajectories": true
}
```
`backend`: `DATA_DRIVEN` · `BOPTEST` · `null` (default for the building).

```json
{
  "scenario_id": "s-5521",
  "baseline": { "energy_kwh": 4.10, "peak_kw": 2.6, "comfort_violation_zone_h": 0.0, "cost": 0.68, "co2_kg": 0.12 },
  "result":   { "energy_kwh": 3.57, "peak_kw": 2.2, "comfort_violation_zone_h": 0.0, "cost": 0.59, "co2_kg": 0.10 },
  "delta":    { "energy_kwh": -0.53, "energy_pct": -12.9, "peak_kw": -0.4 },
  "zones": [
    {
      "zone_id": "z-474",
      "max_abs_pmv": 0.38,
      "min_temp_degc": 22.0,
      "max_temp_degc": 24.0,
      "trajectory_uri": "artefacts://twin/s-5521/z-474.parquet"
    }
  ],
  "in_distribution": true,
  "validity_notes": [],
  "provenance": { "module": "digital-twin", "model_version": "rc-2026.12.1" }
}
```

**Energy basis (contract 1.1.0).** `energy_kwh` and `peak_kw` in `baseline` and `result` may be `null`, and each KPI block states `energy_basis`: `HVAC_THERMAL` (heat delivered plus heat removed, modelled from a measured heating/cooling power meter; not electricity, so `cost` and `co2_kg` stay `null` unless a stated conversion is listed in `assumptions`), `HVAC_ELECTRIC`, or `UNAVAILABLE` (no HVAC energy measurement; energy and peak are `null`). `delta.energy_pct` is `null` when energy is unavailable or the baseline is below 0.1 kWh. `BuildingState.building.hvac_power_kw` carries a building-level HVAC meter (signed, heating positive). DFAB has a building-level HVAC power meter; SolAce and UMAR meter heating and cooling separately; ROBOD has none. Making the four energy numbers nullable is a widening, not a purely additive change: a client that assumes a number must handle `null`. It was accepted within `/v1` because no consumer of these schemas existed yet.

**As built (contract 1.3.0).** The numbers above are an illustration, not results. `start` must lie in the training period (NEST: July 2019 to June 2021), otherwise 400. DFAB takes every action except `SCHEDULE_SHIFT`; SolAce and UMAR take `HVAC_REDUCE` (value: the fraction kept) and `HVAC_OFF`. SolAce has energy with the model active on the local stack since 2026-12-30, UMAR has none (research doc 13.21); anything else is 422 `CAPABILITY_MISSING`. Additional fields: `comfort` (`ACCEPTABLE`: no occupied time outside the comfort limits; `NOT_WORSE`: some, but none added by the actions; `WORSE`), baseline values, final temperature difference and comfort hours per zone, and the course itself with `include_trajectories`. Results outside the training range have `in_distribution: false` and say why. If S2 cannot judge comfort the request fails with 503. `GET /v1/twin/scenarios/{id}` returns a stored answer. Cost and CO2 are always `null`: the energy is heat, not electricity. `expected_daily_energy_kwh` (optional, 24-h scenarios) is the expected energy of the day without the actions, starting from yesterday's meter; `null` until a model with this estimate is approved.

### `POST /v1/twin/scenarios:batch`

Same request shape with `"candidates": [ { "candidate_id": "c1", "actions": […] }, … ]` instead of `actions`; one shared baseline. Response: `{ "baseline": …, "results": [ { "candidate_id": "c1", … } ] }`. Max 200 candidates per call; above that, `202` + job.

At most 2,000 candidates, or 20 with trajectories. Every candidate simulates the zones any candidate names, so all share one baseline.

### `POST /v1/twin/validate` → `202` job

`MEASURED_TEST_SPLIT`: temperature, HVAC-load and energy errors next to simple references, as stored when the models were accepted (the test split is never rescored), and the response to setpoint changes people really made in the validation year. `SIMULATED_REFERENCE`: accuracy of the predicted energy change and ranking of actions on simulated buildings with known physics. `BOPTEST`: 422, not available. Needs `ml:train`, which no service client has: run it with `./infrastructure/scripts/run-ml.sh twin twin.validate --building b-dfab`.

Through the backend: `GET /api/v1/twin/state` and `GET /api/v1/twin/scenarios/{id}` (viewer), `POST /api/v1/twin/scenarios` and `POST /api/v1/twin/scenarios/batch` (researcher).

Errors: `422 OUT_OF_DISTRIBUTION` only when `"reject_out_of_distribution": true` in the request; otherwise flagged in the body.

---

## 8. Optimisation — `optimization:8105`

Consumers: **S5** Decision/Optimisation Agent, **BE** (experiments). Calls: **S4** `scenarios:batch`, **S2** `comfort/constraints`.

### `POST /v1/optimize`

Minimise J = αE + βC + γD with E, C, D normalised to 0–1.

```json
{
  "building_id": "b-dfab",
  "start": "2022-07-15T08:00:00Z",
  "horizon_min": 120,
  "decision_variables": [
    { "zone_id": "z-474", "action_type": "SET_SETPOINT", "min": 21.0, "max": 25.0, "step": 0.5, "duration_min": 60 }
  ],
  "seed_candidates": [
    { "candidate_id": "llm-1", "actions": [ { "zone_id": "z-474", "action_type": "SET_SETPOINT", "value": 24.0, "duration_min": 60 } ] }
  ],
  "weights": { "alpha": 0.6, "beta": 0.3, "gamma": 0.1 },
  "constraints": { "use_comfort_constraints": true, "hard_temperature_limits": true },
  "solver": "DIFFERENTIAL_EVOLUTION",
  "budget": { "max_evaluations": 200, "max_seconds": 30 },
  "random_seed": 42
}
```
`solver`: `DIFFERENTIAL_EVOLUTION` (SciPy, GA family) · `PSO` · `MILP` (SciPy with HiGHS, on a linearised twin surrogate) · `GRID` · `EXHAUSTIVE` (used to define decision accuracy).

```json
{
  "run_id": "o-778",
  "best": {
    "candidate_id": "opt-17",
    "actions": [ { "zone_id": "z-474", "action_type": "SET_SETPOINT", "value": 24.5, "duration_min": 60 } ],
    "objective": 0.312,
    "components": { "E": 0.41, "C": 0.00, "D": 0.25 },
    "scenario_id": "s-5590",
    "expected_saving_pct": 13.4,
    "feasible": true
  },
  "ranked": [ { "candidate_id": "opt-17", "objective": 0.312 }, { "candidate_id": "llm-1", "objective": 0.330 } ],
  "evaluations": 184,
  "solver_seconds": 11.2,
  "provenance": { "module": "optimization", "contract_version": "1.0.0" }
}
```

### `POST /v1/optimize/sweep` → `202` job: same request with `"weight_sets": [ … ]`; result is the trade-off curve (energy vs comfort) for the decided weight sweep.

---

## 9. S5 Agentic AI — `agentic-ai:8200`

Consumers: **BE** only. Calls: S1, S2, S3, S4, OPT, BE `/internal/agent/*`, the language model (Claude or Gemini API).

### `POST /v1/cycles`

Start a decision cycle (from the scheduler, an `anomaly.detected` event, or an operator).

```json
{
  "building_id": "b-dfab",
  "trigger": { "type": "ANOMALY", "ref": "a-91c2" },
  "policy": "AGENTIC",
  "autonomy_mode": "RECOMMEND",
  "weights": { "alpha": 0.6, "beta": 0.3, "gamma": 0.1 },
  "simulation_time": null,
  "experiment_run_id": null
}
```
`simulation_time` replays a historical moment (experiments); `null` means now.
`scope` (optional): `HVAC` (default, the next hour), `HVAC_SCHEDULE` (blocks of the next 24 hours; not for `RULE_BASED`) or `LIGHTING` (lights off in
empty rooms, only where lighting power and occupancy are measured; not for `OPTIMISATION`). A recommendation carries `expected_savings`: energy,
electricity and cost with `basis`, the assumptions behind the cost. Rules: research doc `S5_AGENTIC_AI.md` section 3b.
Response `202`: `{ "cycle_id": "c-3001", "status": "RUNNING" }`.

### `GET /v1/cycles/{cycle_id}`

```json
{
  "cycle_id": "c-3001",
  "status": "AWAITING_APPROVAL",
  "policy": "AGENTIC",
  "response_time_ms": 8420,
  "steps": [
    { "node": "observe", "duration_ms": 140, "summary": "Zone 474 occupied (presence), HVAC 1.2 kW, 23.1 degC" },
    { "node": "reason.energy", "summary": "Consumption 18% above forecast upper bound" },
    { "node": "reason.occupancy", "summary": "Presence probability next hour 0.31" },
    { "node": "reason.anomaly", "summary": "a-91c2 EMPTY_ROOM_LOAD HIGH" },
    { "node": "plan", "summary": "3 candidates", "llm": { "model": "claude-opus-5-5", "input_tokens": 3120, "output_tokens": 410 } },
    { "node": "simulate", "summary": "3 scenarios + baseline" },
    { "node": "validate_comfort", "summary": "2 of 3 feasible" },
    { "node": "optimise", "summary": "best J 0.312 (opt-17)" },
    { "node": "decide", "summary": "act: saving 13.4% >= threshold 2%" },
    { "node": "guard", "summary": "passed" }
  ],
  "recommendation": {
    "id": "r-812",
    "actions": [ { "zone_id": "z-474", "action_type": "SET_SETPOINT", "value": 24.5, "duration_min": 60 } ],
    "expected_saving_pct": 13.4,
    "expected_comfort": { "max_abs_pmv": 0.38, "violation_zone_h": 0.0 },
    "rationale": "Zone 474 is drawing 42% more than expected while occupancy is low and expected to stay low for the next hour. Raising the setpoint to 24.5 degC for 60 minutes saves an estimated 13.4% with PMV staying within ±0.5.",
    "evidence": { "anomaly_id": "a-91c2", "scenario_id": "s-5590", "optimisation_run_id": "o-778" }
  }
}
```
`status`: `RUNNING` · `NO_ACTION` · `AWAITING_APPROVAL` · `ACTING` · `EVALUATING` · `COMPLETED` · `FAILED` · `FELL_BACK` (LLM unavailable, optimisation-only policy used).

### `POST /v1/cycles/{cycle_id}/resume`

Called by BE after an operator decision: `{ "recommendation_id": "r-812", "decision": "APPROVED" | "REJECTED" | "EXPIRED", "operator": "user-id" }`.

### `POST /v1/experiments/run` → `202` job

```json
{
  "experiment_id": "e-1",
  "building_id": "b-dfab",
  "period": { "start": "2022-07-01T00:00:00Z", "end": "2022-07-31T00:00:00Z" },
  "environment": "DATA_DRIVEN_TWIN",
  "policies": ["RULE_BASED", "OPTIMISATION", "AGENTIC"],
  "weight_sets": [ { "alpha": 0.6, "beta": 0.3, "gamma": 0.1 } ],
  "cycle_interval_min": 60,
  "unnecessary_action_threshold_pct": 2.0
}
```
Job result: per policy and weight set — energy (kWh), savings (%), comfort violations (zone-h), peak demand (kW), unnecessary actions, decision accuracy (%), mean response time (s). Persisted by BE into `exp.*`.

### Backend endpoints the agent may call (`/internal/agent/*`, scope `agent:recommend`)

| Method | Path | Purpose |
| --- | --- | --- |
| PUT | `/internal/agent/cycles/{cycle_id}` | Store the cycle and its steps, as they are now |
| POST | `/internal/agent/recommendations` | Store a recommendation (BE emits `recommendation.created`) |
| POST | `/internal/agent/actions` | Request application of an approved or auto action; BE runs the safety policy and returns `APPLIED` or `BLOCKED` with reason |
| GET | `/internal/agent/policy?building_id=…` | Autonomy mode per zone, safety limits, kill switch state |
| POST | `/internal/agent/outcomes` | Store an evaluated outcome |
| GET | `/internal/agent/outcomes?building_id=…` | How earlier actions turned out, per zone and action type |
| GET | `/internal/telemetry/series?…` | Read canonical series for findings (not built: the agent gets the measured state from S4) |

---

## 10. Degradation rules

| Caller | Dependency down | Behaviour |
| --- | --- | --- |
| S3 | S1 `expected-consumption` | Falls back to its own seasonal baseline; explanation marks `expected_from: "seasonal_baseline"` |
| S4 | S2 `comfort/evaluate` | Computes PMV locally with the shared formula; marks `assumptions` |
| OPT | S4 batch | Fails the run with `DEPENDENCY_UNAVAILABLE` (no silent optimisation without the twin) |
| S5 | S1 / S2 / S3 | Skips that agent's finding, records it in the trace, continues |
| S5 | S4 or OPT | Cycle ends `NO_ACTION` with reason — never acts without simulation |
| S5 | Claude or Gemini API | `FELL_BACK` to optimisation-only policy |
| BE | Any ML service | UI shows `degraded` for that panel; other panels keep working |

---

## 11. Events (CloudEvents 1.0, via the outbox)

Envelope: `specversion`, `id`, `source` (module), `type`, `time`, `subject` (building or zone id), `traceparent`, `dataschema`, `data`.

| `type` | Producer | Consumers | `data` (schema in `contracts/events/`) |
| --- | --- | --- | --- |
| `ai.buildingmind.dataset.ingested.v1` | ING | BE, ML workers | dataset_id, points, time range, capability manifest |
| `ai.buildingmind.model.activated.v1` | S1–S4 | BE | module, model_id, metrics |
| `ai.buildingmind.forecast.published.v1` | S1 | BE (SSE) | building_id, issue_time, horizons |
| `ai.buildingmind.anomaly.detected.v1` | S3 | BE, S5 trigger | anomaly event summary |
| `ai.buildingmind.recommendation.created.v1` | BE | Frontend (SSE), notifications | recommendation summary |
| `ai.buildingmind.action.applied.v1` | BE | S5 (evaluation timer), SSE | action, target, applied_at |
| `ai.buildingmind.outcome.evaluated.v1` | BE | SSE, experiments | realised saving, comfort, unnecessary flag |
| `ai.buildingmind.job.updated.v1` | BE | SSE | job_id, status, progress |

Consumers must be idempotent on `id` and tolerate out-of-order delivery.

**Delivery.** The backend's relay (`event` module) reads `ops.outbox`, sends each event as a CloudEvent to every open `GET /api/v1/events/stream` and to the backend's own listeners, then sets `published_at`. Delivery is at least once. An `anomaly.detected` event of severity HIGH or CRITICAL starts a decision cycle: `POST /v1/cycles` on S5 with trigger `{type: ANOMALY, ref: <anomaly id>}`, policy `AGENTIC`, and the event id as `Idempotency-Key`. This is off until `BM_AGENT_URL` is set, and it never starts a cycle when the building's kill switch is on or the zone's autonomy mode is `OFF`. If S5 cannot be reached after three attempts the cycle is not started; the anomaly stays `OPEN`, and S5 reads open anomalies in every cycle.

---

## 12. Dataset adapter contract (supports any dataset format)

Each dataset is described by one mapping file in `contracts/dataset-mappings/`. Data ingestion validates it against `dataset-mapping.schema.json`, then runs the named adapter.

| Section | Contents |
| --- | --- |
| `dataset` | id, name, source, licence, version, timezone of raw timestamps |
| `adapter` | `wide_csv` · `per_entity_csv` · `long_csv` · `survey_rows` · `scenario_runs` · `api_timeseries`, with adapter options (file glob, timestamp column and format, delimiter) |
| `building` / `zones` | Canonical topology to create or match |
| `points` | One entry per source column: `column`, `point_type`, `unit` (source unit; converted to SI), `zone`, `kind` (`sensor`, `setpoint`, `command`, `meter`), optional `transform` (`scale`, `offset`, `sign`), optional `scope` (`zone` default, or `building` for columns repeated in every per-entity file, such as outdoor weather) |
| `quality` | Rules: `column → quality code` (for example a synthetic-occupancy flag → `2`), gap-fill flags, plausible ranges |
| `resample` | Target step (15 min), aggregation per point type (`mean`, `sum`, `last`) |
| `split` | Train / validation / test ranges, so every module uses the same split |
| `capabilities` | Explicit manifest; ingestion also derives it from the mapped point types and checks the two agree |

**Ingestion API** (`data-ingestion:8100`, called by BE):

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/mappings:validate` | Validate a mapping against the schema and a sample of the files; returns detected columns, unmapped columns, unit problems |
| POST | `/v1/ingestions` | `{ "dataset_id", "mapping_ref" }` → `202` job; emits `dataset.ingested` |
| GET | `/v1/datasets/{id}/capabilities` | Manifest with per-capability status (`MEASURED`, `SYNTHETIC`, `ASSUMED`, `MISSING`) and notes |

Adding a dataset in a new *format* means writing one adapter class; adding a new dataset in a known format means writing one mapping file. No module API changes either way.

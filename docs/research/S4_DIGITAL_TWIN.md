# S4 — Digital twin and what-if simulation: method and evaluation

Status: **milestone 1 of 6** (per-zone RC thermal models), merged into `main` on 2026-12-09 (PR #5). Service `digital-twin` 0.1.0, contract
`digital-twin.v1.yaml` 1.1.0. All numbers below come from the models stored in `ml.model` (module
`digital-twin`) and `twin.twin_model`, trained, selected and evaluated on 2026-12-09. Later milestones
(HVAC power and controller models, scenario engine, baseline comparison and batch, API and Docker
integration, scientific validation of what-if runs) are not built yet.

**What milestone 1 shows and what it does not.** It shows how well a physically constrained thermal
model of each zone reproduces measured zone temperatures over 1-, 6- and 24-hour simulations, driven
by measured outdoor temperature, sun and valve opening, on a held-out test year. It does **not** yet
simulate interventions: the valve is the measured one (open loop). Nothing here verifies how a
building responds to a setpoint change, and **DFAB's `zone_setpoint` meaning remains unconfirmed**;
setpoints are not an input of the milestone-1 models at all.

## 1. Contract change (1.1.0, approved before coding)

Only DFAB has an HVAC power meter (building level, signed, very likely thermal: column
`heating_cooling_power`). UMAR, SolAce and ROBOD have none. The scenario KPIs therefore gained an
`energy_basis` (`HVAC_THERMAL`, `HVAC_ELECTRIC`, `UNAVAILABLE`); `energy_kwh`, `peak_kw` and
`delta.energy_kwh` may be null (UNAVAILABLE); `delta.energy_pct` is null below a 0.1 kWh baseline;
`BuildingState.building.hvac_power_kw` was added. No field was removed or renamed, but making four
required response numbers nullable is a **widening, not a purely additive change**: a client that
assumes a number must handle null. It was accepted within `/v1` because no implemented service
consumes these schemas yet (the backend references them for a facade that does not exist;
optimisation and the agent are unbuilt; S1–S3 do not reference the twin contract).
A second example (`no_energy_meter`) is validated with the others: 10 OpenAPI files, 22 examples,
0 failures.

Comfort: S4 will call S2 `/v1/comfort/evaluate` and `/v1/comfort/constraints` through their
contract (approved approach: a Keycloak service account with `comfort:evaluate`). No comfort logic is
copied into S4. Milestone 1 computes no comfort numbers, so the service account is added with the
scenario engine.

## 2. Data

| Building | Zones modelled | Valve signal | HVAC meter | Split (train / validation / test) |
| --- | --- | --- | --- | --- |
| DFAB | 7 | 3 `valve_position` per zone, averaged where all report; mode-agnostic | building, signed | Jul 2019–Jun 2021 / Jul 2021–Jun 2022 / Jul 2022–Jun 2023 |
| UMAR | 5 | 1–2 `valve_position` per zone; mode-agnostic | none | same |
| SolAce | 2 | 1 `valve_position` per zone; mode-agnostic | none | same |
| ROBOD | 0 of 5 | `cooling_valve_position` (3 rooms) | none | Sep–Dec 2021 (own split) |

Weather: building-level outdoor temperature and global horizontal irradiance (Open-Meteo, hourly,
carried forward up to 1 h onto the 15-min grid), and the 24-h outdoor running mean (past values only).

**Filtering.** A reading is dropped (missing, never replaced) when its quality is 3 or 4 (outlier,
out of range), 2 (synthetic), or it lies outside a physically plausible range fixed a priori
(`twin/data.py`: zone air 5–40 °C, setpoint 10–35 °C, valves 0–1, outdoor −40–50 °C, irradiance
0–1500 W/m²). On the real data the plausibility filter removes nothing extra: every extreme value is
already flagged quality 4 by ingestion. In particular the **implausible UMAR readings** — zone
temperatures up to 49.8 °C (243 readings) and setpoints of 35.1–48 °C (5,011 readings) — are quality
4 and excluded. Dropped readings (zone temperatures, setpoints, valves; quality 3/4):

| Building | Train | Validation | Test |
| --- | --- | --- | --- |
| DFAB | 308 temperatures, 2,156 setpoints, 295 valves | 0 | 0 |
| UMAR | 177 / 1,381 / 55 | 46 / 3,731 / 162 | 20 / 175 / 0 |
| SolAce | 143 / 2,128 / 0 | 0 | 0 |
| ROBOD | 0 | 0 | 0 |

**Gap-filled values.** NEST marks a whole row as gap-filled (quality 1) when any of its columns was
filled, so a quality-1 temperature may be real; which ones cannot be told apart. Zone temperatures are
therefore used **only where measured (quality 0)**: as targets, run starts and in the mass warm-up.
Valve and weather inputs may be gap-filled. Share of zone temperatures excluded this way: DFAB 2.5 %
of validation and **15.6 % of test**; UMAR 7.9 % / 2.2 %; SolAce 2.0 % / 4.7 %.

**ROBOD is not modelled.** Its data has no weekends, and 9 September 2021 (a Thursday) is missing too.
It comes in stretches of at most five days, with no data from 2 October to 8 December 2021. Full
local days with data: **train 13** (stretches of 2, 1, 5 and 5 days), **validation 5** (27 Sep–1 Oct),
**test 11** (9–23 Dec). A 24-h run with its 72-h warm-up needs four contiguous days, which leaves 5
complete training runs per room against the protocol's minimum of 20. The protocol was not relaxed
for one building; training reports the reason per zone. Even with enough training runs, ROBOD would
be validated on one working week and tested on two, so any ROBOD result would be weak. Two of its five
rooms also have no valve signal.

## 3. Models

Discrete time, 15-min step. Per zone (`twin/rc.py`):

- **1R1C** (air node): `T' = T + a (To − T) + b I + q + e`.
- **2R2C** (air node and thermal-mass node, HVAC heat into the mass as for radiant ceilings):
  `T' = T + a (To − T) + f (Tm − T) + b I + e`, `Tm' = Tm + g (T − Tm) + q`.
- **Valve heat** `q = u (c + d Trm)` with `d ≤ 0` for the NEST mode-agnostic valves: the same valve heats
  in cold weather and cools in warm weather, switching at `Trm = −c/d` (a heating curve has this
  form). Cooling-only valves: `q = u c`, `c ≤ 0`. No valve: `q = 0`.
- **Bounds**: `a, f, g` in [1e-4, 0.5]; `b ≥ 0`; `|e| ≤ 0.5` K per step (internal gains and bias).
- **Fit**: output error of 24-h simulations started every 6 h on training rows (not one-step error),
  bounded least squares from screened starting points (the default, the one-step least-squares
  solution, and an 18-point grid around the fitted 1R1C for 2R2C).
- **Mass state**: the unobserved mass temperature at a run's start is estimated causally by running
  the mass node through the 72 h before the start, driven by the measured air temperature and valve.
- **No heat capacity in physical units.** The parameters are lumped rates per 15-min step (for
  example `a = Δt / (R C)`). The valve signal is an opening (0–1), not a heat flow in W, so R and C
  cannot be separated: only time constants (h) and relative gains are identified. Heat capacities in
  J/K need a measured heat input per zone, which none of the datasets has (DFAB's meter is
  building-level).

**Baselines**, fitted on training rows and scored on the same runs: **persistence** (temperature
unchanged; at exactly 24 h this is "same time yesterday", a strong baseline because of the daily
cycle); **ARX** (the 1R1C form fitted by unconstrained one-step least squares, then simulated;
note: its one-step fit uses all zone temperatures, **including gap-filled ones**, unlike every other
model and all scoring, which use measured values only; it is scored on the same measured runs. Found
in review after test was scored, so it is documented rather than changed; the same fit supplies one
of the RC starting points);
**direct linear** (per horizon, change of temperature from the start state and the mean inputs over the
horizon — not a dynamic model, so it cannot simulate an intervention).

## 4. Protocol

- Fit on train only; a run's targets never leave its split; warm-up and running means may use earlier
  data (past inputs only, never targets).
- Selection per zone on validation: mean RMSE over the 1-h, 6-h and 24-h simulations; physically
  plausible structures first; then 1R1C unless 2R2C is at least 2 % better.
- **Test scored once**: `evaluate(split="test")` stamps `test_scored_at` and refuses a second test
  scoring (409), at the API and in the worker; the worker locks the model row before reading it, so
  two concurrent evaluations cannot both score. The three models were activated (on validation
  evidence) before test was scored. **The guard is per model, not per building**: a newly trained
  model of the same building could be test-scored again. That is prevented here by procedure and is
  auditable: every digital-twin model is in `ml.model`, and the three models trained earlier under
  the previous temperature rule were retired with no `test_scored_at`. Retiring and activating were
  done by direct SQL as the database owner, not through the activate endpoint (same outcome: no
  other model of these buildings was active).
- Evaluation runs start every hour; a run counts when its inputs are complete and the start and end
  temperatures are measured. All models are compared on the same runs.
- Physical plausibility, fixed before fitting: stable; slowest time constant 2–1000 h; sun heats
  (`b > 0`); a mixed valve heats at `Trm` 0 °C and cools at 25 °C; no parameter on a bound.

**Decisions and when they were made.** On synthetic data, before any real-data run: output-error
fitting; screened multiple starts (a single start left 2R2C in a local minimum); the causal 72-h mass
warm-up (starting the mass at the 24-h mean air temperature made the true generating parameters fit
worse than a wrong model); the mean-of-horizons criterion (24 h alone lines up with the daily cycle);
the parsimony rule (a degenerate 2R2C won by a hair on a 1R1C zone). After seeing **validation**
results and **before test**: measured-only zone temperatures (gap-filled flags cover 15.6 % of DFAB's
test temperatures, and a synthetic test showed a gap-filled day corrupting the mass warm-up). The three
real-data models trained before that change were retired without being test-scored.

## 5. Results

Mean over zones (each zone weighted equally) of the end-of-run error, MAE / RMSE in K. Runs are
summed over zones. Errors are those at the end of each 1-, 6- or 24-h simulation, not averaged along
the trajectory. **The UMAR means include its two physically implausible zones** (275, 276); the
per-zone table below separates them.

| Building | Split | Horizon | Runs | RC twin | Persistence | ARX | Direct linear |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DFAB | validation | 1 h | 53,270 | 0.152 / 0.224 | 0.126 / 0.247 | 0.151 / 0.222 | 0.154 / 0.221 |
| DFAB | validation | 6 h | 53,235 | 0.375 / 0.499 | 0.562 / 0.750 | 0.387 / 0.507 | 0.379 / 0.498 |
| DFAB | validation | 24 h | 53,109 | 0.539 / 0.690 | 0.540 / 0.794 | 0.693 / 0.864 | 0.525 / 0.687 |
| DFAB | **test** | 1 h | 42,168 | 0.166 / 0.238 | 0.140 / 0.261 | 0.164 / 0.235 | 0.167 / 0.235 |
| DFAB | **test** | 6 h | 42,133 | **0.410 / 0.551** | 0.609 / 0.807 | 0.427 / 0.563 | 0.418 / 0.552 |
| DFAB | **test** | 24 h | 42,007 | **0.567 / 0.753** | 0.591 / 0.871 | 0.709 / 0.906 | 0.563 / 0.754 |
| SolAce | validation | 1 h | 15,564 | 0.278 / 0.442 | 0.286 / 0.486 | 0.268 / 0.436 | 0.262 / 0.426 |
| SolAce | validation | 6 h | 15,544 | 0.755 / 1.081 | 1.279 / 1.713 | 1.016 / 1.344 | 0.866 / 1.183 |
| SolAce | validation | 24 h | 15,472 | 0.878 / 1.220 | 0.791 / 1.242 | 1.482 / 1.844 | 0.823 / 1.190 |
| SolAce | **test** | 1 h | 13,344 | 0.267 / 0.416 | 0.278 / 0.462 | 0.261 / 0.413 | 0.253 / 0.403 |
| SolAce | **test** | 6 h | 13,324 | **0.690 / 0.968** | 1.201 / 1.594 | 0.916 / 1.207 | 0.774 / 1.047 |
| SolAce | **test** | 24 h | 13,252 | 0.826 / 1.123 | 0.815 / 1.204 | 1.441 / 1.784 | 0.790 / 1.120 |
| UMAR | validation | 1 h | 36,205 | 0.195 / 0.335 | 0.179 / 0.326 | 0.171 / 0.316 | 0.165 / 0.301 |
| UMAR | validation | 6 h | 36,130 | 0.638 / 0.967 | 0.689 / 1.050 | 0.677 / 1.028 | 0.551 / 0.846 |
| UMAR | validation | 24 h | 35,860 | 0.916 / 1.228 | 0.737 / 1.115 | 1.196 / 1.583 | 0.808 / 1.140 |
| UMAR | **test** | 1 h | 39,050 | 0.222 / 0.384 | 0.203 / 0.370 | 0.196 / 0.356 | 0.198 / 0.354 |
| UMAR | **test** | 6 h | 39,000 | 0.640 / 0.995 | 0.684 / 1.071 | 0.662 / 1.033 | 0.608 / 0.922 |
| UMAR | **test** | 24 h | 38,820 | 0.925 / 1.282 | 0.855 / 1.278 | 1.228 / 1.652 | 0.871 / 1.255 |

Per zone (test RMSE in K, RC twin / persistence / direct linear; time constants of the selected
model; switch-over = outdoor running mean at which the valve changes from heating to cooling):

| Zone | Structure | Plausible | Time constants (h) | Switch-over (°C) | 6 h | 24 h |
| --- | --- | --- | --- | --- | --- | --- |
| z-dfab-371 | 2R2C | yes | 6.9 / 745 | 13.8 | 0.67 / 0.88 / 0.66 | 0.88 / 0.95 / 0.89 |
| z-dfab-472 | 2R2C | yes | 8.1 / 773 | 12.2 | 0.55 / 0.71 / 0.59 | 0.67 / 0.78 / 0.71 |
| z-dfab-474 | 2R2C | yes | 6.2 / 328 | 12.2 | 0.47 / 0.75 / 0.47 | 0.70 / 0.83 / 0.70 |
| z-dfab-476 | 2R2C | yes | 5.8 / 289 | 11.7 | 0.51 / 0.82 / 0.52 | 0.71 / 0.84 / 0.72 |
| z-dfab-571 | 2R2C | yes | 7.2 / 379 | 15.7 | 0.60 / 0.78 / 0.59 | 0.77 / 0.84 / 0.75 |
| z-dfab-573 | 2R2C | yes | 6.9 / 403 | 11.8 | 0.51 / 0.81 / 0.51 | 0.74 / 0.90 / 0.75 |
| z-dfab-574 | 2R2C | yes | 6.7 / 253 | 13.4 | 0.55 / 0.90 / 0.53 | 0.80 / 0.94 / 0.76 |
| z-solace-living | 2R2C | yes | 4.8 / 900 | 12.4 | 0.87 / 1.51 / 0.90 | 1.07 / 1.24 / 1.15 |
| z-solace-office | 2R2C | yes | 3.1 / 486 | 15.9 | 1.06 / 1.68 / 1.19 | 1.17 / 1.17 / 1.09 |
| z-umar-272 | 1R1C | yes | 176 | 12.7 | 1.05 / 1.15 / 0.97 | 1.42 / 1.43 / 1.37 |
| z-umar-273 | 1R1C | yes | 145 | 12.9 | 1.44 / 1.52 / 1.20 | 1.66 / 1.51 / 1.51 |
| z-umar-274 | 2R2C | yes | 1.7 / 952 | 14.4 | 1.11 / 1.29 / 1.11 | 1.40 / 1.56 / 1.48 |
| z-umar-275 | 1R1C | **no** (time constant 1,506 h) | 1,506 | 8.4 | 0.90 / 0.93 / 0.88 | 1.18 / 1.17 / 1.18 |
| z-umar-276 | 2R2C | **no** (a on its bound; 9,026 h) | 3.5 / 9,026 | 6.1 | 0.47 / 0.47 / 0.46 | 0.74 / 0.72 / 0.73 |

Per zone, test year, all horizons (MAE / RMSE in K, end of run). Zones 275 and 276 of UMAR are physically implausible. Per-zone validation MAE and run counts were not stored for these three models (only per-zone validation RMSE, kept in `ml.model` metrics); models trained from now on store both.

| Zone | Horizon | Runs | RC twin | Persistence | ARX | Direct linear |
| --- | --- | --- | --- | --- | --- | --- |
| z-dfab-371 | 1 h | 6,024 | 0.17 / 0.26 | 0.15 / 0.28 | 0.16 / 0.26 | 0.17 / 0.26 |
|  | 6 h | 6,019 | 0.46 / 0.67 | 0.62 / 0.88 | 0.48 / 0.67 | 0.47 / 0.66 |
|  | 24 h | 6,001 | 0.58 / 0.88 | 0.62 / 0.95 | 0.63 / 0.91 | 0.59 / 0.89 |
| z-dfab-472 | 1 h | 6,024 | 0.16 / 0.25 | 0.14 / 0.27 | 0.16 / 0.25 | 0.16 / 0.25 |
|  | 6 h | 6,019 | 0.41 / 0.55 | 0.52 / 0.71 | 0.45 / 0.59 | 0.44 / 0.59 |
|  | 24 h | 6,001 | 0.51 / 0.67 | 0.56 / 0.78 | 0.65 / 0.83 | 0.53 / 0.71 |
| z-dfab-474 | 1 h | 6,024 | 0.16 / 0.22 | 0.13 / 0.24 | 0.16 / 0.22 | 0.16 / 0.22 |
|  | 6 h | 6,019 | 0.36 / 0.47 | 0.57 / 0.75 | 0.37 / 0.47 | 0.37 / 0.47 |
|  | 24 h | 6,001 | 0.54 / 0.70 | 0.56 / 0.83 | 0.67 / 0.86 | 0.54 / 0.70 |
| z-dfab-476 | 1 h | 6,024 | 0.17 / 0.23 | 0.15 / 0.26 | 0.17 / 0.24 | 0.17 / 0.23 |
|  | 6 h | 6,019 | 0.40 / 0.51 | 0.65 / 0.82 | 0.44 / 0.55 | 0.41 / 0.52 |
|  | 24 h | 6,001 | 0.55 / 0.71 | 0.58 / 0.84 | 0.66 / 0.82 | 0.56 / 0.72 |
| z-dfab-571 | 1 h | 6,024 | 0.16 / 0.23 | 0.12 / 0.24 | 0.15 / 0.22 | 0.15 / 0.22 |
|  | 6 h | 6,019 | 0.44 / 0.60 | 0.57 / 0.78 | 0.45 / 0.59 | 0.44 / 0.59 |
|  | 24 h | 6,001 | 0.60 / 0.77 | 0.58 / 0.84 | 0.73 / 0.89 | 0.57 / 0.75 |
| z-dfab-573 | 1 h | 6,024 | 0.17 / 0.24 | 0.14 / 0.27 | 0.17 / 0.24 | 0.17 / 0.23 |
|  | 6 h | 6,019 | 0.38 / 0.51 | 0.61 / 0.81 | 0.40 / 0.52 | 0.39 / 0.51 |
|  | 24 h | 6,001 | 0.56 / 0.74 | 0.61 / 0.90 | 0.73 / 0.91 | 0.56 / 0.75 |
| z-dfab-574 | 1 h | 6,024 | 0.18 / 0.23 | 0.15 / 0.27 | 0.18 / 0.23 | 0.18 / 0.23 |
|  | 6 h | 6,019 | 0.41 / 0.55 | 0.71 / 0.90 | 0.41 / 0.53 | 0.40 / 0.53 |
|  | 24 h | 6,001 | 0.63 / 0.80 | 0.64 / 0.94 | 0.89 / 1.10 | 0.59 / 0.76 |
| z-solace-living | 1 h | 6,672 | 0.19 / 0.34 | 0.26 / 0.41 | 0.20 / 0.35 | 0.19 / 0.33 |
|  | 6 h | 6,662 | 0.58 / 0.87 | 1.07 / 1.51 | 0.80 / 1.07 | 0.63 / 0.90 |
|  | 24 h | 6,626 | 0.78 / 1.07 | 0.81 / 1.24 | 1.71 / 2.07 | 0.80 / 1.15 |
| z-solace-office | 1 h | 6,672 | 0.34 / 0.49 | 0.30 / 0.51 | 0.32 / 0.48 | 0.32 / 0.47 |
|  | 6 h | 6,662 | 0.80 / 1.06 | 1.34 / 1.68 | 1.03 / 1.34 | 0.92 / 1.19 |
|  | 24 h | 6,626 | 0.87 / 1.17 | 0.82 / 1.17 | 1.17 / 1.50 | 0.78 / 1.09 |
| z-umar-272 | 1 h | 7,810 | 0.22 / 0.39 | 0.23 / 0.41 | 0.21 / 0.38 | 0.22 / 0.38 |
|  | 6 h | 7,800 | 0.66 / 1.05 | 0.73 / 1.15 | 0.72 / 1.12 | 0.66 / 0.97 |
|  | 24 h | 7,764 | 1.05 / 1.42 | 0.94 / 1.43 | 1.57 / 2.09 | 0.95 / 1.37 |
| z-umar-273 | 1 h | 7,810 | 0.27 / 0.49 | 0.27 / 0.50 | 0.27 / 0.49 | 0.28 / 0.48 |
|  | 6 h | 7,800 | 0.95 / 1.44 | 0.99 / 1.52 | 0.96 / 1.46 | 0.84 / 1.20 |
|  | 24 h | 7,764 | 1.30 / 1.66 | 1.05 / 1.51 | 1.56 / 1.95 | 1.14 / 1.51 |
| z-umar-274 | 1 h | 7,810 | 0.33 / 0.53 | 0.24 / 0.44 | 0.22 / 0.42 | 0.22 / 0.41 |
|  | 6 h | 7,800 | 0.72 / 1.11 | 0.82 / 1.29 | 0.77 / 1.23 | 0.70 / 1.11 |
|  | 24 h | 7,764 | 0.97 / 1.40 | 1.01 / 1.56 | 1.43 / 2.00 | 0.98 / 1.48 |
| z-umar-275 | 1 h | 7,810 | 0.18 / 0.33 | 0.18 / 0.33 | 0.18 / 0.33 | 0.18 / 0.33 |
|  | 6 h | 7,800 | 0.56 / 0.90 | 0.58 / 0.93 | 0.55 / 0.90 | 0.54 / 0.88 |
|  | 24 h | 7,764 | 0.78 / 1.18 | 0.76 / 1.17 | 0.95 / 1.37 | 0.77 / 1.18 |
| z-umar-276 | 1 h | 7,810 | 0.11 / 0.18 | 0.08 / 0.17 | 0.09 / 0.17 | 0.09 / 0.17 |
|  | 6 h | 7,800 | 0.32 / 0.47 | 0.29 / 0.47 | 0.30 / 0.46 | 0.30 / 0.46 |
|  | 24 h | 7,764 | 0.53 / 0.74 | 0.50 / 0.72 | 0.62 / 0.85 | 0.52 / 0.73 |

**Reading the results.**
- **DFAB**: the twin cuts the 6-h RMSE by 32 % against persistence on test (0.55 vs 0.81 K) and the
  24-h RMSE by 14 % (0.75 vs 0.87 K); it beats the unconstrained ARX at 24 h (0.75 vs 0.91 K),
  whose one-step fit drifts over long runs. It is **not more accurate** than the direct linear
  regression (0.55 / 0.75 K). Its advantage is structural: it is a dynamic, physically bounded model
  that can later simulate a changed valve or setpoint; the direct regression cannot. At 1 h
  persistence has the lowest MAE (most 1-h changes are tiny) but a higher RMSE.
- **SolAce**: the twin is the best model at 6 h on test (0.97 K vs 1.59 persistence, 1.05 direct);
  at 24 h it is level with direct linear and persistence.
- **UMAR**: the twin does not beat persistence at 1 h or 24 h and trails the direct regression at
  every horizon; 2 of 5 zones fail the plausibility checks (very slow or bound-limited dynamics,
  switch-over at 6–8 °C). Zone 276 is nearly constant in the validation year (spread 0.13 K, 93 % of
  readings equal to the previous one: a stable zone read by a low-resolution sensor), which makes
  24-h persistence almost exact there (0.004 K). UMAR's zone-level thermal behaviour is not well
  captured by these structures; the UMAR twin should not be used for what-if conclusions without
  further work.
- Test errors are close to validation errors (DFAB 6 h: 0.55 vs 0.50 K), so the models did not
  overfit the selection.

## 6. Physical plausibility

- 12 of 14 zones pass every check (DFAB 7/7, SolAce 2/2, UMAR 3/5). All selected models are stable.
- DFAB and SolAce 2R2C models show a fast air time constant of 3–8 h and a slow mass time constant of
  250–900 h, the expected pattern for heavy buildings with radiant systems.
- Switch-over temperatures of the plausible zones are 11.7–15.9 °C (24-h outdoor running mean),
  a credible range for a heating/cooling changeover. The two implausible UMAR zones give 6–8 °C.
- **Independent check against the DFAB HVAC meter** (never a model input): the sign of the summed
  model valve heat agrees with the sign of the measured heating/cooling power in **98.9 %** of
  23,175 validation steps (heating 100 %, cooling 98.0 %) and **99.4 %** of test steps (heating
  99.0 %, cooling 99.8 %), counting steps with |meter| ≥ 0.5 kW. This is a weak test: the sign of the
  model heat is set by the fitted switch-over temperature, and the meter follows the season too, so
  the agreement mainly confirms that the switch-over (11.7–15.7 °C for DFAB) matches the building's
  actual changeover. It says nothing about the size of the heat flows (milestone 2).
- Synthetic recovery (tests): zones simulated from known 1R1C and 2R2C models are recovered to within
  25 % per parameter from closed-loop data (1R1C within 1 %).

## 7. Reproducibility

| Building | Model id | Version | Status |
| --- | --- | --- | --- |
| DFAB | 2445844f-3c9e-4463-9054-bd40721e5b99 | rc-20261209085828 | ACTIVE, test scored |
| UMAR | cc35eef7-bd08-4fd6-84b3-73fd26bba98c | rc-20261209085802 | ACTIVE, test scored |
| SolAce | 3ee761f4-87f6-4868-a42b-ae0aa940fe65 | rc-20261209085745 | ACTIVE, test scored |

Version names: the three models above use the original `rc-<UTC second>` form. Models trained from now
on are named `rc-<UTC second>-<8 hex>`: the random suffix stops two trainings of one building in the
same second from colliding on `ml.model`'s `UNIQUE (module, name, version)`. The model id, not the
version, identifies a model everywhere (artefact path, `twin.twin_model`, evaluation).

Artefacts are SHA-256 checked on every load (`bm_common.registry`); a tampered artefact is refused.
Fitting is deterministic (bounded least squares from fixed starts; no random seeds). Runtime on the
laptop: 6–26 s per building. Commands, run as the service's own `bm_twin` login:

```
./infrastructure/scripts/run-ml.sh twin twin.experiments filters --building b-umar
./infrastructure/scripts/run-ml.sh twin twin.experiments train --building b-dfab
./infrastructure/scripts/run-ml.sh twin twin.experiments test --building b-dfab     # refused a second time
./infrastructure/scripts/run-ml.sh twin twin.experiments table --building b-dfab
```

## 8. Limitations

1. **DFAB setpoint unconfirmed.** `zone_setpoint` is not used by the milestone-1 models; no result here
   verifies setpoint behaviour. Setpoint scenarios (milestone 2 onward) will carry an assumption
   until the meaning is confirmed.
2. **Open loop.** The valve is the measured valve. A what-if run needs a controller model (milestone 2);
   errors here are a lower bound on what-if errors.
3. **No energy yet.** The HVAC power model is milestone 2; only DFAB has a meter, building-level and
   probably thermal.
4. **Zones are independent.** No heat exchange between neighbouring zones; no internal-gain or
   occupancy profile (a constant `e`); global horizontal irradiance, not façade-specific.
5. **UMAR** is poorly captured (section 5) and 2 zones are implausible; **ROBOD** is not modelled
   (section 2).
6. **Gap-filled flags are row-wide**; excluding them removes 15.6 % of DFAB's test temperatures,
   some of them probably real. The test result is on the remaining 84 %.
7. **Weather** is hourly, carried forward within the hour; observed weather stands in for a forecast.
8. Direct linear regression matches the twin's accuracy; the twin's case rests on its structure and
   plausibility, not on lower error.
9. Single split; no significance tests between models with close errors.
10. The ARX baseline was fitted including gap-filled temperatures (section 3); its reported errors stand as scored.
11. BOPTEST validation is deferred (optional integration).
12. **Shared model registry, orphaned artefacts** (`bm_common.registry.save`, used by S1–S4, not
    changed here). The artefact file is written to `models/<module>/<model id>/model.joblib` before the
    `ml.model` row is inserted. If the insert fails, or the transaction rolls back (for example a
    database error), the file stays on disk with no row pointing to it. It is never loaded (models are
    found only through `ml.model`) and never overwrites another model (the path holds a fresh model
    id), so results are unaffected; it only wastes disk space. A fix (write to a temporary path and
    move it after commit, or delete on failure) belongs in a shared-registry change covering all
    services.

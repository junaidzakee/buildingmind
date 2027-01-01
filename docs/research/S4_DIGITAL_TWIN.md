# S4 — Digital twin and what-if simulation: method and evaluation

Status: **milestones 1, 2 and 2.1 merged; milestone 3 in progress**. Milestone 1 (per-zone RC thermal
models, sections 1–8) is merged (PR #5). Milestone 2 (zone controllers, closed loop and HVAC thermal
power, section 9) is merged with its documented limitations (PR #7). Milestone 2.1 (valve lag and
offset-free DFAB power, section 10) is merged (PR #8). Milestone 3 (scenario engine, section 11): stage 1
(model pairings, migrations V10 and V11, CLI) merged into main (PR #9); **stage 2 paused** until the
model remediation is done; stage 2a, the execution-safety foundation (13.13), and stage 2b-α,
synthetic-only engine engineering (13.14, 13.15), are the only authorized parts. Stage 2a is merged, and
2b.1–2b.5 are merged (PRs #25, #27, #29, #30, #31; status record 13.19): this is synthetic-only
software engineering, not validation, and real-building scenario execution remains paused. Diagnostic review and corrections: section 12. Remediation protocol `m2.2`, written
before any model change: section 13. Service `digital-twin` 0.1.0, contract `digital-twin.v1.yaml` 1.1.0 (unchanged
by milestone 2). All numbers come from the models stored in `ml.model` (module `digital-twin`) and
`twin.twin_model`, trained, selected and evaluated on 2026-12-09. Later work (scenario runs on real
buildings, baseline comparison and batch, API and Docker integration, scientific validation of what-if
runs) is not built yet; the scenario engine exists only as the synthetic-only, in-memory 2b.5 orchestrator.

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
| DFAB | 7 | 1–7 on/off `valve_position` per zone (371: 7; 472, 476, 571, 574: 3; 474, 573: 1), averaged where all report; mode-agnostic | building `hvac_power`, signed (read by the twin) | Jul 2019–Jun 2021 / Jul 2021–Jun 2022 / Jul 2022–Jun 2023 |
| UMAR | 5 | 1–3 on/off `valve_position` per zone (273: 3; others 1); mode-agnostic | `heating_power` and `cooling_power`, unsigned, covering rooms 272–276 (ingested; **not read by the twin**) | same |
| SolAce | 2 | 1 modulating `valve_position` per zone (%); mode-agnostic | `heating_power` and `cooling_power`, unsigned (ingested; **not read by the twin**) | same |
| ROBOD | 0 of 5 | `cooling_valve_position` (3 rooms) | none | Sep–Dec 2021 (own split) |

**Correction (2026-12-11, section 12.1).** This table originally gave DFAB "3 valves per zone" and UMAR and
SolAce "no HVAC meter". Both were wrong. Valve counts come from the dataset mappings. DFAB and UMAR valves
are on/off (NEST metadata "[0/1]"): a 15-min value is the share of time the zone's valves were open (steps
of 1/15 per valve), not a modulating position. SolAce and UMAR do have heating and cooling meters, but
the twin reads only `hvac_power`, so it has no power model for them. "UNAVAILABLE" energy in milestones
2–3 therefore means "no power model", not "no measurement". No result in sections 5–11 changes: none used
these meters.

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
3. **No energy yet.** The HVAC power model is milestone 2. Only DFAB's meter is read by the twin; it
   is building-level and probably thermal. (Corrected 2026-12-11: SolAce and UMAR also have heating and
   cooling meters, which the twin does not read; section 12.1.)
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

## 9. Milestone 2: zone controllers, closed loop and HVAC thermal power

**What milestone 2 shows and what it does not.** It shows how well a fitted valve controller, run in
closed loop with the frozen milestone-1 thermal model, reproduces measured zone temperatures, measured
valve openings and (DFAB only) the measured HVAC thermal power, on the held-out test year. It does
**not** measure the accuracy of any intervention: the data hold no setpoint experiments or HVAC
reductions, so every what-if number below is a model **extrapolation**, checked only for direction.
DFAB's `zone_setpoint` meaning **remains unconfirmed**; section 9.4 gives empirical evidence, never
verification.

Result types, kept apart throughout:
- **measured** — sensor and meter readings (the targets);
- **fitted** — model outputs scored against measured data (closed-loop temperatures, valve replay,
  power, energy);
- **synthetic** — the test suite's simulated buildings, used only to check the method (parameter
  recovery, anti-windup, closed-loop identity); never reported as building results;
- **extrapolated** — what-if interventions without ground truth (section 9.5).

### 9.1 Frozen thermal models

The controllers and the power model are fitted against the three ACTIVE milestone-1 thermal models
(DFAB `2445844f…`, UMAR `cc35eef7…`, SolAce `3ee761f4…`), read from the registry (SHA-256 checked) and
never refitted, replaced or re-scored. Checked after milestone 2: their metrics and artefact hashes are
byte-identical to before, statuses and `test_scored_at` stamps unchanged. A control model stores the
thermal model id it belongs to.

Control models are not activated. The database allows one ACTIVE model per module and building
(`model_one_active_idx`), and activating a control model would demote the frozen thermal model. How
scenarios pick a control model is a milestone-3 decision.

### 9.2 Models

**Controller** per zone (`twin/control.py`), 15-min step. Mode m = +1 heating, −1 cooling, from the
frozen thermal model's switch-over (mixed valves: heating while the outdoor running mean is below
−c/d).
- e = m (setpoint − T); v = u0 + kp e + ki I; valve u = clip(v, 0, 1).
- **Anti-windup**: the integral grows only while the valve is unsaturated, or when the error drives it
  back into range (conditional integration); |ki I| ≤ 1; I = 0 after a mode change.
- Structures: **P** (ki = 0, bias u0) and **PI** (u0 = 0: the integral carries any offset; with both,
  u0 and the integral state could not be told apart on synthetic data).
- Bounds: kp 0–5 per K, ki 0–2 per K·h, u0 0–1. The gain sign is fixed by physics; a gain on its lower
  bound means the data show no feedback.
- Integral state at a run's start: read from the measured valve at the start (the controller's state,
  as the measured air temperature is the zone's). Starting a pure integrator at zero hours earlier left
  a lasting offset on synthetic data.
- Fit: valve **replay** error over 24-h training runs every 12 h, driven by the measured air
  temperature and setpoint, from a screened grid of starting points.

**Closed loop**: the frozen thermal model and the controller simulated together. Closed-loop,
open-loop (measured valve) and persistence runs share the same starts, start state (measured air
temperature, mass warm-up, integral from the start valve), weather, setpoint, internal-gain term and
horizon; only the valve differs. A unit test checks that the closed loop driven by the measured valve
reproduces the milestone-1 open-loop simulation exactly, and the DFAB test-year open-loop 1-h RMSE
reproduces milestone 1's (0.23756 K).

**HVAC thermal power** (DFAB only; the only meter the twin reads): P = Σ C_z q_z / 0.25 h + p0, where q_z is the
frozen thermal model's valve heat (K per step into its node) and C_z ≥ 0 an effective heat capacity of
that node (kWh/K). **pooled**: one C; **per_zone**: one per zone. Thermal power and energy
(`HVAC_THERMAL`: heat delivered plus heat removed); never converted to electricity, cost or CO2.
UMAR and SolAce: `UNAVAILABLE` (no power model; corrected 2026-12-11: they do have heating and cooling
meters, section 12.1). **Measured and modelled power are different quantities**: the meter reading
(`hvac_power`) is measured; P above is a model output fitted to it (fitted when scored against the
meter, extrapolated in any what-if run).

### 9.3 Protocol (fixed before the real-data run)

- Train only for fitting; validation for selection; the test year scored once per control model
  (same lock and 409 as milestone 1).
- Zones get a controller only where the frozen thermal model is plausible, has a valve and the zone
  has a setpoint. UMAR 275 and 276 (implausible thermal models) are excluded; ROBOD stays out.
- Controller selection: mean validation RMSE of the **closed-loop** air temperature at 1, 6 and 24 h;
  plausible first; P unless PI is at least 2 % better.
- Controller plausibility: feedback of the right sign (gain above 0.001); no gain on its upper bound;
  finite integral time; linearised closed loop stable (spectral radius < 1) in heating (running mean
  0 °C) and cooling (25 °C).
- Power selection: validation RMSE of 15-min power from measured valves; plausible (every C > 0)
  first; pooled unless per-zone is at least 2 % better.
- Baselines on the same runs: temperature — open loop (measured valve) and persistence; valve —
  persistence (valve held at its start value) and the constant-reference controller; power — a
  weather-only linear regression; 24-h energy — yesterday's measured energy and the weather-only
  regression.
- Decided on synthetic data before the real-data run: PI without bias; integral from the start valve;
  synthetic test zone resized so its valve regulates (an undersized one sat saturated 79 % of the time,
  which leaves the integral state ambiguous).

### 9.4 Results (test year unless stated; RMSE in K or valve fraction)

Per zone: controller structure, gain kp (per K), bias u0, largest closed-loop spectral radius,
switch-over (outdoor running mean, °C), setpoint evidence (validation / test), valve replay RMSE
(controller / valve persistence, validation and test), and air temperature RMSE at 1, 6 and 24 h
(closed loop / open loop / persistence):

| Zone | Ctrl | kp | u0 | Radius | Switch | Setpoint evidence | Valve val | Valve test | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| z-dfab-371 | P | 0.765 | 0.17 | 0.9869 | 13.8 | consistent / consistent | 0.33 / 0.32 | 0.49 / 0.27 | 0.26 / 0.26 / 0.28 | 0.67 / 0.67 / 0.88 | 0.87 / 0.89 / 0.96 |
| z-dfab-472 | P | 0.742 | 0.13 | 0.9846 | 12.2 | consistent / not_consistent | 0.33 / 0.36 | 0.42 / 0.28 | 0.25 / 0.25 / 0.27 | 0.55 / 0.55 / 0.70 | 0.66 / 0.67 / 0.78 |
| z-dfab-474 | P | 0.983 | 0.19 | 0.9799 | 12.2 | consistent / consistent | 0.34 / 0.40 | 0.44 / 0.33 | 0.22 / 0.22 / 0.24 | 0.47 / 0.47 / 0.75 | 0.65 / 0.70 / 0.83 |
| z-dfab-476 | P | 0.101 | 0.18 | 0.9971 | 11.7 | consistent / consistent | 0.37 / 0.32 | 0.28 / 0.26 | 0.23 / 0.23 / 0.26 | 0.50 / 0.50 / 0.82 | 0.69 / 0.71 / 0.85 |
| z-dfab-571 | P | 0.691 | 0.21 | 0.9849 | 15.7 | consistent / consistent | 0.32 / 0.42 | 0.25 / 0.33 | 0.23 / 0.23 / 0.24 | 0.60 / 0.60 / 0.78 | 0.73 / 0.77 / 0.85 |
| z-dfab-573 | P | 0.675 | 0.24 | 0.9820 | 11.8 | consistent / consistent | 0.35 / 0.38 | 0.45 / 0.33 | 0.24 / 0.24 / 0.27 | 0.51 / 0.51 / 0.81 | 0.71 / 0.74 / 0.91 |
| z-dfab-574 | P | 1.047 | 0.19 | 0.9814 | 13.4 | consistent / consistent | 0.31 / 0.35 | 0.37 / 0.30 | 0.23 / 0.23 / 0.27 | 0.54 / 0.55 / 0.90 | 0.72 / 0.81 / 0.95 |
| z-solace-living | P | 0.143 | 0.40 | 0.9978 | 12.4 | not_consistent / inconclusive | 0.36 / 0.28 | 0.33 / 0.25 | 0.34 / 0.34 / 0.41 | 0.87 / 0.87 / 1.51 | 1.03 / 1.08 / 1.25 |
| z-solace-office | P | 0.087 | 0.41 | 0.9983 | 15.8 | consistent / not_consistent | 0.36 / 0.36 | 0.41 / 0.33 | 0.49 / 0.49 / 0.51 | 1.07 / 1.07 / 1.68 | 1.14 / 1.18 / 1.18 |
| z-umar-272 | P | 0.052 | 0.37 | 0.9962 | 12.7 | consistent / consistent | 0.39 / 0.51 | 0.41 / 0.44 | 0.40 / 0.39 / 0.41 | 1.05 / 1.05 / 1.15 | 1.28 / 1.43 / 1.43 |
| z-umar-273 | P | 0.044 | 0.26 | 0.9960 | 12.9 | not_consistent / not_consistent | 0.33 / 0.33 | 0.37 / 0.30 | 0.49 / 0.49 / 0.50 | 1.42 / 1.43 / 1.51 | 1.62 / 1.67 / 1.52 |
| z-umar-274 | P | 0.104 | 0.40 | 0.9987 | 14.4 | not_consistent / consistent | 0.40 / 0.49 | 0.42 / 0.45 | 0.53 / 0.53 / 0.44 | 1.12 / 1.12 / 1.29 | 1.37 / 1.39 / 1.56 |

Building means (zones weighted equally), test year, closed loop / open loop / persistence:

| Building | 1 h | 6 h | 24 h | Valve: controller / persistence / constant reference |
| --- | --- | --- | --- | --- |
| DFAB (7 zones) | 0.238 / 0.238 / 0.261 | 0.548 / 0.549 / 0.806 | **0.720** / 0.755 / 0.875 | 0.39 / **0.30** / 0.41 |
| SolAce (2) | 0.416 / 0.416 / 0.462 | 0.967 / 0.969 / 1.594 | **1.085** / 1.128 / 1.217 | 0.37 / **0.29** / 0.37 |
| UMAR (3 plausible) | 0.473 / 0.470 / **0.449** | **1.196** / 1.199 / 1.314 | **1.424** / 1.498 / 1.501 | 0.40 / 0.40 / 0.41 |

**Reading the controller results.**
- **Temperature**: the closed loop is as accurate as the open loop at 1 h and 6 h and better at 24 h
  in all three buildings (DFAB 0.72 vs 0.75 K), although it no longer sees the measured valve. Its building means
  beat persistence at 6 h and 24 h (not every zone: UMAR 273 at 24 h); at 1 h UMAR persistence is better.
- **Valve**: the controller does **not** predict the valve well. On test it is worse than simply
  holding the valve at its start value in DFAB (6 of 7 zones) and SolAce, and level in UMAR. The valve
  changes slowly, and a P law on the measured temperature catches its direction more than its timing.
  The closed-loop temperature is still good because the heavy buildings filter the valve.
- **Every zone selected P**; PI never won on validation. The integral and anti-windup behaviour is
  therefore validated on synthetic data only (unit tests), not exercised by the selected real models.
- **SolAce and UMAR gains are very small** (kp 0.04–0.14 per K, bias 0.26–0.41): the valve there
  mostly does not follow the zone temperature. DFAB's are 0.68–1.05 per K except zone 476 (0.10).
- **Stability and plausibility**: all 12 controllers pass (gain positive, none at an upper bound,
  spectral radius 0.980–0.999 < 1). A radius near 1 means a slow loop (the heavy mass), not an
  unstable one.

**Setpoint evidence** (valve replay where the setpoint is at least 1 K from its training median;
"consistent" if the measured setpoint predicts the valve at least 2 % better than a fitted constant
reference, "not consistent" if 2 % worse, otherwise inconclusive; at least one day of such steps):
- **DFAB: consistent in all 7 zones on validation, 6 of 7 on test** (zone 472 not consistent on test).
  The valves respond to the recorded `zone_setpoint` as a room setpoint would. This is **evidence,
  not confirmation**: the meaning of DFAB's setpoint is still unconfirmed, and setpoint what-ifs for
  DFAB keep a stated assumption.
- SolAce: mixed (living not consistent / inconclusive; office consistent / not consistent). UMAR:
  mixed (272 consistent; 273 not; 274 flips between splits). No conclusion for either building.
- Departure counts are run-steps (overlapping 24-h runs every hour count a step up to 24 times).

**DFAB HVAC thermal power** (pooled selected; per-zone pinned two zones at C = 0, implausible):
C = 5.08 kWh/K, p0 = 0.39 kW.

| Measure | Validation | Test |
| --- | --- | --- |
| 15-min power RMSE (kW): model from measured valves / weather-only | 0.79 / 0.89 | 0.96 / 1.01 |
| 24-h thermal energy, meter mean (kWh) | 32.2 | 25.2 |
| 24-h energy RMSE (kWh): model, closed-loop valves | 10.0 | 15.2 |
| … model, measured valves | 12.1 | 15.5 |
| … yesterday's measured energy | 10.0 | **9.8** |
| … weather-only regression | 10.9 | 14.1 |
| Runs | 7,349 | 5,768 |

The power model beats the weather-only regression for 15-min power, but its **24-h energy is worse
than "same as yesterday" on test** (15.2 vs 9.8 kWh, bias +5.7 kWh: it over-predicts the lower-demand
test year). DFAB energy figures from the twin are therefore indicative only.

### 9.5 Extrapolated interventions (validation runs; no ground truth)

24-h closed-loop runs on the validation year, each intervention against the unchanged closed loop.
These are **model extrapolations**; only their direction is checked.

| Building | Setpoint 1 K towards less HVAC: mean ΔT heating / cooling (K), Δ valve heat | Valve halved: Δ valve heat | Valve closed: mean ΔT heating / cooling (K) | Direction right (share of runs) |
| --- | --- | --- | --- | --- |
| DFAB (7 zones) | −0.03 to −0.15 / +0.003 to +0.025, −19 to −50 % | −47 to −49 % | −0.04 to −0.19 / +0.13 to +0.25 | 0.97–0.99 |
| SolAce (2) | −0.03 to −0.04 / +0.02 to +0.03, −18 to −26 % | −49 % | −0.08 to −0.20 / +0.10 to +0.14 | 0.96–0.98 |
| UMAR (3) | −0.03 to −0.05 / +0.01 to +0.04, −13 to −22 % | −48 to −49 % | −0.11 to −0.39 / +0.06 to +0.33 | 0.96–0.97 |

DFAB building energy (pooled power model): setpoint 1 K −10.2 kWh per day, valve halved −13.5 kWh,
valve closed −21.4 kWh (against 32 kWh measured), right direction in 92 %, 91 % and 86 % of runs.

- **Small temperature effects within 24 h**: in these 2R2C models the valve heat goes into a slow
  thermal mass (time constants of 250–950 h), so a 1 K setpoint change moves the air temperature by
  only 0.03–0.15 K in a day while the valve heat drops by 13–50 %. Plausible for slab-heated buildings
  over one day, but unverified.
- **Wrong-direction runs** (1–14 %): runs that cross the heating/cooling switch-over (the setpoint
  shift follows the mode at the run start) and, for DFAB energy, the constant p0 (0.39 kW) that stays
  when the valves close, so a closed valve can show more |P| than a near-balanced baseline.
- Because the SolAce and UMAR controllers barely follow the temperature, their setpoint what-ifs mostly
  reflect the bias, not a control response; they should not be used for setpoint decisions.

### 9.6 Reproducibility

| Building | Control model | Version | Thermal model (frozen) | Test scored |
| --- | --- | --- | --- | --- |
| DFAB | d95588f5-1d8c-4bee-8470-32ba045fdf4b | pi-20261209094758-69152945 | 2445844f… | 2026-12-09 09:48:39 UTC |
| UMAR | 248984f2-1f08-45f9-8449-402fcfb83653 | pi-20261209094805-d138ebeb | cc35eef7… | 2026-12-09 09:48:42 UTC |
| SolAce | 598114c4-6e22-482e-a56c-16a3507b4e94 | pi-20261209094724-5bb6b2ed | 3ee761f4… | 2026-12-09 09:48:43 UTC |

Deterministic fits (no random seeds); 5–17 s per building on the laptop. Commands:

```
./infrastructure/scripts/run-ml.sh twin twin.experiments control-train --building b-dfab
./infrastructure/scripts/run-ml.sh twin twin.experiments control-test --building b-dfab    # refused a second time
./infrastructure/scripts/run-ml.sh twin twin.experiments control-table --building b-dfab
```

Through the API: `POST /v1/models/train` with `"algorithm": "pi"` and optional
`config.thermal_model_id` / `config.structures` (no contract change: `config` is module-specific).

### 9.7 Milestone-2 limitations

1. **No intervention ground truth**: what-if sizes are extrapolations; accuracy of interventions is
   unknown. BOPTEST (deferred) or a real setpoint experiment would be needed.
2. **DFAB setpoint meaning unconfirmed**: the valve evidence is consistent with a room setpoint, not
   proof.
3. **Valve prediction is weak** (worse than valve persistence on test in DFAB and SolAce); the
   controller is a P law on air temperature, without valve dynamics, schedules or supply temperature.
4. **SolAce and UMAR controllers have near-zero gains**: their what-ifs show the bias, not control.
5. **PI and anti-windup are validated only on synthetic data**; no real zone selected PI.
6. **DFAB 24-h energy** from the twin is worse than yesterday's energy on test; the power model is a
   single effective capacity plus a constant offset, which also stays when valves close.
7. **Thermal power only** (`HVAC_THERMAL`); no electricity, cost or CO2 without an explicit COP
   assumption. UMAR and SolAce: `UNAVAILABLE`.
8. Integral state from the start valve is ambiguous when the valve starts saturated.
9. Mode from the outdoor running mean only; runs crossing the switch-over keep the start mode's
   setpoint shift.
10. Control models are not activated (one ACTIVE model per module and building). Milestone 3 selects
    models by explicit ids (section 9.9), never by the ACTIVE flag of a control model.

### 9.8 Review before milestone 3 (2026-12-09)

A read-only review after the test scoring. Its analyses used training and validation rows only (no
test rows loaded) and saved nothing; the models above are unchanged. Approved by the project owner
with the limitations of 9.7; no model was refitted as a result.

**Controller (P selected everywhere; PI fitted for comparison).**
- Gain sign: right in all 24 fits (sign fixed by the mode, gains bounded at 0); none on a bound.
- Stability: largest eigenvalue of the linearised loop 0.980–0.999 for the selected P controllers,
  0.998–0.99999 for the PI fits, in heating and cooling. Eigenvalue angles 0.000–0.024 rad: no
  oscillatory modes. The saturated valve and the open-loop-stable thermal model keep every run
  bounded (simulated air temperature 17.5–33.7 °C on validation).
- Weak margin: SolAce office's PI fit has radius 0.99999 (passes the < 1 check; effectively marginal).
  Not selected. A stability margin would be a reasonable later addition.
- Integral: anti-windup, mode reset and start state are validated on synthetic data only; the real PI
  fits have integral times of 10–98 h or no integral, and none was selected.
- Steady-state offset to hold the zone's mean valve: DFAB 0.3–0.6 K (zone 476: 3.1 K), a plausible
  proportional thermostat; UMAR −1.6 to −3.1 K and SolAce −0.4 to +0.9 K with gains of 0.04–0.14 per K,
  so a 1 K setpoint change moves their valve by 4–14 %.
- Part of the closed loop's 24-h advantage over the open loop is feedback correcting the thermal
  model's drift, not evidence that the valve law is right.
- Valve dynamics: measured valves move slowly (DFAB closed for 9–16 h at a time; SolAce nearly
  continuous). A diagnostic first-order valve lag (time constant 2.4–28 h, fitted on training) beat
  valve persistence on validation in every zone, without improving 24-h air temperature. **The twin's
  valve reacts at once to an action; real valves take hours. Within-day intervention effects are
  likely overstated in timing.** Not adopted in milestone 2. *(Reinterpreted 2026-12-11, section 12.3:
  the measured valve signal stays open or shut for hours, but the actuators are on/off and respond to a
  setpoint step within about 2 h. The multi-hour behaviour is the thermostat cycling against a slow slab,
  not a slow valve, and its timing is not validated by any model here.)*

**DFAB HVAC power (P = 5.08 kWh/K × valve heat + 0.39 kW).**
- With every DFAB valve closed (19 % of training and validation steps) the meter reads 0.03 kW on
  average (median 0); the model adds the 0.39 kW offset anyway. The offset absorbs a seasonal error
  (under-prediction 0.3–0.6 kW in winter, over-prediction 0.3–0.7 kW in spring) that comes from
  different heat per valve opening in heating and cooling.
- Extrapolation risks (energy is the sum of |P|; C q is the valve term, p0 = 0.39 kW):
  (1) **heating differences are unaffected**: (C q + p0) − p0 = C q, so the offset cancels between a
  baseline and an intervention run; (2) **cooling differences are biased**: |C q + p0| − p0 = |C q| − 2 p0
  while |C q| ≥ p0, so a cooling saving is understated by up to 2 p0 = 0.77 kW (about 18.6 kWh/day) and
  changes sign when |C q| < p0 (86 % right direction for HVAC_OFF); (3) **absolute energy and peak** carry
  the offset in both runs (about +9.3 kWh/day in heating), which dilutes percentage changes; (4) daily
  energy carries the seasonal bias and is worse than yesterday's energy on test.
- A diagnostic with separate heating and cooling capacities and no offset (6.72 / 3.91 kWh/K, fitted on
  training) gave validation RMSE 0.753 kW (selected model 0.786) and zero power with valves closed.
  Not adopted in milestone 2; a candidate for later work.

### 9.9 Scenario scope for milestone 3 (approved rules)

- **Model selection by explicit ids.** A scenario names (or resolves to) a thermal model id and a
  controller model id (the DFAB power model lives in the controller model), checked to belong
  together (`thermal_model_id`) and to the building; never the single-ACTIVE flag of a control model.
- **Supported buildings and zones** (all intervention outcomes are extrapolations):

| Building | Zones | HVAC_REDUCE / HVAC_OFF | SET_SETPOINT | Energy |
| --- | --- | --- | --- | --- |
| DFAB | 371, 472, 474, 476, 571, 573, 574 | temperature and energy | **assumption-dependent** (setpoint meaning unconfirmed) | HVAC_THERMAL (offset caveat for milestone-2 models; none for milestone 2.1, section 10) |
| SolAce | living, office | temperature only | **not usable** (near-zero gain) | UNAVAILABLE |
| UMAR | 272, 273, 274 | temperature only, weak (thermal model no better than persistence at 1 h and 24 h) | **not usable** | UNAVAILABLE |
| UMAR | 275, 276 | excluded (implausible thermal models) | excluded | — |
| ROBOD | all | excluded | excluded | — |

- Every scenario result keeps measured, fitted, synthetic and extrapolated results apart, and states
  that no intervention accuracy is known (no intervention ground truth).

## 10. Milestone 2.1: valve lag and offset-free DFAB power

**Why, and what was known when.** The milestone-2 review (9.8) found two model issues with training
and validation data only: the twin's valve reacts at once while real valves lag by hours, and the DFAB
power offset (0.39 kW) is not physical (the meter reads ~0 kW with every valve closed). (Section 12.3,
2026-12-11: the fitted lag is a statistical relaxation towards the controller's command, not a measured
actuator response.) **The milestone-2
test results had already been seen when these fixes were proposed**; the fixes rest on training and
validation evidence, the rules below were fixed in code before any milestone-2.1 fit, and the
milestone-2.1 models were test-scored once, next to (not instead of) the milestone-2 models.

**Frozen.** The milestone-1 thermal models and the three milestone-2 control models are unchanged:
their metrics, statuses, test stamps and artefact hashes are byte-identical before and after
milestone-2.1 training and test scoring. Milestone-2 training is reproducible with
`config.protocol = "m2"`: re-running it in memory reproduced all 866 stored validation metrics exactly.

### 10.1 Changes (`twin/control.py`, `twin/control_training.py`; protocol `m2.1`, the default)

- **Valve lag.** The delivered valve follows the controller's command with a first-order lag,
  u[k] = u[k−1] + α (clip(v[k], 0, 1) − u[k−1]), α ∈ [0.005, 1] (time constant −0.25 h / ln(1 − α)),
  starting from the measured valve at the run start (the convention of the integral state and of valve
  persistence). α = 1 is the milestone-2 instant valve exactly (tested). Anti-windup acts on the command.
  Interventions act on the delivered heat (HVAC_REDUCE scales it, HVAC_OFF removes it); the valve state
  keeps following the controller.
- **Lag rule** (fixed before fitting): the instant structure (P or PI) is chosen exactly as in milestone 2;
  its lag variant is fitted on train and selected only if plausible (α not on its lower bound, loop
  stable), its validation valve-replay RMSE is ≥ 2 % lower and its closed-loop temperature criterion is
  ≤ 2 % higher. The linearised stability check includes the valve state.
- **Offset-free power ('split').** P = C_heat · H_heat + C_cool · H_cool, with H the summed valve heat of
  zones heating (cooling) per hour, no constant. **Power rule** (fixed before fitting): a power model
  is plausible only if no capacity is pinned at zero and its power with every valve closed is within
  0.1 kW of zero; 'split' unless 'pooled' is ≥ 2 % better. The milestone-2 'pooled' model (0.39 kW with
  valves closed) is kept as the comparison and is implausible under this rule.
- Found while testing: with measured temperatures carrying sensor noise, a short lag can win the valve
  rule as a noise filter (synthetic: 0.05 K noise on instant valves). The real DFAB and SolAce lags
  (2.5–27 h) are far longer than such filtering.

### 10.2 Results (test year scored once; validation where stated)

Per zone: structure, fitted valve time constant (h, whether selected or not), lag selected, gain kp,
setpoint evidence (validation / test), valve replay RMSE (milestone 2.1 / instant controller / valve
persistence) on validation and on test, 24-h air temperature RMSE on test (milestone 2.1 / instant /
open loop):

| Zone | Ctrl | τ valve (h) | Lag | kp | Setpoint evidence | Valve val | Valve test | T 24 h test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| z-dfab-371 | P + lag | 3.0 | yes | 1.04 | consistent / consistent | 0.30 / 0.33 / 0.32 | 0.45 / 0.49 / 0.27 | 0.87 / 0.87 / 0.89 |
| z-dfab-472 | P + lag | 9.8 | yes | 0.83 | consistent / not_consistent | 0.30 / 0.33 / 0.36 | 0.32 / 0.42 / 0.28 | 0.66 / 0.66 / 0.67 |
| z-dfab-474 | P + lag | 3.2 | yes | 1.21 | consistent / consistent | 0.32 / 0.34 / 0.40 | 0.40 / 0.44 / 0.33 | 0.66 / 0.65 / 0.70 |
| z-dfab-476 | P + lag | 9.4 | yes | 0.10 | consistent / consistent | 0.31 / 0.37 / 0.32 | 0.24 / 0.28 / 0.26 | 0.70 / 0.69 / 0.71 |
| z-dfab-571 | P + lag | 2.5 | yes | 1.13 | consistent / consistent | 0.30 / 0.32 / 0.42 | 0.23 / 0.25 / 0.33 | 0.73 / 0.73 / 0.77 |
| z-dfab-573 | P + lag | 14.9 | yes | 1.33 | consistent / inconclusive | 0.32 / 0.35 / 0.38 | 0.33 / 0.45 / 0.33 | 0.72 / 0.71 / 0.74 |
| z-dfab-574 | P | 5.7 | no | 1.05 | consistent / consistent | 0.31 / 0.31 / 0.35 | 0.37 / 0.37 / 0.30 | 0.72 / 0.72 / 0.81 |
| z-solace-living | P + lag | 27.3 | yes | 1.04 | consistent / inconclusive | 0.25 / 0.36 / 0.28 | 0.26 / 0.33 / 0.25 | 1.05 / 1.03 / 1.08 |
| z-solace-office | P + lag | 15.1 | yes | 0.02 | inconclusive / inconclusive | 0.32 / 0.36 / 0.36 | 0.31 / 0.41 / 0.33 | 1.19 / 1.14 / 1.18 |
| z-umar-272 | P | 0.0 | no | 0.05 | consistent / consistent | 0.39 / 0.39 / 0.51 | 0.41 / 0.41 / 0.44 | 1.28 / 1.28 / 1.43 |
| z-umar-273 | P | 11.9 | no | 0.04 | not_consistent / not_consistent | 0.33 / 0.33 / 0.33 | 0.37 / 0.37 / 0.30 | 1.62 / 1.62 / 1.67 |
| z-umar-274 | P | 0.1 | no | 0.10 | not_consistent / consistent | 0.40 / 0.40 / 0.49 | 0.42 / 0.42 / 0.45 | 1.37 / 1.37 / 1.39 |

| Building (test) | Valve RMSE: M2.1 / instant (M2) / persistence | 24-h T RMSE: M2.1 / M2 / open loop |
| --- | --- | --- |
| DFAB | 0.33 / 0.39 / **0.30** | 0.724 / **0.720** / 0.755 |
| SolAce | **0.28** / 0.37 / 0.29 | 1.125 / **1.085** / 1.128 |
| UMAR | unchanged (no lag selected) | 1.424 / 1.424 / 1.498 |

- **Valve**: the lag cuts the valve error by 15 % (DFAB) and 23 % (SolAce) on test. SolAce now beats valve
  persistence; DFAB still does not (0.33 vs 0.30). UMAR's lags were not selected (two fits converged to an
  instant valve).
- **Temperature**: the lag does not improve it (DFAB 24 h 0.724 vs 0.720 K; SolAce 1.125 vs 1.085 K, 3.6 %
  worse). The closed loop still beats the open loop at 24 h in every building.
- **SolAce living** now has a real gain (kp 1.04 per K, valve time constant 27 h; milestone 2: 0.14); SolAce
  office keeps a near-zero gain (0.02). Setpoint evidence changed for SolAce (living consistent /
  inconclusive; office inconclusive) and stays empirical.

**DFAB HVAC thermal power ('split', no offset)**: C_heat 6.72, C_cool 3.91 kWh/K; 0 kW with valves closed.

| Measure (DFAB) | M2.1 validation | M2.1 test | M2 test |
| --- | --- | --- | --- |
| 15-min power RMSE (kW): model / weather-only | 0.75 / 0.89 | 0.94 / 1.01 | 0.96 / 1.01 |
| 24-h energy RMSE (kWh): model, closed-loop valves | 10.0 | **13.8** (bias +2.5) | 15.2 (bias +5.7) |
| … model, measured valves | 11.9 | 14.8 | 15.5 |
| … yesterday's measured energy | 10.0 | **9.8** | 9.8 |
| … weather-only regression | 10.9 | 14.1 | 14.1 |

The 24-h energy improves (15.2 → 13.8 kWh) but is **still worse than yesterday's energy on test**;
DFAB energy from the twin remains indicative. The model under-predicts winter power (validation bias
−0.15 kW overall; unobserved supply temperature).

### 10.3 Extrapolated interventions (validation runs; no ground truth)

| Building | Setpoint 1 K: ΔT heating / cooling (K), Δ valve heat | Valve halved: Δ heat | Valve closed: ΔT heating / cooling (K) | Direction right |
| --- | --- | --- | --- | --- |
| DFAB | −0.01 to −0.15 / +0.002 to +0.012, −12 to −52 % | −47 to −50 % | −0.04 to −0.19 / +0.13 to +0.25 | 0.97–0.99 |
| SolAce | −0.003 to −0.014 / +0.002 to +0.010, −2 to −21 % | −50 % | −0.05 to −0.22 / +0.12 to +0.14 | 0.96–0.99 |
| UMAR | as milestone 2 | | | 0.96–0.97 |

DFAB building energy: setpoint 1 K −12.5 kWh per day, valve halved −14.5, valve closed −30.3 (milestone 2:
−10.2, −13.5, −21.4); right direction in 98 %, 100 % and 100 % of runs (milestone 2: 92, 91, 86 %). The
offset no longer biases cooling differences. With the lag, SolAce setpoint effects within 24 h shrink to
almost nothing (the living valve needs ~27 h to respond).

### 10.4 Reproducibility

| Building | Milestone-2.1 control model | Version | Thermal model (frozen) | Test scored |
| --- | --- | --- | --- | --- |
| DFAB | 90c0fa5c-c8f2-4d9a-a058-afec4e15f82c | pi-20261209104457-4f10aaba | 2445844f… | 2026-12-09 10:45:34 UTC |
| UMAR | 6688670c-a694-4e4b-be07-a72d8767e8e6 | pi-20261209104505-5f057120 | cc35eef7… | 2026-12-09 10:45:37 UTC |
| SolAce | 13ce60bb-7d45-4d6b-840e-1cc48479e562 | pi-20261209104436-60b834d6 | 3ee761f4… | 2026-12-09 10:45:38 UTC |

Same commands as 9.6 (`control-train` now defaults to protocol m2.1; `config.protocol = "m2"`
reproduces milestone 2). The milestone-2 models of 9.6 stay READY with their test results.

### 10.5 Milestone-2.1 limitations

1. The fixes were proposed after the milestone-2 test results were seen (disclosed above).
2. DFAB valve prediction still worse than valve persistence on test (0.33 vs 0.30); UMAR unchanged.
3. The lag does not improve air temperature (SolAce 24 h 3.6 % worse on test).
4. A short lag can be a sensor-noise filter rather than valve dynamics.
5. DFAB 24-h energy still worse than yesterday's energy on test; winter under-prediction remains.
6. Thermal-mass heat left at the horizon end is not yet reported (milestone 3).
7. All milestone-2 limitations not named here still hold (no intervention ground truth, DFAB setpoint
   meaning unconfirmed, SolAce office and UMAR near-zero gains, ROBOD and UMAR 275/276 excluded).

## 11. Milestone 3: scenario engine

Approved design (review of 2026-12-10, all eleven decisions as recommended): a scenario names a
thermal-controller **pairing**; baseline and intervention run the same closed loop on identical
inputs and starting state; DFAB energy and peak from the offset-free power model (HVAC_THERMAL),
SolAce and UMAR energy and peak null (UNAVAILABLE); comfort through S2's API only (503 when S2 is
down); stored heat reported at the horizon end; requests, model versions and a SHA-256 input hash
stored; horizons over 24 h out of distribution; no intervention accuracy claimed. Engine and CLI in
milestone 3; HTTP endpoints and batch in milestone 4. Built in stages, each reviewed before the next.

### 11.1 Stage 1: model pairings, migration V10 and CLI

**Migration V10** (`infrastructure/database/migrations/V10__twin_scenarios.sql`, additive; V1–V9 unchanged):

- `twin.model_pairing`: building, thermal model id (FK `twin.twin_model`), control model id (FK
  `ml.model`), status DRAFT / ACTIVE / RETIRED (at most one ACTIVE per building, partial unique index),
  protocol, composed scope and envelope, last check report. A trigger refuses models of another building,
  a controller fitted against another thermal model, a change of a pairing's models, and an ACTIVE
  pairing whose models are not both test-scored and usable.
- Backfill: one DRAFT pairing per existing control model and the thermal model it records
  (`metrics.thermal_model_id`), with ids derived from the two model ids (md5), so every database gets
  the same ids. Nothing is activated by the migration.
- `twin.scenario` gains `pairing_id`, `request`, `inputs_sha256`, `engine_version`; a composite key keeps
  `twin_model_id` equal to the pairing's thermal model; a scenario with a pairing must store its request,
  hash and engine version. `twin.scenario_result.energy_kwh` / `peak_kw` become nullable, with
  `energy_basis` (null energy only when UNAVAILABLE) and `stored_heat`.
- `bm_r_twin` loses its unused read access to S2's schema `occ` (decision 11).

**Pairing rules** (`twin/pairing.py`): create (explicit ids; same building; controller fitted against this
thermal model, in its metrics and its bundle; artefact hashes verified; ROBOD excluded) → compose (scope
and training-split envelope; DRAFT only) → validate → activate (both models test-scored, composed; a
second ACTIVE pairing is refused unless replaced explicitly, in one transaction) → retire. Pairings only
read model rows; no model is retrained, rescored or changed. Scope follows 9.9: zones need a plausible
thermal model and controller; NO_ACTION / HVAC_REDUCE / HVAC_OFF; SET_SETPOINT only for DFAB
(assumption-dependent); SCHEDULE_SHIFT unsupported.

**Local database** (V10 applied by Flyway on 2026-12-10; every `ml.model` row (462) and `twin.twin_model`
row (6) byte-identical before and after migration, composition and activation):

| Building | ACTIVE pairing (M2.1) | DRAFT (M2, comparison) | Supported zones | Excluded | SET_SETPOINT | Energy |
| --- | --- | --- | --- | --- | --- | --- |
| DFAB | 0ecb5982-fe7d-5d44-2030-433d52637ff1 | 60818daf-49b8-1122-6de3-7135ae49f103 | 371, 472, 474, 476, 571, 573, 574 | — | assumption-dependent | HVAC_THERMAL ('split'; M2 DRAFT: 'pooled', 0.387 kW offset caveat) |
| SolAce | d8313693-e5ab-e527-0184-4e045c9974af | 77ff17fb-6256-6968-0486-038ce30692ef | living, office | — | unsupported | UNAVAILABLE |
| UMAR | dabf6ada-5e85-2f77-371b-0379df30d133 | 8fbe3406-ccf2-eca6-57fa-4e0f1494b1c7 | 272, 273, 274 | 275, 276 (implausible thermal models) | unsupported | UNAVAILABLE |

Envelopes cover the training split only (2019-07-01 to 2021-07-01). **Finding for stage 3:** the longest
closed-valve run in training is 9–18 days per zone (217–435 h; summer and no-demand periods), so a closed
valve as such is not out of distribution. The approved rule "HVAC_OFF / HVAC_REDUCE longer than 6 h is
always out of distribution" is kept for now; stage 3 should check it against closed-valve runs while the
zone would demand heat or cooling, and any change will be put up for approval.

Tests (12 new; 63 S4 in all): V10 on a clean database and on a database migrated to V9 with model rows
(backfill, no model row changed, old scenario kept); database refusals (other building, other thermal
model, wrong kind, unscored ACTIVE, second ACTIVE, changed models, inconsistent scenario pairing, untyped
null energy); no `occ` access for the twin login; Python errors; scope and training-only envelope; DFAB
setpoint policy; activation rules with M1/M2/M2.1 rows byte-identical; rollback of a failed replacement;
backfill id rule; the CLI.

## 12. Diagnostic review and corrections (2026-12-10, recorded 2026-12-11)

A read-only review of the milestone-1, 2 and 2.1 models, done before milestone 3 continues. **Provenance:**
training and validation rows only (the data loaded ended 2022-06-30 23:45 UTC; no test-year row was read).
No model was refitted, rescored or changed, and nothing was written to the database. The diagnostic scripts
are not archived in the repository, so **every number in this section is a diagnostic, not a stored
result**. Step R1 (section 13) re-implements the metrics in tested code, and no number here is used for
model selection before that. The test-year figures quoted are the results already stored for M2 and M2.1.

### 12.1 Corrections to earlier descriptions

- **SolAce and UMAR have HVAC meters.** Ingestion stores them as `heating_power` and `cooling_power`
  (unsigned kW). Heating is high in winter and cooling in summer, and both exceed 0.1 kW at the same time in
  0.01 % (SolAce) and 0.7 % (UMAR) of steps. The NEST metadata `Type` labels of UMAR's two meters are
  swapped, but the seasonal pattern confirms the column names. With every modelled valve closed, both
  meters read about 0 kW: SolAce with its 2 zones closed, UMAR only with all 5 rooms closed (272–276, two
  of them excluded from the twin). The twin reads only `hvac_power`, so SolAce and UMAR have no power
  model and their energy is `UNAVAILABLE`. That rule stands until a change is approved (section 13.5, R5).
- **Valves are on/off (DFAB, UMAR) or modulating (SolAce).**
  - Per the NEST metadata ("[0/1]"), each DFAB and UMAR valve is open or shut. The 15-min value is the
    share of the interval the zone's valves were open: multiples of 1/15 per valve, averaged over 1–7 valves.
  - 75–85 % of DFAB readings are exactly 0 or 1.
  - SolAce valves report a percentage, and 61 % of readings lie between 0 and 1.
  - So the twin's "valve opening" is an open-time fraction, not a valve position.
- **Measured meter power and modelled HVAC power are different quantities.**
  - `hvac_power` (DFAB) is **measured**: building-level, signed, heating positive. It is never a model input.
  - The power model's P is **fitted**: computed from valve heat and scored against the meter. In a
    what-if run P is **extrapolated**.
  - Energy is the sum of |P|·Δt (heat delivered plus heat removed): `HVAC_THERMAL`, never electricity,
    cost or CO2.
  - Each scenario output must say which of these it is.

### 12.2 DFAB power model: limitations

- **Milestone 2, 'pooled'** (P = 5.08 kWh/K × valve heat + 0.39 kW; DRAFT comparison pairing only).
  - The 0.39 kW offset is not physical: with every valve closed (19 % of steps) the meter reads 0.03 kW on
    average, median 0.
  - Heating differences between a baseline and an intervention are unaffected, because the offset cancels.
  - **Cooling savings are understated by up to 2 × 0.39 kW** (about 18.6 kWh/day), and their sign flips
    when the modelled cooling power is below 0.39 kW (14 % wrong-direction HVAC_OFF runs).
  - Absolute energy and peak carry the offset in both runs (about +9.3 kWh/day in heating).
  - M2 energy and peak must not be used for cooling decisions.
- **Milestone 2.1, 'split'** (C_heat 6.72, C_cool 3.91 kWh/K; no offset; 0 kW with valves closed;
  ACTIVE pairing). Diagnostics on the validation year, from measured valves:
  - **Seasonal bias:** winter (DJF) −0.46 kW, spring +0.08, summer +0.24, autumn −0.47.
  - **Heat per open valve rises in the cold:** 0.11 kW per valve when the 24-h outdoor running mean is
    12–16 °C, 0.20 kW at 8–12 °C, 0.26 kW below 0 °C. This is consistent with a supply-temperature heating
    curve. The model takes its dependence on outdoor temperature from the thermal model, which was fitted
    to temperatures, not power.
  - **Autumn under-prediction is not explained by outdoor temperature.** Hypotheses: the slab's charge
    state at the start of the heating season, or the supply-temperature schedule. Supply and return
    temperatures and flow are not in the dataset.
  - **Daily energy:** worse than "yesterday's measured energy": test 13.8 vs 9.8 kWh (stored), validation
    calendar days 12.1 vs 10.8 kWh (diagnostic). Yesterday's energy uses the measured previous day, which
    the twin never sees. The test year needed less heat (25 vs 32 kWh/day).
  - The meter follows the valves with no time shift: correlation between |P| and open valves is 0.61 at
    lags 0 and 1 step.

### 12.3 Valve dynamics: what the models represent and what they do not

- **Milestone 2:** the valve follows a proportional law at once (instant). **Milestone 2.1:** the valve
  relaxes towards that command with a first-order lag; fitted time constants are 2.5–27 h.
- **The measured signal persists for hours.** DFAB valves typically stay shut for 9–16 h at a time. The
  instant M2 law does not reproduce this; it switches whenever the temperature error crosses its band.
- **The persistence is not actuator travel.**
  - The valves are on/off actuators.
  - In 52 clean DFAB setpoint steps (at least 1 K, setpoint stable before and after), the mean valve
    opening changed within the first 2 h in the requested direction in 6 of 7 zones for "more HVAC" steps
    (+0.26 to +0.71) and in 4 of 7 for "less HVAC" steps.
  - Mean opening against temperature error is an S-curve: about 0.1 below −1 K, 0.6 at 0–0.5 K and 0.9
    above 1 K. That is a thermostat cycling against a slow slab.
- **M2.1's lag is a statistical relaxation**, not a measured valve response.
  - Its time constant is weakly identified. For zone 474, training error stays within 4 % for any time
    constant from 0.4 to 4.9 h, and the gain shifts with it (1.02 to 1.26 per K).
  - It improves valve error because the prediction starts from the measured valve and moves slowly towards
    the controller's average.
- **Temperature cannot identify valve timing.** In all 12 zones, the measured valve replaced by its 24-h
  mean, held flat, reproduces the 24-h open-loop temperature error to within 0.003 K. Within 24 h the
  zone temperature responds to the total valve heat, not to when it is delivered. A lag therefore cannot
  improve temperature, and fitting it jointly with the thermal model would not identify it.
- **The heating/cooling mode is wrong part of the time.** The mode, taken from the frozen thermal model's
  switch-over temperature, disagrees with the measured meter sign in 7–9 % of DFAB steps, 6–11 % for
  SolAce and 4–6 % for UMAR.
- **Valve error depends on the metric.**
  - On the existing metric (all-step valve error over 24-h runs), M2.1 beats valve persistence on
    validation in all 7 DFAB zones (0.30–0.32 vs 0.32–0.42), but not on test (0.33 vs 0.30, stored).
  - Test-year persistence is easier in every zone (0.26–0.33). The degradation is concentrated in zones
    371 (0.30 to 0.45), 474 and 574.
  - Why the test year differs was not examined: the test year is not inspected.
  - On the 24-h mean opening, M2.1 beats persistence on validation in all 7 zones (0.19–0.24 vs 0.24–0.31).
    This metric was defined after the fact, which is why section 13 fixes it in advance.

### 12.4 Effect on scenario results

- **Energy differences.**
  - They depend mainly on the mean valve opening over the action window. Temperature data check it only
    in aggregate, and no intervention has ground truth.
  - DFAB kWh differences carry the seasonal bias of 12.2. In winter, absolute savings from the M2.1 model
    are probably understated, because heat per opening is under-predicted.
  - Percentage changes are less affected than absolute kWh, since the power model is proportional to valve heat.
  - M2 (pooled) cooling differences are biased by the offset.
- **Timing.**
  - The M2 instant law starts saving at the first step of an action and recovers at once when it ends.
  - The M2.1 relaxation spreads both over its fitted time constant.
  - Measured valves respond within about 2 h, so the truth probably lies between the two. Neither is validated.
- **Rebound peaks.**
  - When HVAC_OFF or HVAC_REDUCE ends, the zone has drifted, so the controller commands a large opening.
  - M2 jumps in one step, giving a sharp rebound at the end of the window. M2.1 gives a lower, later
    rebound spread over its time constant.
  - Real on/off valves of several zones may switch together, which a mean-opening model smooths out, so
    15-min peaks may be understated.
  - `peak_kw` and any rebound figure are **indicative extrapolations**. Their size and timing are not
    validated.
- **Temperature and comfort.**
  - Over 24 h, temperature responds to total heat, so it is less sensitive to valve timing than power
    peaks are. Within-day comfort timing (for example the hour a zone falls below a limit) inherits the
    timing uncertainty.
- **No intervention accuracy is known.** The data hold no setpoint experiments or HVAC reductions. Every
  what-if output is an extrapolation, checked only for direction.

### 12.5 Other findings (for the remediation plan)

- **SolAce controllers.** Mode errors are the main cause of the weak office controller: with a mode taken
  from the meter (past 24 h), valve error drops from 0.288 to 0.236 (persistence 0.364). The office gain
  stays small (0.32 per K).
- **UMAR controllers** are probably not identifiable from the available signals.
  - Setpoints follow a schedule: changes at 05, 08, 16 and 23 local time; 16, 24 and 28 °C depending on month.
  - The valve moves only 0.1–0.4 after setpoint steps of 1–8 K (94–183 steps per zone).
  - The gain stays at 0.09–0.17 per K even with the meter's mode.
  - All available features explain at most a third of the valve's variance.
  - Windows are open 5–11 % of the time; in zone 273, 6-h runs with a window opening have 2.35 K error
    against 1.57 K without.
  - Gains are not to be inflated to improve fit.
- **DFAB setpoint meaning.**
  - The metadata says "Temperature setpoint room NNN [°C]"; the entry for room 371 says "room 272", a copy
    error. Values are mostly 22 °C, plus 16 °C (setback-like) and 25–30 °C (summer). Changes occur at
    irregular hours.
  - The step study (12.3) and the S-curve are consistent with a room setpoint. That is correlation, not
    confirmation.
  - Confirmation needs Empa's control description or point list, the dataset authors' answer, or a planned
    setpoint step test. A response-delay analysis of the raw 1-min training and validation data would add
    evidence but not confirmation.
- **HVAC_OFF coverage.**
  - Closed-valve stretches are common in DFAB training: 233–387 per zone of at least 6 h, 47–72 of at least 24 h.
  - They are rare in cold weather: at a running mean below 8 °C, only 2–20 per zone last at least 24 h.
  - With the zone heating and at least 0.5 K below setpoint, there are only 1–16 stretches of at least 6 h.
  - On validation, DFAB has 579–1,161 full-day closed-valve runs per zone. Their 24-h open-loop
    temperature error is 0.51–0.88 K, against 0.58–0.82 K for runs with the valve open (zone 371 in cooling
    mode: 0.96 K).
  - A flat 6-h limit (decision 9) is stricter than the data need in mild weather and in summer, and laxer
    in cold weather under demand.

## 13. Milestone 2.2 remediation protocol (`m2.2`; fixed 2026-12-11, before any fit)

### 13.1 Status and scope

- **Fixed before fitting.** This protocol is written before any `m2.2` model is fitted. Steps R1–R7 have not
  started, and each needs approval. Changing a rule after fitting starts requires a dated amendment in this
  section that says what was known at the time.
- **Frozen models.** M1, M2 and M2.1 models, metrics, artefacts and test stamps stay frozen. New models are
  new `ml.model` rows that record `protocol = "m2.2"`, and they reach scenarios only through new DRAFT
  pairings. Supporting an `m2.2` model in a pairing requires `m2.2` to be added to both the application and
  the database protocol allow-lists through a reviewed code change and migration: `APPROVED_CONTROL_PROTOCOLS`
  in `twin/pairing.py`, and the checks added by migration V11, which only a new migration may change. Until
  then, the application refuses even DRAFT `m2.2` pairings, while the database independently prevents
  unapproved ACTIVE pairings, so `m2.2` models cannot be used through the current pairing workflow.

### 13.2 Data partitions

- **Training split** (2019-07-01 to 2021-07-01), divided into fold A (2019-07-01 to 2020-07-01) and fold B
  (2020-07-01 to 2021-07-01).
- **Training-year cross-validation.**
  - Fit on A and score on B; fit on B and score on A.
  - The cross-validation score is the mean of the two folds.
  - A run's targets lie inside its scoring fold. Warm-up may use earlier inputs, never targets.
  - Fitting on B and scoring on A is not a forward-in-time test, and the 2020 COVID-19 occupancy change
    falls in fold A. Both are disclosed with every result.
- **Selection** (structure, adoption of each change) uses cross-validation only.
- **Validation year** (2021-07-01 to 2022-07-01): a confirmation set. The selected candidate is refitted on
  the whole training split, then checked once against the thresholds of 13.5. If it fails, it is not
  adopted and not retuned.
- **Test year** (2022-07-01 to 2023-07-01): not read until the candidate is frozen (13.6).

### 13.3 Metrics (defined before fitting)

**Temperature**
- End-of-run MAE and RMSE at 1, 6 and 24 h.
- Closed-loop criterion: the mean of the three RMSEs, as in milestone 2.

**Valve (two co-primary metrics)**
- **V1, trajectory error:** RMSE over every step of 24-h runs. This is the existing valve-replay metric.
- **V2, average-opening error:** RMSE of the predicted against the measured 24-h mean opening per run.
- Reported, not selected on: 6-h block mean-opening RMSE (V3) and saturation shares.
- Any statement about valve prediction gives V1 and V2 together.

**Power (DFAB; SolAce only if R5 is approved)**
- **P1:** 15-min RMSE and bias, from measured valves.
- **P2:** seasonal mean bias in winter (DJF), spring (MAM), summer (JJA) and autumn (SON).
- **P3:** largest |P| with every valve closed.
- **P4:** 24-h |E| RMSE and bias, from closed-loop valves and from measured valves.
- **P5:** error of the 24-h peak, the largest 15-min |P| in each run. Reported only, never used to select.
- **P6:** smallest heat per opening over the training range of the outdoor running mean, per mode.

**What-if direction checks** stay checks of direction only, never accuracy.

### 13.4 Fair comparison

- **Same runs.** Every competing model is scored on the runs valid for all of them (the intersection),
  with 24-h runs starting every hour.
- **Same conditions.** Each run has the same start state (measured air temperature, mass warm-up, integral
  and valve state from the measured start valve), weather, setpoint, internal-gain term and, for what-if
  diagnostics, action windows.
- **Comparators**, each scored on those runs:
  - **persistence:** temperature held; valve held at its start value; daily energy equal to the previous
    local day's measured energy, which uses information the twin does not have, as stated with every
    comparison;
  - **M2.1:** the frozen model of the same building, loaded read-only and SHA-256 checked;
  - **for power:** the weather-only regression and the M2.1 'split' model.
- **Uncertainty.** 95 % intervals of differences come from a weekly-block bootstrap (1,000 resamples,
  seed 0). Results are given per zone and as building means with zones weighted equally.

### 13.5 Candidates and adoption thresholds (fixed now; percentages are relative to the comparator)

Only the candidates listed here are fitted. A new candidate needs an amendment first.

- **R2: mode from the meter.**
  - Mode at a run's start is the sign of the mean measured HVAC power over the previous 24 h: DFAB
    `hvac_power`; SolAce and UMAR heating minus cooling. It is held over the run.
  - Where the meter is missing, the switch-over mode is used and the share of runs that fall back is reported.
  - In what-if runs the plant's heating/cooling changeover is assumed unchanged by the action.
  - Adopted per building if cross-validated V1 is at least 2 % lower in at least two-thirds of zones and
    in the building mean, the closed-loop criterion is at most 2 % worse, and every plausibility check passes.
- **R3: valve dynamics.** Candidates: the instant structure and the first-order relaxation (renamed
  "relaxation", never described as an actuator lag).
  - The relaxation is fitted only if its time constant is identifiable: the time constants whose fold-mean
    training cost lies within 2 % of the minimum must span a factor of 3 or less.
  - It is adopted only if it is identifiable, beats valve persistence on cross-validated V2 by at least 5 %
    in at least two-thirds of zones and the building mean, is no more than 2 % worse than M2.1 on V1, and
    keeps the closed-loop criterion within 2 %.
  - Otherwise the instant structure is used.
- **R4: DFAB power with temperature-dependent heat per opening.**
  - Form: P = Σ_m (C_m0 + C_m1 (Trm − T_m)) H_m, with reference temperatures T_heat = 10 °C and
    T_cool = 20 °C and no constant term.
  - Adopted if cross-validated P1 RMSE is at least 2 % lower than 'split', the sum of the four |seasonal
    biases| is at least 25 % lower, P3 ≤ 0.1 kW, and heat per opening (P6) is ≥ 0 over the training range.
  - Daily energy is reported against yesterday's energy. The twin's energy is described as a forecast only
    if it beats yesterday's energy on test.
- **R5: SolAce power** (only if lifting the SolAce `UNAVAILABLE` energy rule is approved).
  - The 'split' form, fitted to the SolAce meters (heating minus cooling).
  - Adopted if cross-validated P1 is at least 10 % better than weather-only, |daily bias| is at most 10 % of
    mean daily |E|, and P3 ≤ 0.1 kW.
  - UMAR energy stays `UNAVAILABLE`: its meter also covers the excluded rooms 275 and 276.
- **R6: HVAC_OFF validity** (only if replacing decision 9 is approved; until then the 6-h rule stands).
  - Bands per zone, mode and 24-h outdoor running mean: below 0, 0–8, 8–16, 16–24 and 24 °C or above.
  - Supported duration: the longest D in {6, 12, 24, 48 h} for which training holds at least 5 closed-valve
    stretches (valve < 0.01 throughout) of at least D in that band.
  - On validation, a band with at least 20 closed 24-h runs keeps its duration only if its closed-run
    24-h open-loop RMSE is at most 1.25 × that of open-valve runs in the band. Otherwise it is capped at 6 h.
  - Longer actions are `OUT_OF_DISTRIBUTION`.
- **R7: SolAce and UMAR setpoint support.**
  - SET_SETPOINT stays unsupported for a zone unless the lower 95 % bound of its gain (weekly-block
    bootstrap on training) exceeds 0.2 per K and its validation setpoint evidence is "consistent".

### 13.6 Freezing and single test scoring

1. **Record the protocol.** A candidate that passes validation confirmation is saved READY, with
   `protocol = "m2.2"` and the git commit of this protocol in its metrics, and its artefact SHA-256 recorded.
2. **Score the test year once,** through the existing lock; a second attempt is refused with 409.
3. **Comparators on test.** The test run also scores persistence and the frozen M2.1 model on the same test
   runs. These comparator numbers are stored only in the new model's record; M2.1's record and test stamp
   are not changed.
4. **No changes after test.** Nothing is retuned after test scoring. A candidate that disappoints on test
   stays READY with its results, as M2 did, and is reported.
5. **New pairings.** New pairings are created as DRAFT. Activating one is a separate, approved step. Before
   either, `m2.2` must be added to both protocol allow-lists through a reviewed code change and migration
   (13.1); until then, the application refuses even DRAFT `m2.2` pairings, while the database independently
   prevents unapproved ACTIVE pairings.

### 13.7 Leakage and disclosure

- **Hypotheses came after the test results.** The remediation hypotheses were formed **after** the M2 and
  M2.1 test results were seen, including where M2.1 got worse per zone (371, 474, 574).
- **Validation was used to form them.** The diagnostics of section 12 used validation data, so validation is
  not independent of these hypotheses. That is why selection moves to training-year cross-validation and
  the validation thresholds are fixed here, before fitting.
- **The test year is not inspected** beyond the stored aggregate and per-zone metrics.
- **Fixed candidate list.** Candidates are limited to those in 13.5, to limit multiple comparisons.
- **Reporting.** Every `m2.2` result repeats this disclosure.

### 13.8 Remediation order and open decisions

**Order** (each step reviewed before the next):
1. R0, documentation and this protocol (done).
2. R1, evaluation code: V2/V3, P2/P5/P6, cross-validation folds, bootstrap; no new model (done; 13.9).
3. R2, then R3.
4. R4, after R1.
5. R6, after R1 and approval.
6. R5, after approval.
7. R7, after R2.
8. Single test scoring of each frozen candidate.
9. New DRAFT pairings, after a reviewed code change and migration add `m2.2` to both the application and
   database protocol allow-lists (13.1); the application refuses `m2.2` pairings until then.

Milestone 3 stage 2 waits until R2–R4 and R6 are settled, because the engine's mode, valve dynamics and
validity rules depend on them.

*Addendum 2026-12-14 (13.13):* stage 2a, the execution-safety foundation only, is authorized. Every
other part of stage 2 still waits as stated above.

*Addendum 2026-12-20 (13.14):* stage 2b-α is authorized: synthetic-only engineering and testing of
stage 2b.1–2b.4 (timeline simulator, request and validity checks, historical input builder and split
policy, energy and peak KPIs). Each submilestone needs its own plan and owner approval. Real-building
scenario execution, and every other part of stage 2, still wait as stated above.

*Addendum 2026-12-21 (13.15):* the project owner authorized implementation of 2b.3 (with the decisions
listed in 13.15), 2b.4 and a synthetic-only, in-memory 2b.5 orchestrator. Real-building scenario
execution (2b.6), S2 comfort integration, stored heat, persistence, hashing (D14), HTTP routes and contract
changes still wait as stated above.

**Open decisions:**
1. Allow SolAce energy from its own meters (R5).
2. Replace decision 9 (the 6-h HVAC_OFF rule) with R6.

**Data needed from outside the dataset:**
- DFAB supply and return temperatures and flow per circuit (to explain the autumn bias);
- Empa's control documentation, to confirm the DFAB setpoint meaning and identify the signal UMAR's
  controller uses;
- any intervention ground truth (a planned step test or BOPTEST).

### 13.9 Amendment 1: R1 evaluation framework and decision rules (2026-12-11, before any `m2.2` fit)

**What was known when this was written.** No `m2.2` candidate has been fitted. The R1 code had been run once
on the training split for the M2.1 recipe (results below), and the section 12 diagnostics had used
validation. Nothing from the test year was read beyond the stored milestone 2 and 2.1 metrics (13.7).

**Implementation** (`twin/evaluation.py`, CLI `twin.experiments eval-cv --building X --control <id>`):
- **Data.** Only the training split, plus the 5-day lookback before it. The loader asserts that no row at or
  after the end of training is read, so validation and test are never loaded.
- **Folds.** A and B as in 13.2. On splits shorter than 18 months (synthetic tests only) the two halves.
- **Embargo.** When the scored fold comes first (B→A), the first 384 steps (4 days: 72-h warm-up plus
  24-h running mean) of the fitting fold are not used as fitting targets, so no fit sees held-out data.
  A→B needs no embargo: scored runs may warm up on fold A inputs, never on its targets (13.2).
- **Comparators on identical runs.** Each metric scores every model on the same Runs object (same starts,
  start states, weather, setpoints and measured valves); a SHA-256 fingerprint of the runs is stored, and
  the bootstrap refuses unmatched units. DFAB energy and peak use 24-h runs complete for all seven power
  zones and for the meter over the run and the day before.
- **The M2.1 reference in cross-validation is "M2.1 refit":** the frozen zone structure (instant or lag,
  chosen on validation in milestone 2.1) with its parameters refitted on the fitting fold only. The stored
  M2.1 model saw both training years, so it is in-sample here; it is reported only as "frozen in-sample"
  to show the optimism of in-sample scores and is never used as the comparator for adoption.
- **Thermal model.** Closed-loop temperature uses the frozen M1 model, fitted on both training years. It is
  partly in-sample for every controller alike; differences between controllers are fair, absolute
  temperature errors are optimistic.
- **Metrics stored per building, zone, direction and season:** temperature at 1, 6 and 24 h (persistence,
  open loop with measured valves, M2.1 refit, M2.1 frozen); V1, V2, V3; heating/cooling direction
  accuracy of the model's mode against the sign of the measured meter (steps with |P| ≥ 0.5 kW; baseline:
  the sign of the previous 24 h meter mean); for DFAB P1, P2, P3 (meter and model with every valve closed),
  P6, power-sign accuracy, 24-h energy (P4) and 24-h peak (P5) from measured and from closed-loop valves,
  against yesterday's measured values and the weather-only regression.
- **SolAce and UMAR meters** are read for the direction check only. Their energy stays `UNAVAILABLE`
  (R5 pending).
- **Bootstrap.** Paired, ISO-week blocks, 1,000 resamples, seed 0, the same weeks for every zone, zones
  weighted equally. The two-direction average uses the mean of the two directions' bootstrap samples.
  Buildings are never pooled.
- **Storage.** Results are JSON files with a SHA-256 sidecar under
  `<artefact root>/evaluations/digital-twin/<building>/`. Migrations are out of scope for R1, so they are
  not yet in the database (CLAUDE.md asks for metrics in the database); a table for evaluation runs is
  proposed for a later, approved migration. No model row, artefact, metric or test stamp is written.

**Decision rule for every adoption threshold of 13.5** (replaces "cross-validated X" there):
1. **Per building.** Each building is decided on its own; buildings are never combined.
2. **Comparator.** For R2 and R3 the M2.1 comparator is "M2.1 refit" on the same folds; persistence is as
   in 13.4. For R4 the comparator is 'split' refitted on the same folds.
3. **Improvement criteria** ("at least x % lower") hold only if all three are true:
   - the two-direction average relative change is ≤ −x %;
   - each direction on its own is below zero (the same sign in A→B and B→A);
   - the upper bound of the 95 % interval of the two-direction average is below zero.
4. **Zone share** ("in at least two-thirds of zones") counts zones that improve in **both** directions
   (DFAB: at least 5 of 7; SolAce: 2 of 2; UMAR: 2 of 3).
5. **Regression limits** ("at most y % worse") hold only if the average and each direction are ≤ +y %, and
   the upper bound of the 95 % interval of the average is ≤ +3y % (non-inferiority margin).
6. **Plausibility** checks must pass in both directions' fits as well as in the final fit.
7. **Validation confirmation** (13.2) is unchanged: the point criteria of 13.5 are checked once on
   validation for the candidate refitted on the whole training split; no interval is required there and
   no retuning follows a failure.

**Thresholds restated under this rule** (numbers from 13.5, not changed):
- **R2 (mode from the meter):** V1 ≥ 2 % lower than M2.1 refit (rule 3) in ≥ ⅔ of zones (rule 4);
  closed-loop criterion ≤ 2 % worse (rule 5); plausible (rule 6). Mode direction accuracy and the
  fallback share are reported.
- **R3 (relaxation):** identifiable in both fitting folds (2 % band spans ≤ factor 3); V2 ≥ 5 % lower than
  persistence (rules 3 and 4); V1 ≤ 2 % worse than M2.1 refit and closed-loop criterion ≤ 2 % worse
  (rule 5).
- **R4 (DFAB power):** P1 ≥ 2 % lower than 'split' refit (rule 3); the sum of |seasonal biases| ≥ 25 % lower
  as the two-direction average and lower in each direction; analytic P3 ≤ 0.1 kW and P6 ≥ 0 in both fold
  fits. 24-h energy and peak against yesterday are reported, not used for adoption.
- **R5 (pending approval):** P1 ≥ 10 % lower than the weather-only regression (rule 3); |daily bias| ≤ 10 %
  of mean daily |E| in each direction; P3 ≤ 0.1 kW.
- **R6 (pending approval):** a band's supported duration D needs at least 5 closed stretches in training
  and at least 2 in each fold; in training-year cross-validation, a band with at least 20 closed 24-h runs
  in the scored fold keeps D only if its closed-run 24-h open-loop RMSE is ≤ 1.25 × that of open-valve runs
  in both directions; the validation check of 13.5 follows unchanged.

**R1 results for the M2.1 recipe** (training-year cross-validation; relative RMSE change of M2.1 refit
against the comparator, two-direction average with 95 % interval, building mean of zones; negative is
better):

| Metric | DFAB (7 zones) | SolAce (2) | UMAR (3) |
|---|---|---|---|
| V1 vs valve persistence | −15.7 % [−23.9, −6.9] | −0.6 % [−11.0, +12.5], directions disagree | −20.7 % [−27.2, −13.8] |
| V2 vs valve persistence | −21.6 % [−36.0, −7.6] | +1.3 % [−14.2, +20.4], directions disagree | −24.9 % [−34.7, −14.6] |
| V3 vs valve persistence | −19.2 % [−30.1, −8.3] | −1.4 % [−13.0, +12.9], directions disagree | −21.4 % [−29.7, −13.1] |
| T 1 h vs persistence | −9.2 % [−10.4, −7.8] | −7.6 % [−9.6, −5.6] | +3.6 % [+2.5, +4.8] (worse) |
| T 6 h vs persistence | −33.4 % [−35.3, −31.3] | −36.5 % [−39.9, −33.0] | −9.0 % [−10.1, −7.9] |
| T 24 h vs persistence | −15.2 % [−19.8, −10.8] | −5.0 % [−9.6, +0.4] | −4.7 % [−7.6, −1.6] |
| T 24 h vs open loop (measured valves) | −2.0 % [−2.7, −1.5] | +1.0 % [−1.1, +3.2] | +0.6 % [−1.8, +2.8], directions disagree |
| V1, frozen in-sample vs refit (optimism) | −7.1 % | −13.3 % | −5.9 % |
| V2, frozen in-sample vs refit (optimism) | −10.7 % | −22.7 % | −9.9 % |

- **DFAB valves.** Valve improvements over persistence are significant on average but come mostly from
  A→B. In B→A they are inconclusive, and zones 476 and 573 are worse than persistence there.
- **SolAce valves.** The M2.1 recipe does not beat valve persistence: A→B improves by 12–23 %, B→A is
  11–25 % worse.
- **DFAB power** (building meter; 'split' refit against the comparator):
  - P1 is 10.2 % lower than weather-only [−16.0, −5.2].
  - Seasonal bias, A→B: DJF −0.10, MAM +0.14, JJA −0.28, SON −0.49 kW. B→A: −0.31, +0.13, +0.39, −0.19 kW.
  - P3 is 0 by construction; the meter with every valve closed averages 0.02–0.07 kW.
  - P6 (smallest heat per opening, lower-bound mode): 4.5 (A→B fit) and 3.5 kWh/K (B→A fit).
  - 24-h energy from measured valves is 25.6 % worse than yesterday's measured energy [+11.9, +41.0], and
    from closed-loop valves 22.4 % worse [+10.7, +35.6]. Against weather-only it is 9.7 % lower
    [−20.8, +3.1] (inconclusive).
  - The 24-h peak is 81.5 % worse than yesterday's from measured valves and 93.6 % worse from closed-loop
    valves, with peak bias −1.0 to −2.1 kW (measured valves −1.0 kW A→B and −2.0 kW B→A; closed-loop
    valves −1.3 and −2.1 kW). The power model's peak error therefore dominates, not the
    controller's smoothing. `peak_kw` stays indicative only.
- **Heating/cooling direction.** The sign of the previous 24 h meter mean matches the measured sign on
  97.9–99.7 % of steps. The switch-over mode of M2.1 matches on 94–99 % in DFAB, 92–99.7 % in SolAce and
  98–99.6 % in UMAR. This is consistent with the motivation for R2, but it is not a selection result.

**Limitations of R1:**
- These are observational prediction errors; there is no intervention ground truth, and better
  observational scores are not evidence of what-if accuracy.
- B→A predicts the past, and fold A contains the 2020 occupancy change.
- The frozen M1 thermal model is in-sample for both folds.
- M2.1's zone structures were chosen on validation.
- Weekly blocks do not capture dependence longer than a week; with 52 weeks per fold, intervals are
  approximate.
- The hypotheses being tested were formed after the M2 and M2.1 test results were seen (13.7), so the
  eventual test scoring is not a fully untouched protocol.


### 13.10 Amendment 2: R2 design and decision record (2026-12-11, before any R2 fit)

**What was known when this was written.**
- The read-only evaluation of M2 and M2.1 (training-year cross-validation, the validation year, and the
  stored test metrics; reported to the reviewer, not stored).
- Meter statistics from the training split only: the distribution of the 24-h mean, the share of
  heating and cooling within 24 h, and agreement with the switch-over mode. These statistics were used to
  fix the two thresholds below.
- No model error of a meter-mode controller had been computed.

**Meter facts (training split):**
- Coverage is 100 %.
- The 24-h mean is clearly signed (≥ 0.1 kW, with ≥ 80 % of |energy| in one direction) on 86–89 % of
  steps: DFAB 88 %, SolAce 85 %, UMAR 86 %.
- It is near zero on 11–14 % of steps.
- Heating and cooling within the same 24 h ("conflicting", dominant share < 80 %): 0.8–2 % of steps.
- Simultaneous heating and cooling at one 15-min step: ≤ 0.01 %.
- A clear meter disagrees with the switch-over mode on 2–9 % of steps, mostly in spring and autumn
  (up to 19 %). There the frozen thermal model's valve heat |c + d·Trm| is about 0.002 K per step,
  against 0.01–0.03 where they agree.
- A near-zero 24-h meter does not identify "plant off": every valve stays shut over the next 24 h in only
  26–35 % of those cases. Plant-off is therefore **not** modelled in R2; it would be a new candidate.
- **All controlled zones have mixed valves.**

**Candidate R2 (`protocol = "m2.2"`, `mode_source = "meter"`):**
- **Meter:**
  - DFAB `hvac_power`; SolAce and UMAR `heating_power − cooling_power`.
  - Quality 0–1 only, plausible range as for `hvac_power`.
- **Meter mode at a run's start t:**
  - Computed from the 96 steps strictly before t (t − 24 h to t − 15 min); nothing at or after t is used.
  - It is **clear** if:
    - at least 48 of those steps are present;
    - |mean| ≥ 0.1 kW;
    - the dominant direction holds at least 80 % of the summed |P|.
  - The mode is then the sign of the mean (heating > 0) and is held over the run.
- **Ambiguous** (near-zero, conflicting or missing): the run uses the switch-over mode per step, exactly as
  M2.1 does. The share of such runs is reported.
- **Interpretation:** the meter mode is the building's water direction. It is not proof of a zone
  controller's internal mode, so it is used only as the controller's mode input.
- **The frozen M1 plant is unchanged.** Valve heat keeps the sign c + d·Trm. Where the meter and Trm
  disagree, that heat is small (see above). The inconsistency is reported, and closed-loop temperature
  on such runs is reported separately.
- **Controller structure** per zone is held at frozen M2.1's (instant or relaxation). Only the parameters
  are refitted, on the training split, with the meter mode.
- **The DFAB power model** is M2.1's 'split' form, refitted on the training split (unchanged by R2).
- **Comparators on identical runs:** persistence; M2.1 refit per fold (cross-validation); frozen M2.1
  (validation and test).

**Adoption (per building; rules of 13.9):**
1. Cross-validated V1 is at least 2 % lower than M2.1 refit:
   - the two-direction average is ≤ −2 %;
   - each direction is < 0;
   - the upper end of the 95 % interval of the average is < 0.
2. V1 improves in both directions in at least ⅔ of zones (DFAB ≥ 5 of 7, SolAce 2 of 2, UMAR 2 of 3).
3. The closed-loop criterion (zone mean of the 1, 6 and 24-h temperature RMSE, averaged over horizons) is
   at most 2 % worse in the average and in each direction, with the upper end of the 95 % interval ≤ +6 %.
4. Every zone's fit is plausible in both directions and in the final fit.
5. **Validation confirmation, once:** the candidate refitted on the whole training split must have
   validation V1 at least 2 % lower than frozen M2.1 (building mean and ≥ ⅔ of zones), and a closed-loop
   criterion at most 2 % worse. Point values only; no retuning.

**What happens next:**
- **If a building passes all five,** its candidate stays READY, its hashes are recorded, and the test
  year is scored once with persistence and frozen M2.1 on the same runs. Those comparator numbers are
  stored only in the candidate's record.
- **If cross-validation fails,** no candidate is trained.
- **If validation confirmation fails,** the candidate row is RETIRED with the reason, and the test is not
  scored.

**Reported, not used for adoption:**
- V2, V3 and temperature per horizon;
- per season, with winter and summer regressions shown explicitly;
- runs with a clear vs an ambiguous meter mode, and runs where the meter and the switch-over disagree;
- DFAB 24-h energy and peak.

**Heating/cooling direction accuracy against the meter is circular** for this candidate: its mode is the
meter's recent sign. It is reported only next to the meter-persistence baseline.

**R2 outcome (2026-12-11, training-year cross-validation; `eval-cv --r2`): not adopted in any building.**

Change relative to M2.1 refit; negative is better.

| Rule | DFAB (7 zones) | SolAce (2) | UMAR (3) |
|---|---|---|---|
| 1. V1, average [95 % interval] | −0.6 % [−3.4, +2.6] | +0.7 % [−1.0, +2.2] | −1.8 % [−3.8, −0.2] |
| 1. V1, A→B / B→A | −0.3 % / −0.9 % | +0.5 % / +0.9 % | −2.8 % / −0.8 % |
| 2. Zones improving in both directions | 2 of 7 | 0 of 2 | 2 of 3 |
| 3. Closed-loop criterion, average [95 % interval] | +0.4 % [+0.3, +0.5] | 0.0 % [−0.1, 0.0] | −0.1 % [−0.3, +0.1] |
| 4. Plausible in both directions | yes | no (A→B: living's relaxation on its bound; office without gain, as for M2.1 refit) | yes |
| **Decision** | **fail** (rules 1, 2) | **fail** (rules 1, 2, 4) | **fail** (rule 1: −1.8 % does not reach −2 %) |

**Consequences:**
- No R2 candidate was trained.
- No validation confirmation or test scoring took place.
- No model row was created.
- The thresholds were not revisited after the result.
- UMAR's near miss is recorded as such; it is not grounds to relax rule 1.
- **Training guard (2026-12-14; no result here changes).** The `m2.2` training and test-scoring code stays,
  but research protocols are default-deny: `m2.2` is trained or evaluated only if it is in
  `RESEARCH_TRAINING_APPROVED` (`twin/control_training.py`), which is empty. Without it, a training request
  is refused with 403 FORBIDDEN before any job is queued; the worker, direct calls, `r2-train`, `r2-test`,
  `POST /v1/evaluate` and the scorer refuse it again on their own, so no `m2.2` model row is created and
  no test scoring is used up. Approving `m2.2` for training is a reviewed code change, separate from the
  pairing allow-lists (13.1), which also exclude it.

**Where the meter mode helps and where it hurts** (V1 against M2.1 refit, mean over directions and zones):
- **Runs where the clear meter mode disagrees with the switch-over** (about 5 % of runs):
  - UMAR −22.5 % and SolAce −6.2 %;
  - DFAB +5.1 %, where valves follow the switch-over more closely than the building meter's previous day.
- **Runs where they agree** (≈ 80 %): DFAB +1.3 %, SolAce −0.4 %, UMAR −2.2 %. These come from refitted parameters, since the mode is unchanged there.
- **Ambiguous runs** (≈ 12–15 %): DFAB −4.7 %, SolAce +3.2 %, UMAR +3.5 %.
- **By season, V1:**
  - autumn (SON): DFAB −4.3 %, SolAce −0.6 %, UMAR −4.7 %;
  - spring (MAM): +0.2 %, +0.8 %, +1.8 %;
  - winter (DJF): +1.8 %, +1.1 %, −6.9 %;
  - summer (JJA): +4.2 %, +1.9 %, +0.8 %.
  
  So there are winter and summer regressions in DFAB and SolAce.
- **24-h temperature** on runs where the meter disagrees with the switch-over is 5–7 % worse in DFAB and
  UMAR. That is consistent with the unchanged thermal model, whose valve heat keeps the running-mean sign
  (13.10, design).
- **DFAB 24-h energy and peak** from simulated valves: +1.6 % and +1.6 % against M2.1 refit; both remain
  far worse than yesterday's measured values.

**Heating/cooling direction accuracy** (share of steps with |meter| ≥ 0.5 kW whose mode matches the
meter sign; mean over zones and directions):

| | Spring, switch-over | Spring, meter mode | Autumn, switch-over | Autumn, meter mode |
|---|---|---|---|---|
| DFAB | 90.4 % | 98.7 % | 93.5 % | 97.9 % |
| SolAce | 93.9 % | 98.1 % | 92.7 % | 97.0 % |
| UMAR | 98.8 % | 99.3 % | 97.1 % | 99.0 % |

The meter-mode figures are circular (the mode is the meter's recent sign) and equal the meter-persistence
baseline. Better mode agreement did not turn into better valve or temperature prediction, which is what
adoption requires.

**Reading of the result:**
- The switch-over mode is wrong mainly near the changeover, where the frozen thermal model gives the
  valve almost no heat effect. Correcting the mode there changes little.
- The meter's 24-h lag and the building-wide meter are imperfect stand-ins for each zone's mode.
- The larger valve errors identified in R1, such as valves opened on days the real valve stayed shut,
  are not addressed by the mode.

### 13.11 Amendment 3: R3 closure gate protocol (2026-12-11, before any closure-gate evaluation)

This amendment is committed before any closure-gate code is run on building data. Its thresholds are not
changed after the cross-validation results are seen.

**1. Hypothesis and rationale.** The R3-P0 diagnostic (training years, read-only) found:
- Valves stay shut for whole days 7–27 % of the time, mostly in spring and autumn (SolAce: summer).
- The M2.1 controller predicts an opening on many of those days (DFAB 28–60 % of zones' shut days,
  SolAce 67–100 %, UMAR 79–97 %).
- Shut days carry 17–32 % of M2.1's squared valve error.
- No independent plant-status signal exists.

Hypothesis: holding the predicted valve at zero when the zone's own valve has been shut for the whole of
the previous 24 h lowers M2.1's valve error without making operating days worse. The gate is a
forecasting heuristic. **It is not a plant-availability model and is never described as detecting
plant-off.**

**2. Gate equations.** For a run starting at step t0, with zone valve opening u and building meter P
(signed, as in R2: `hvac_power`, or heating − cooling):
- History window: steps t0−96 … t0−1 (24 h), strictly before the start.
- Valve history closed: `VC(t0) = [all 96 valve readings present] and [max u < 0.01]`. The 0.01 is the
  closed threshold `CLOSED` of R1 and R3-P0.
- Meter quiet: `MQ(t0) = [at least 48 meter readings present] and [|mean P| < 0.1 kW]`. These are R2's
  `METER_MODE_MIN_STEPS` and `METER_MODE_MIN_KW`, reused unchanged.
- **Candidate A** (`r3_gate_A`): gate `G = VC`.
- **Candidate B** (`r3_gate_B`): gate `G = VC and MQ`.
- Gated run: the predicted valve is 0 at every step of the run, and in the closed loop the valve heat
  is 0. Ungated run: M2.1's prediction, unchanged.
- No parameter is fitted. The controller underneath is the M2.1 refit of the same fold, so a candidate
  differs from its comparator only by the gate.

Disclosure: the 0.01 and 0.1 kW thresholds are the ones used in the R3-P0 diagnostic. That diagnostic
looked at the precision and recall of these signals on the same training years, but not at any
candidate's valve or temperature error. No other threshold has been tried, and none will be.

**3. Information boundary.**
- The gate at t0 reads only data before t0. Nothing inside the forecast horizon is used.
- The "fully shut day" label (every valve reading in the run below 0.01) uses the run itself, so it is
  used **only** to group results after scoring, never as an input.

**4. Missing and incomplete history.**
- Fewer than 96 present valve readings in the window: VC is false, so no gate.
- Fewer than 48 present meter readings, or no meter: MQ is false, so candidate B does not gate.
- Run starts within the first 24 h of the data: incomplete history, so no gate.
- The shares of incomplete valve history, insufficient meter history and gate activation are reported
  per zone, direction and season.

**5. Cross-validation.**
- Training years only, using the R1 framework (13.9) unchanged:
  - two chronological folds, both directions, the 384-step embargo for refits;
  - 24-h runs every hour;
  - weekly-block bootstrap (B = 1000, seed 0);
  - zones weighted equally;
  - buildings never pooled.
- Every candidate is scored on the same runs as M2.1 refit and persistence (fingerprints checked).
- The history window of a run near the start of the scored fold may lie in the other training fold.
  That is past data, and the gate fits nothing.

**6. Comparisons.** For each building and each of A and B:
- V1 against M2.1 refit;
- V1 against persistence;
- the closed-loop criterion (13.10) against M2.1 refit;
- V1 on operating days and on each season against M2.1 refit;
- T_1h, T_6h, T_24h and V2 against M2.1 refit, reported only;
- DFAB closed-loop energy and peak, reported only.

Also reported:
- per-zone and per-season tables;
- the false-opening rate on fully shut days: share of shut-day runs with mean predicted opening > 0.05.

**7. Adoption rules** (per building and per candidate; all must hold):
1. V1 relative to M2.1 refit: the average of the two directions is ≤ −3 %.
2. V1 is lower in both directions.
3. The upper end of the 95 % bootstrap interval of the averaged V1 difference is below zero.
4. At least ⅔ of zones improve V1 in both directions.
5. V1 on operating days (runs not fully shut): the average and each direction are ≤ +2 %.
6. V1 per season (DJF, MAM, JJA, SON; average of directions): every season is ≤ +5 %. A season without
   scored runs is skipped and named.
7. Closed-loop criterion: the average and each direction are ≤ +2 %, and the interval upper end is
   ≤ +6 %.
8. False-opening rate on fully shut days, pooled over zones and both directions: falls by at least 25 %
   relative to M2.1 refit.

If a building fails any rule, the candidate is rejected for that building.

**8. What follows.**
- Even if a candidate passes, no R3 model is trained or frozen at this stage. There is no validation or
  test scoring.
- A passing candidate is only proposed for a later, separately approved validation stage.
- Validation and test rows are not read.

**9. Limitations and risks.**
- The gate is largely valve persistence. A gain shows only that recent closure predicts closure.
- On the first day after a long closure ends, the gate predicts shut, so start-up days are expected to
  get worse.
- The meter is building-wide, and in SolAce and UMAR it is heating − cooling.
- Closed-loop temperature uses the frozen M1 model, which is partly in-sample for every controller alike.

**10. Restrictions.**
- The gate reads measured valve history, so it applies only to historical forecasting.
- It is **never** used in what-if simulation, where valves are simulated, nor in the production default.
- The code refuses a gated controller in any closed-loop run with an intervention (setpoint shift,
  valve scaling or valve off).
- Observational prediction errors say nothing about intervention accuracy.

**R3 outcome (2026-12-11, training-year cross-validation; `eval-cv --r3`, commit `02ead7b`; rerun identical):**
only candidate B passes, and only in DFAB.

Change in V1 relative to M2.1 refit; negative is better.

| | DFAB A | DFAB B | SolAce A | SolAce B | UMAR A | UMAR B |
|---|---|---|---|---|---|---|
| 1. V1 average [95 % interval] | −10.5 % [−16.8, −4.2] | −8.5 % [−14.7, −2.4] | −10.8 % [−17.5, −3.3] | −10.7 % [−17.4, −3.2] | −5.5 % [−8.8, −2.4] | −4.4 % [−7.9, −1.2] |
| 2. A→B / B→A | −2.5 / −18.6 | −2.8 / −14.2 | **+0.2** / −21.9 | **0.0** / −21.4 | −0.2 / −10.8 | −0.3 / −8.5 |
| 4. Zones improving in both directions | **4/7** | 5/7 | **0/2** | **0/2** | **1/3** | 3/3 |
| 5. Operating days, average (A→B / B→A) | **+3.4** (+2.6 / +4.3) | +1.6 (+1.7 / +1.5) | −0.4 | −0.6 | −0.3 | 0.0 |
| 6. Worst season | DJF +0.9 | DJF +0.1 | MAM +1.2 | MAM +1.1 | DJF −1.0 | DJF +0.1 |
| 7. Closed-loop criterion, average (A→B / B→A) | +0.4 | +0.2 | +0.1 | +0.1 | +1.5 (+0.5 / **+2.4**) | +1.1 (+0.2 / **+2.0**, just above the limit) |
| 8. False openings on shut days (M2.1 → candidate) | 43.5 → 14.5 % | 43.5 → 25.3 % | 83.4 → 24.5 % | 83.4 → 31.1 % | 86.7 → 38.9 % | 86.7 → 54.6 % |
| **Decision** | fail (4, 5) | **pass** | fail (2, 4) | fail (2, 4) | fail (4, 7) | fail (7) |

Bold values are the ones that break a rule.

**Reading of the result:**
- The gate removes a large share of false openings in every building. It also improves V1 against
  persistence by 12–25 %.
- **Its benefit depends strongly on the year scored.** In SolAce it changes almost nothing when year 2
  is scored, because the gate fires on only 1–2 % of runs there. In DFAB and UMAR the gain is mostly in
  the B→A direction.
- **UMAR B** fails only the closed-loop temperature limit in one direction (+2.0 %, just above the
  +2 % limit).
- **DFAB B, which passes, has these weaknesses:**
  - one direction improves by only −2.8 %;
  - zones 476 and 573 get slightly worse in that direction;
  - V1 on operating days is +1.6 %;
  - closed-loop energy and peak, reported only, are +1.6 % and +1.5 % against M2.1;
  - 21–46 % of gated runs are not fully shut days.

No R3 model was trained or frozen. No validation or test data was read. The thresholds were not
changed. A validation stage for DFAB candidate B needs separate approval.

**Status of the original R3 candidate (addendum 2026-12-14; no rule or result above changes).** The
closure gate is a separate R3 experiment. It does not replace the R3 valve-dynamics candidate of 13.5
(the instant structure and the first-order relaxation), whose thresholds are restated in 13.9 under
"R3 (relaxation)". That candidate is **deferred**:
- Its identifiability check and adoption rules (13.5, 13.9) have not been run.
- It has been neither rejected nor adopted.
- Its definition in 13.5 and its thresholds in 13.5 and 13.9 stay exactly as written.

### 13.12 Amendment 4: R3 validation confirmation protocol, DFAB candidate B (2026-12-11, before any validation row is read)

This amendment is committed before the validation year is read for R3. Nothing below is changed after
the validation result is seen.

**What was known when this was written:**
- R3 training-year cross-validation (13.11): only DFAB candidate B passed.
- The R3-P2 audit of the saved cross-validation output found that the gain:
  - comes mostly from spring (MAM) and from the B→A direction;
  - is inconclusive in A→B on its own;
  - comes with small, systematic losses on operating-day V1 (+1.6 %), the closed-loop criterion
    (+0.2 %), energy (+1.6 %) and peak (+1.5 %).
- No R3 code had read validation or test rows.
- The section 12 diagnostics used validation, and M2.1's zone structures were chosen on validation
  (13.7). Validation is therefore not fully independent of the M2.1 baseline.

**1. Scope.** One confirmation only:
- DFAB only, candidate B only (`r3_gate_B`); candidate A, SolAce and UMAR are not evaluated.
- The gate is exactly as in 13.11 §2. The gate code (`twin/control.py`) is unchanged since `02ead7b`.
- The harness is `twin/evaluation.py` `validate_r3`, CLI `r3-validate`, added in commit `84165d1`.
  The commit used is stored in the result's metadata.

**2. Models** (explicit ids; nothing is chosen by recency):
- **M2.1 baseline (reference `m21_frozen`):** DFAB control model `90c0fa5c-c8f2-4d9a-a058-afec4e15f82c`,
  version `pi-20261209104457-4f10aaba`, artefact SHA-256 `61dd1aa5…d33468c`.
  - Loaded read-only, SHA-256 checked.
  - Zone structures: lag for 371, 472, 474, 476, 571 and 573; instant for 574.
  - This is M2.1 fitted on the whole training split (13.2 "refitted on the whole training split").
- **Thermal model:** the frozen M1 model `2445844f-3c9e-4463-9054-bd40721e5b99`, version
  `rc-20261209085828`, SHA-256 `f4a25147…b242b`, fitted on training only.
- **Candidate B:** the same frozen controller with the closure gate (`closure_gate = 2`).
- **Nothing is fitted, tuned or selected on validation.**
  - The only fit in the run is for the secondary energy/peak outcome. The DFAB 'split' power
    structure of the frozen model is refitted on the whole training split (the R1 training-only
    recipe), and the same power model is used for both controllers. The weather-only regression is
    also fitted on training.
  - No model row, artefact, metric or test stamp is written.

**3. Data.**
- Read: the training split, with its 5-day lookback, for warm-up, gate history and the power fit;
  and the validation year (2021-07-01 to 2022-07-01).
- The loader stops at the end of validation and asserts that no row of the test year
  (from 2022-07-01) is read.
- The gate of a run at the start of validation reads the last 24 h of training. That is past data.

**4. Runs and conventions** (as in R1 and R3-P1):
- 24-h runs starting every hour, with targets inside the validation year.
- The same start states, weather, setpoints and measured valves for every controller; run
  fingerprints stored.
- V1: valve RMSE over every step. V2 and V3 reported.
- Temperature RMSE at 1, 6 and 24 h. Closed-loop criterion: the mean over zones and horizons, every
  (zone, horizon) weighted equally.
- Building values: the mean of zone RMSEs, zones weighted equally.
- Seasons: DJF, MAM, JJA, SON. Fully shut runs: every valve reading in the run below 0.01. This label
  is used only to group results after scoring.
- False opening: on a fully shut run, the mean predicted opening is above 0.05.

**5. Missing data** (13.11 §4, unchanged):
- Fewer than 96 present valve readings, or fewer than 48 meter readings, in the 24 h before a run:
  no gate.
- Runs with incomplete inputs are not scored for any controller.
- The shares of incomplete valve history, insufficient meter history and gate activation are
  reported per zone and season.

**6. Decision: the eight rules of 13.11 §7 as point values on validation** (13.9 rule 7). All must hold:
1. V1 relative to `m21_frozen` is ≤ −3 %.
2. V1 is lower on validation. On one scored period, this replaces "lower in both directions".
3. The 95 % interval of V1 is **reported only**. It does not decide (13.9 rule 7: "no interval is
   required there").
4. At least ⅔ of zones (at least 5 of 7) have lower V1 on validation.
5. V1 on operating days (runs not fully shut) is ≤ +2 %.
6. V1 in every season is ≤ +5 %. A season without scored runs is skipped and named.
7. The closed-loop criterion is ≤ +2 %. Its 95 % interval, and whether the upper end is ≤ +6 %, are
   **reported only**.
8. The false-opening rate on fully shut days, pooled over zones, falls by at least 25 % relative to
   `m21_frozen`.

**7. Intervals.** For every comparison: a paired weekly-block bootstrap on the validation year
(ISO weeks, 1,000 resamples, seed 0, the same weeks for every zone). Reported, never used to decide.

**8. Reported, not deciding:**
- Per zone and per season (V1, operating and shut days); spring is shown explicitly.
- V1 on fully shut days.
- V2, and temperature at 1, 6 and 24 h.
- V1, V2 and T_24h against persistence. M2.1 against persistence is reported for context.
- DFAB closed-loop 24-h energy and peak, against the same controller without the gate and against
  yesterday's meter (secondary outcomes).
- Gate activation, false-gate share (gated runs that are not fully shut) and missing-history shares.
- Comparison with the cross-validation findings.

**9. One time only.**
- Before any validation row is read, the harness writes a marker
  `r3-val-r3_gate_B.started` under the evaluation folder. It refuses to run again while the marker
  exists. A run that stops after the marker is written is not repeated without separate approval.
- The result is saved as `r3-val-*.json` with a SHA-256 sidecar.

**10. Outcomes.**
- **PASS:** every rule in §6 holds. Candidate B has passed its one-time confirmation. A separate review
  is needed before any freezing, test scoring, pairing, deployment or merge decision. No model is
  created at this stage.
- **FAIL:** any rule fails. Candidate B is rejected for DFAB. It is not tuned, no variant is created,
  and the validation result is not used for another attempt.
- Either way:
  - the test year stays untouched;
  - the gate remains a historical forecasting aid, never used in what-if runs, nor for energy or peak
    prediction;
  - it is never described as detecting plant state;
  - observational errors are not evidence of intervention accuracy.

**11. Limitations, disclosed with the result:**
- **Validation is not a fully independent confirmation** (13.7). Every model in this comparison had its
  structure selected using validation data. Only parameters were fitted on training alone.
  - The M1 thermal model: 1R1C or 2R2C per zone, selected on validation simulation RMSE (section 4).
  - The M2.1 controller: P or PI, and instant or lag, selected on validation closed-loop temperature
    and valve-replay RMSE (sections 9.3 and 10.1).
  - The DFAB power model: pooled or per-zone, then 'split' or 'pooled', selected on validation power
    RMSE and the plausibility rule (sections 9.3 and 10.1).
  - The section 12 diagnostics also used validation.
  - So the validation year has already influenced the baseline that candidate B is compared with,
    and the thermal and power models used for the closed loop.
  - (Expanded 2026-12-11 in the R3-P5 remediation, after the result; no rule or outcome changed.)
- One validation year contains one spring. The training gain came mostly from spring.
- Closed-loop temperature uses the frozen M1 model. Its parameters were fitted on training, but its
  structure was selected on validation (above).
- Weekly blocks with about 52 weeks give approximate intervals.

**R3 validation outcome (2026-12-11; `r3-validate`, harness `84165d1`, protocol `daeaf43`; scored once):**
DFAB candidate B **passes** all point-value rules of §6. This is not adoption: a separate review decides
what happens next.

| Rule (validation, against frozen M2.1) | Result | Limit | |
|---|---|---|---|
| 1. V1 | −7.8 % | ≤ −3 % | pass |
| 2. V1 lower | yes | < 0 | pass |
| 3. V1 95 % interval (reported only) | [−18.0, +0.6] | not used | upper end above 0 |
| 4. Zones with lower V1 | 7 of 7 | ≥ 5 of 7 | pass |
| 5. Operating days | +1.8 % [+0.1, +4.0] | ≤ +2 % | pass (narrow) |
| 6. Worst season | JJA +4.6 % | ≤ +5 % | pass (narrow) |
| 7. Closed-loop criterion | +0.13 % [+0.00, +0.30] | ≤ +2 % (interval ≤ +6 %, reported only) | pass |
| 8. False openings on shut days | 58.2 → 22.9 % (−61 %) | cut ≥ 25 % | pass |

**Other results:**
- **Seasons, V1:** DJF −0.3 %, MAM −18.9 % [−42.2, +2.8], JJA +4.6 %, SON −4.4 %.
- **Fully shut days, V1:** −48.8 %.
- **V2:** −14.9 % [−31.1, +1.6].
- **Against persistence:** V1 −21.9 %; M2.1 itself −15.3 %.
- **Per zone, V1:** 371 −6.6, 472 −7.9, 474 −16.0, 476 −2.5, 571 −1.1, 573 −5.3, 574 −14.4 %.
  - Zones 474 and 574 give 58 % of the gain.
  - Zone 571 is +6.5 % in spring.
- **Operating days:** +1.7 to +2.5 % in six zones and −0.3 % in 574. The extra operating-day error
  comes from spring (57 %) and summer (37 %).
- **Gate activity:**
  - fires on 8.2 % of runs: spring 21–30 %, autumn 3–5 %, summer 1 %, winter ≤ 1 %;
  - 20.8 % of gated runs were not fully shut days;
  - missing valve history 0 %, insufficient meter history 0 %.
- **Energy and peak (secondary; same power model, closed loop):**
  - 24-h energy +4.3 % [+0.4, +9.6]; spring +12.4 %, summer +5.1 %;
  - peak +3.6 % [+1.0, +6.8];
  - both are larger losses than in cross-validation (+1.6 % and +1.5 %).

**Compared with cross-validation:**
- The validation result has the same direction and a similar point estimate to training; however, its
  95 % interval includes zero. The gain is again concentrated in spring.
- The operating-day, summer, energy and peak losses are larger than in cross-validation.
- The V1 interval includes zero.

**Status:**
- Nothing was fitted on validation. No model row or artefact was written.
- The test year was not read: the loaded data ends 2022-06-30 23:45 UTC.
- The marker `r3-val-r3_gate_B.started` blocks a second run.

**Provenance:**
- Result: `<artefact root>/evaluations/digital-twin/b-dfab/r3-val-20261211101345-223bdb29.json`.
- SHA-256, from its sidecar `.sha256` file and re-verified on 2026-12-11:
  `2e8e185a1d6cef96cbd2094df801b6ffecf3e122c6965d12d313d7574c89651b`.
- The result's metadata records commit `daeaf43`. The working tree was clean at the run; this was
  checked before the run but not recorded in the file. The harness has recorded `git_tree_clean`
  since R3-P5.

**R3-P5 remediation (2026-12-11):**
- The validation harness now refuses every (building, candidate) pair except `b-dfab` / `r3_gate_B`,
  in `validate_r3` itself. The refusal is 403 `FORBIDDEN` and happens before any database read.
- Another pair needs its own protocol amendment and approval.
- The saved result, its checksum and the marker are unchanged, and nothing was re-scored.

### 13.13 Amendment 5: M3 stage 2a authorization, execution-safety foundation only (2026-12-14)

This amendment records a decision by the project owner. It changes 13.8 in one respect only: it
authorizes stage 2a as a narrow exception to the stage 2 pause (see the addendum in 13.8). Every other
part of stage 2 stays paused. All other research definitions, thresholds, protocols, results and
scientific conclusions in 13.1–13.12 are unchanged.

**1. Remediation status when authorized (2026-12-14).**
- R0 and R1: done (13.9).
- R2 (meter mode): **settled, not adopted** (13.10).
- R3 closure gate: the experiment, its cross-validation and its one-time DFAB B validation
  confirmation (13.11, 13.12) are in main.
  - PR #13 was code-reviewed and merged. That review was a code review before merging. It was not
    the separate review that 13.12 calls for.
  - The separate review of 13.12 **has not taken place**.
  - Adoption of the closure gate remains **undecided**; it is not adopted.
  - The gate is not a production controller and is never used in what-if runs.
- R3 valve-dynamics relaxation (13.5): **deferred**, neither run, rejected nor adopted (13.11).
- R4 (DFAB power): not started.
- R6 (HVAC_OFF validity): not started; it needs approval (open decision 2 in 13.8). Decision 9 (the
  6-h rule) stands.
- R5 needs approval; R7 has not started.

R3, R4 and R6 are therefore **not settled**, and the condition of 13.8 is not met.

**2. Authorized: stage 2a, the execution-safety foundation.**
- Execution-time revalidation of a model pairing (status, protocol, building, model identity,
  compatibility and lifecycle), using the existing pairing checks.
- Model identity and protocol verification, including the protocol recorded inside the control
  model's stored bundle, against the approved list (`m2`, `m2.1`) and the research-protocol guard.
- Pinning artefact SHA-256 hashes and verifying them before an artefact is loaded.
- Protection against a model or pairing changing between validation and execution.
- Safety tests on synthetic fixtures only.
- The design of the execution guard and its security boundaries.

**3. Boundary of stage 2a.** Stage 2a:
- adds no CLI command;
- adds no HTTP route and changes no contract;
- writes no row to any `twin.scenario*` table;
- does not implement creating a scenario request or executing a scenario;
- calls the execution guard only from tests.

**4. Data used by stage 2a.**
- Stage 2a tests use synthetic fixtures only.
- It is not authorized to run against real pairings in the database, real ACTIVE model records, or
  stored real model artefacts.
- It reads no validation-year or test-year data.

**5. Not authorized; still paused under 13.8.**
- Timeline simulation.
- Historical counterfactual scenario execution.
- Scenario KPI generation (energy, peak, comfort, stored heat).
- Scenario result persistence or orchestration.
- Real-building scenario runs.
- Agentic optimisation or automated control.
- Any claim of a validated intervention effect.

These wait until R3, R4 and R6 are settled, or until a later amendment approves them.

**6. Decisions that remain unapproved.** The following decisions D2–D12 are **not** approved by this
amendment. Each needs separate approval from the project owner before it is implemented:
- D2: the scope of the CLI versus HTTP endpoints for stage 2. Section 11 places the engine and CLI in
  milestone 3 and HTTP in milestone 4. Confirming or changing that split for stage 2 needs approval.
- D3: the pinning mechanism: an in-code manifest, pins stored in the database, or both.
  *Decided for stage 2a on 2026-12-15: see part 9.*
- D4: which dates scenarios may use.
- D5: the semantics of SET_SETPOINT.
- D6: weather override.
- D7: database design, including any new migration.
  *Decided for stage 2a on 2026-12-15: see part 9.*
- D8: comfort definition and the assumptions for S2's inputs.
- D9: HVAC_OFF validity (the 6-h rule of decision 9 versus R6).
- D10: contract additions.
- D11: the stored-heat method.
- D12: handling of backends other than DATA_DRIVEN.

Any other design decision not already settled in the approved M3 design (section 11) also needs
approval before it is implemented. A stage 2a choice that depends on any of these decisions goes up
for approval first.

**7. Limits on stage 2a.**
- Stage 2a trains, refits or changes no model, artefact, pairing, protocol, threshold or result.
- It runs no experiment.
- `m2.2` and the R3 closure gate stay research-only. Stage 2a must refuse them.
- Stage 2a code is reviewed before it is merged, like every earlier stage.

**8. Synthetic test fixtures (the only exception to parts 3 and 7).** The restrictions in parts 3 and 7
apply to the real project database, real model records, stored real artefacts and real scenario data.
Synthetic fixtures in isolated, disposable test databases may train synthetic models and create,
activate, modify or remove synthetic pairings and scenario rows solely for stage 2a safety tests.
This exception does not widen anything else:
- Synthetic tests do not access or modify real project records or artefacts.
- Synthetic fixtures stay isolated and disposable.
- No validation-year or test-year data is read.
- No real model is trained, refitted, changed or test-scored.
- No real pairing or scenario row is created or changed.
- No scenario execution, timeline simulation, KPI generation or real-building run is authorized.
- The execution guard stays callable only from tests.
- No CLI command, HTTP route or contract change is authorized.

**9. Decisions D3 and D7 (owner decision, 2026-12-15).** The project owner approved the two decisions
below for stage 2a. Parts 1–8 are unchanged, except that part 6 now points here for D3 and D7. These
decisions authorize nothing beyond stage 2a. D2 and D4–D12 remain unapproved, and the stage 2 pause of
13.8 is unchanged.

*Approved decisions.*
- **D3: Option A, an in-code approved-model manifest.** Stage 2a uses a twin-local manifest in code as
  the trust anchor for model identity. Each entry gives the model id, module, model kind, building,
  version, protocol and expected artefact SHA-256.
- **D7: Option B, no database migration in stage 2a.** Stage 2a adds no V12 and no other schema
  change.

*Why D3 Option A.*
- The manifest is a trust anchor independent of model-row metadata. The twin's database role can update
  `ml.model` rows (migration V7), so a mutable row is not sufficient proof of a model's identity.
- Identity and artefact verification are enforced in the application, against values fixed by a
  reviewed code change.
- Keeping the manifest empty avoids silently approving any existing real model.
- Synthetic entries allow isolated safety tests without granting any production approval.

*Why D7 Option B.*
- Stage 2a is an execution-safety foundation, not scenario persistence, and it writes nothing.
- A migration would widen the scope without need.
- Transaction-level shared locks would protect the pairing and model rows against concurrent updates
  during the guarded operation, within that transaction.
- Durable pins and scenario records can be handled in a later, separately authorized stage.

*Boundaries of these decisions.*
- The manifest stays **empty** during stage 2a.
- Synthetic manifest entries are used only in isolated, disposable test environments (part 8).
- No real model id, artefact hash, database row or artefact file is inspected or added to record or
  implement these decisions in stage 2a.
- Adding real entries needs a separate reviewed code change and explicit owner approval.
- `bm_common/registry.py` is not changed in stage 2a.
- No trigger, table, column, constraint, grant or migration is added, and the V10/V11 safeguards are
  unchanged. No trigger is added to the shared `ml.model` table.
- Scenario persistence is not implemented in stage 2a (part 5).

*Planned stage 2a safeguards (recommended design, written before implementation; implemented with the differences recorded in part 10).*
- In one transaction, lock the pairing row and both of its `ml.model` rows with `SELECT … FOR SHARE`.
- Check that the pairing is still ACTIVE and matches the expected identity (pairing id, building,
  both model ids, protocol).
- Recheck each model's status (READY or ACTIVE) and test-scored state.
- Compare each model row's identity and metadata (id, module, kind, building, version, protocol and
  artefact SHA-256) with its manifest entry.
- Load each artefact by reading its bytes once, checking their SHA-256 against the **manifest**, and
  unpickling those same in-memory bytes. Nothing is unpickled before these checks pass.
- Cross-check the bundle metadata against the row and the manifest: the control bundle's
  `spec.protocol` (missing means `m2`), `thermal_model_id`, version, building and kind.
- Keep the verified pins in memory for the rest of the guarded operation.
- Fail closed whenever identity, protocol, status, test-scored state, artefact hash or bundle metadata
  does not match.

*Limitations.*
- The manifest does not make pickle artefacts intrinsically safe. A matching hash shows only that the
  bytes are the approved ones; their safety rests on having been produced by the reviewed training code.
- Hash verification protects only if it applies to the exact bytes that are loaded.
- The existing database safeguards (V10, V11) run only when a pairing row is written. They do not
  protect against later changes to `ml.model` rows; the planned application checks would detect such
  changes.
- In-memory pins are not durable across processes or executions.
- Until separately approved real entries are added, the manifest approves no model, so the guard
  refuses every real model.

*Deferred; each needs separate approval.*
- Option C of D3 (the manifest plus database pins) may be reconsidered if persistent scenario records
  are separately authorized. It is not part of this decision.
- A minimal V12 migration may be reconsidered only when persistent scenario storage is separately
  authorized.
- Real manifest entries (above).

**10. Stage 2a as implemented and final audit (2026-12-20).** Stage 2a is implemented and merged into
`main` (merge commit `a0f7528`). This part records what was built, how it was tested and what stays
open. It approves nothing: parts 1–9 are unchanged, the stage 2 pause of 13.8 is unchanged, and D2 and
D4–D12 remain unapproved.

*Merged work (all new files; no existing file changed).*

| Step | Module (`ml-services/digital-twin/twin/`) | PR |
|---|---|---|
| M2a.1 approved-model manifest (D3) | `manifest.py` | #16 |
| M2a.2 verified artefact loader | `verified_loader.py` | #17 |
| M2a.3 strict bundle validation | `bundle_validation.py` | #18, #19 (thermal identity fix) |
| M2a.4a pure compatibility check | `execution_guard.py` (`_compatible`) | #20 |
| M2a.4b database-backed guarded execution | `execution_guard.py` (`run_guarded`) | #21 |
| M2a.4c concurrency and regression closure | `execution_guard.py`, tests | #22 |

*As implemented.*
- `manifest.APPROVED_SCENARIO_MODELS` is an empty, read-only mapping of frozen entries. The control
  protocol allowlist is `("m2", "m2.1")`, equal to the pairing allowlist; `m2.2` is refused.
- `load_verified` looks the model up in the manifest before touching any file. It reads the artefact
  once, checks its SHA-256 against the manifest, and deserializes those same in-memory bytes.
- `validate_bundle` checks the bundle against its manifest entry (kind, building, version, protocol,
  exact key sets, value ranges). It refuses research flags and unknown protocols, and returns
  immutable, sealed views; the deserialized dicts are not passed on.
- `_compatible` checks a pairing snapshot against the two views. It is pure: no database, file or
  manifest access.
- `run_guarded(pairing_id, fn)` works in three phases, where part 9 planned a single locked
  transaction:
  1. A read-only preflight, without locks, checks the pairing row, the manifest entries, both
     `ml.model` rows and the thermal `twin.twin_model` row.
  2. Both artefacts are loaded and validated, and compatibility is checked, with no database
     connection open.
  3. A new transaction sets `lock_timeout` to 3 s. It takes `FOR SHARE` locks on four rows in a fixed
     order: pairing, thermal `ml.model`, thermal `twin.twin_model`, control `ml.model`. This order is
     consistent with the evaluation path, which locks `ml.model` before it updates `twin.twin_model`.
     It re-reads the rows and refuses any change since the preflight, rechecks the manifest and
     compatibility, and then calls `fn` with only the sealed `CompatiblePairing`, while the locks are
     held.

  The transaction is always rolled back and closed, and nothing is committed. If the connection is
  lost while `fn` runs, its result is discarded (fail closed).
- Refusals are generic. Verification failures raise `MODEL_NOT_READY`; database failures raise
  `DEPENDENCY_UNAVAILABLE`. The logs carry fixed reason codes only, with no ids, paths, digests, SQL or
  database error text.
- `run_guarded` has no caller outside the tests. No CLI command, HTTP route, contract, migration (V11
  is still the latest), trigger, grant or `twin.scenario*` row was added, and `bm_common/registry.py`
  is unchanged.

*Tests.* Six new test files, all on synthetic fixtures. The tests exercise the PostgreSQL behaviour,
including locks, lock order, timeouts, concurrent writers, changes between the phases and lost
connections, in a disposable Testcontainers database (`postgres:16.16-alpine`). On `a0f7528` the
digital-twin suite gave 1,172 passed and 0 failed (macOS arm64, Python 3.12.13). The focused results
were:
- manifest and loader: 194 passed;
- bundle validation: 569 passed;
- compatibility and guard (unit): 229 passed;
- guard on PostgreSQL: 41 passed.

Linux has not been tested. These are software safety tests; they say nothing about model accuracy or
intervention effects.

*Status.* Stage 2a is complete as an execution-safety foundation: implemented, merged, reviewed and
tested. It is **not** approved for use with any real model. The production manifest is empty, so
`run_guarded` refuses every real pairing until entries are added through a separately reviewed change
with explicit owner approval.

*Scientific boundaries (unchanged).* Stage 2a runs no scenario and produces no result, so:
- there is still no intervention ground truth;
- historical prediction accuracy is not validated intervention accuracy;
- what-if results remain extrapolations;
- R2 is not adopted;
- the R3 valve-dynamics relaxation is deferred;
- the R3 closure gate is not adopted and is not a production controller;
- `m2.2` is not approved.

*Limitations that remain.*
- A matching hash proves byte identity with the manifest. It does not make pickle/joblib
  deserialization safe.
- Pins are in memory for one call and are not durable. Nothing is persisted.
- `fn` is trusted code in the same process. The guard is not a sandbox: sealing prevents accidental
  construction, not deliberate tampering, and `fn` could open its own connection.
- A lost connection is detected after `fn` returns. Its result is discarded, but any external side
  effect `fn` had made would not be undone; no stage 2a caller has one.
- Shared locks do not queue behind a waiting writer. Overlapping guarded runs can keep a retirement,
  model change or evaluation waiting until no `fn` holds the rows.
- The locks cover only the four rows. Artefact files are not locked; `fn` uses only the verified
  in-memory views.
- A writer that locks these rows in another order could deadlock with the guard. PostgreSQL would
  abort one side, and the guard fails closed; only the evaluation and retirement paths are tested.
- A server-side session timeout during a long `fn` makes the call fail.
- `MAX_ARTEFACT_BYTES` (512 MiB) is provisional. The guard has not been run against real artefacts
  (part 4) or on Linux.
- V10/V11 act only on pairing writes; later `ml.model` changes are caught only by the guard's checks
  at run time.

### 13.14 Amendment 6: M3 stage 2b-α authorization, synthetic-only engine engineering (2026-12-20)

This amendment records a decision by the project owner (decision D1, option B, of the stage 2b planning
review, 2026-12-20). It changes 13.8 and 13.13 part 5 in one respect only: it adds a second narrow
exception to the stage 2 pause (see the 13.8 addendum). All research definitions, thresholds,
protocols, results and scientific conclusions in 13.1–13.13 are unchanged.

**1. Why the pause still stands.** R3, R4 and R6 are not settled (13.13 part 1; the separate 13.12
review has not taken place). The condition of 13.8 is therefore still not met, and real-building
scenario execution stays paused.

**2. Authorized: stage 2b-α, synthetic-only engineering and testing of:**
- **2b.1** a pure timeline simulator;
- **2b.2** request parsing, scope and validity checks;
- **2b.3** a historical input builder and split-policy implementation;
- **2b.4** energy and peak KPI calculations.

This is development and testing on synthetic fixtures in isolated, disposable test databases, as in
13.13 part 8. Synthetic fixtures may define training, validation and test windows of synthetic data,
so that the split policy can be tested. No real building data of any split are read.

**3. Each submilestone needs separate approval.** Before any of 2b.1–2b.4 is implemented, its own
implementation plan is reviewed and explicitly approved by the project owner, and each is code-reviewed
before it is merged. Authorization of one submilestone does not authorize the next.

**4. Design decisions are not resolved by this amendment.** The decisions each submilestone depends
on stay unapproved until the owner approves them with that submilestone's plan. They include:
- D4: permitted dates and test-year exclusion;
- D5: SET_SETPOINT and HVAC_REDUCE semantics;
- D6: weather override;
- D9: the 6-h HVAC_OFF rule versus R6;
- D12: backends other than DATA_DRIVEN;
- further engineering choices raised in the stage 2b planning review: handling of overlapping or
  out-of-horizon actions, request and input hashing, and how the simulator relates to
  `control.closed_loop`.

D2, D3 (real entries), D7 (stage 2b persistence), D8, D10 and D11 also stay unapproved.

**5. Not authorized; still paused under 13.8.**
- Real-building scenario execution, and any scenario run against real pairings, real model records or
  stored real artefacts.
- Production manifest entries, and execution of any real model.
- Protocol changes: the allow-list stays `m2`, `m2.1`; `m2.2` and the R3 closure gate stay
  research-only.
- Database migrations or schema changes, and scenario persistence (no `twin.scenario*` rows).
- S2 comfort integration and comfort KPIs.
- Stored-heat calculation.
- Orchestration, the CLI, HTTP routes, batch and contract changes (stage 2b.5, M4).
- S5 agentic AI and optimisation; frontend work.
- Training, refitting or test-scoring any model, and any experiment.
- Any claim of a validated intervention effect.

**6. Unchanged.**
- Stage 2a decisions D3 and D7 (13.13 part 9) and the stage 2a implementation and audit record
  (13.13 part 10). The production manifest stays empty.
- The execution guard stays callable only from tests; 2b.1–2b.4 do not need it, because they run no
  model end to end.
- Frozen modules (M1, M2, M2.1, pairing, training, evaluation, the registry) are not changed without
  separate authorization.
- All scientific restrictions:
  - there is no intervention ground truth;
  - historical prediction accuracy is not intervention accuracy;
  - what-if outputs are extrapolations;
  - R2 is not adopted, and the R3 relaxation is deferred;
  - the R3 closure gate is not adopted;
  - `m2.2` is not approved;
  - scenarios are historical replay only, never forecasts.

### 13.15 Amendment 7: stage 2b.3–2b.5 authorization and the 2b.3 decisions (2026-12-21)

This amendment records a decision by the project owner (written authorization of 2026-12-21 to
complete the remaining S4 work within the existing research constraints). It changes 13.14 parts 3 and
5 in the respects listed below. All research definitions, thresholds, protocols, results and scientific
conclusions in 13.1–13.14 are unchanged, and 13.8 still holds: R3, R4 and R6 are not settled, so
real-building scenario execution stays paused.

**1. Authorized (synthetic-only engineering and testing, as in 13.14 part 2):**
- **2b.3** the historical input builder and split policy, from the reviewed plan (revision 5);
- **2b.4** energy and peak KPI calculations;
- **2b.5** an in-memory scenario orchestrator that runs only through the stage 2a execution guard, with
  no persistence, no HTTP route, no contract change and no CLI that reaches real models.
Each is delivered as its own pull request and code-reviewed before merging; nothing is merged without the
owner's merge approval.

**2. Owner decisions for 2b.3** (the decision register of the 2b.3 plan, revision 5):

| ID | Decision |
| --- | --- |
| D4 | option A: a scenario's horizon must lie in the training split; there is no validation flag |
| D-2b3-2 | the interval semantics of the plan (context, membership and target classes; rules M and X; both checked before any observation query) |
| D-2b3-3 | straddling train and validation is refused (implied by option A) |
| D-2b3-4 | allow: the 5-day context may begin before the training start; it never widens membership |
| D-2b3-5 | reuse the frozen run construction (`rc.zone_frame`, `rc.segments`, `control.runs`) |
| T1/T2 | T2: the target row is an in-memory structural NaN and is never read |
| D-2b3-6 | a requested zone that cannot form exactly one run refuses the whole request |
| D-2b3-7 | the fixed error payloads of the plan (classes B, C and D as 400 VALIDATION_FAILED); the frozen `building_info` messages pass through unchanged |
| D-2b3-8 | every contributing dataset's split is checked (normalized UTC instants; any difference refuses) |
| D-2b3-9 | `hvac_power` is excluded from scenario inputs |
| D-2b3-10 | constants are re-declared and tested equal to the frozen values |
| D-2b3-11 | not approved for 2b.3: integration tests exclude SET_SETPOINT |
| D-2b3-12 | mappings with `valid = false` are refused |
| D-2b3-13 | option N: the narrowed determinism guarantee and the metadata-only `order_sensitive_aggregation` warning |

**3. Still not authorized** (13.14 part 5 unchanged in these respects):
- real-building scenario execution, any run against real pairings, real model records or stored real
  artefacts, and 2b.6 (real-data runs);
- production manifest entries (the manifest stays empty), protocol allow-list changes (`m2`, `m2.1`),
  migrations, schema changes and scenario persistence;
- S2 comfort integration and comfort KPIs; stored-heat calculation;
- request and input hashing (D14) and envelope checks (D-ENV), both deferred; D9 stays unapplied;
- HTTP routes, batch and contract changes (M4); S5; frontend work;
- training, refitting or test-scoring any model, any experiment on real data, and test-year access;
- any claim of a validated intervention effect or of energy savings.

**4. Outcome boundary, binding on 2b.4 and later work.** `seg.Y` exists only because the frozen run
interface requires it. Under T2 its final column is a structural NaN, not a measured observation. No
scenario code uses `seg.Y` as an outcome or derives an intervention effect or a saving from it. Any
comparison of scenario output with measured outcomes needs a separate, explicitly approved evaluation
protocol; none exists, and there is no intervention ground truth.

**5. Stage 2b.3 implementation record.**
- `twin/scenario_split.py` (pure; no database, `twin.data` or psycopg import): `parse_split` (exact keys,
  explicit offsets, 15-min grid, `start < end`, ordered and non-overlapping, else class C),
  `same_split` / `consistent_split` (normalized UTC instants: `Z` and `+00:00` equal, a one-step
  difference at any boundary refused), `read_window` (FR2 request checks) and `admit` (rules M and X,
  option A; class B). Constants `LOOKBACK_STEPS = 480`, `STEP`, `MAX_STEPS` and the error detail are
  re-declared and tested equal to the frozen values.
- `twin/scenario_inputs.py`: `load_inputs(conn, request, zone_kinds)` runs the metadata reads
  (`building_info(need_split=False)`, one `core.dataset_mapping` query for every dataset of the building's
  points), the split-consistency check (missing row, `valid = false`, no or null split, malformed or
  differing splits: class C), the policy (class B), and only then the single observation query
  `data.load(conn, info, s − 480 Δ, s + H Δ)`. `build_inputs` (pure) checks the loaded grid (FR6, fixed
  `AssertionError` text), appends one all-NaN row at `s + H Δ` to copies (T2), calls the frozen
  `rc.zone_frame` and `control.runs(frame, rows, H, 1, kind)`, and requires exactly one run at grid
  index 480 for every requested zone (else class D). Outputs are frozen containers of read-only arrays
  with provenance (option, `validation_flag = None`, membership split, read interval, `target_row =
  structural_nan`, `order_sensitive_aggregation`, notes). No `hvac_power`, no outcome field; `seg.Y` is
  not used. A zone kind that differs from the building's point metadata is refused before any
  observation query (`ValueError`).
- History check of the synthetic fixture (data from 2021-12-29): the frozen run builder needs a complete
  288-step warm-up and at least 48 outdoor temperatures in the 96 steps before it, not data over the whole
  480-step read window. Accepted test starts (training split): 2022-01-03, 2022-01-05 23:45, 2022-01-06,
  2022-02-28 23:45 and 2022-03-01 (each H = 96; none crosses an injected fault). 2022-01-01 is permitted
  by the policy but refused as class D (one outdoor value for the first running mean).
- Tests (synthetic only): `tests/test_scenario_split.py` (74) and `tests/test_scenario_inputs.py` (104;
  the session database of `tests/conftest.py` and test-local copies of its synthetic series as `bm_twin`).
  They cover the option-A policy matrix and every boundary one step either side; X on its own; the
  absence of any observation query for class B and C refusals (statement capture); the SQL bounds; byte
  equality with hand-built frozen runs except the structural target; T2 (no read at `s + H Δ`, sentinels
  there change nothing, padding in memory only, final target NaN, simulation invariant to it);
  mapping refusals; missing data, quality, implausible values and the fixture's injected faults (class
  D); causality; read-only and frozen outputs; row-permutation regression for groups of at most two
  points; the metadata-only order warning; exact problem+json bodies and a leak scan through a test-only
  FastAPI app; the frozen `building_info` messages; and the request → capability → validity → inputs →
  timeline → simulator chain without SET_SETPOINT (D-2b3-11), which computes no outcome.
- Results (macOS arm64, Python 3.12.13, pandas 3.1.2, NumPy 2.5.5, Testcontainers PostgreSQL 16.16;
  Linux not tested): the 2b.3 tests 178 passed; the full digital-twin suite 2,457 passed, 2 skipped (the
  existing platform `longdouble` case), 0 failed.
- Mutation checks (scratch script, not committed): 41 mutants of the two modules; 36 caught. Not caught:
  three FR6 grid checks, each masked by another invariant (removing all three together is caught, by the
  naive-grid case); the run-count check (`len(r) != 1` loosened), unreachable because the frozen
  `rc.segments` admits only the start at index 480 for these rows; the research-input check, unreachable
  because `rc.zone_frame` never carries the R2/R3 columns. These are kept as defence in depth.
- Limitations: determinism is guaranteed only for an identical loaded frame (frozen `data.load` has no
  `ORDER BY`); `order_sensitive_aggregation = false` is not a proof. Real-building point counts and the
  OpenMeteo UMAR/SolAce mapping splits are not inspected (synthetic-only stage); the runtime check
  decides. `control.Runs` stays a mutable frozen dataclass: read-only arrays guard against accidental
  misuse, not a security boundary. Nothing outside the tests calls these modules in 2b.3.

### 13.16 Stage 2b.4: energy and peak KPIs (2026-12-21; synthetic-only, authorized in 13.15)

**Purpose.** Energy and peak KPIs of one simulated scenario run, in the contract's `Kpis` and
`ScenarioResult.delta` shape, following the approved milestone-3 rules (section 11 and 9.9).

**Method** (`twin/scenario_kpis.py`, pure). For each zone of the control model's power model, the valve
heat of the *simulated* delivered valve, `q_z = u_z (c_z + d_z Trm_z)` (the frozen thermal model's term);
modelled HVAC thermal power `P = control.predict_power(fit, q, structure)`; energy
`control.thermal_energy_kwh(P)`: the absolute modelled power of each 15-minute step times Δt = 0.25 h,
summed over the horizon, in kWh (`Σ_k |P[k]| · 0.25 h`; the code sums `|P|` and then multiplies by 0.25 h,
which is the same). `P[k]` is the building's total modelled power at step k, so heating in one zone and
cooling in another offset each other within a step before the absolute value is taken: the energy is
"heat delivered plus heat removed" step by step, not per zone. It is a modelled quantity from simulated
valves, not a measurement and not a saving. Peak `max |P|` (the R1
PEAK24 definition). The arithmetic is byte-equal to the milestone-2 evaluation (`control_training`).
Energy basis HVAC_THERMAL only with a power model; otherwise UNAVAILABLE with energy and peak null. Cost and
CO2 are always null (thermal energy is not electricity). Models with a constant offset (`pooled`,
`per_zone`, milestone 2) carry a caveat note: the offset is counted at every step. Delta: result minus
baseline; `energy_pct` null below a 0.1 kWh baseline (contract) or when energy is unavailable; the two
bases must match. Every power zone's valve heat is required (building energy needs them all); zones outside
the power model are ignored.

**Outcome boundary** (13.15 part 4). The inputs are simulated valves only: the API has no parameter for
runs, `seg.Y`, a meter or any measured outcome. Every result carries the note that it is simulated, not
measured, and that intervention effects are not empirically validated. Comfort (S2) and stored heat are
not computed (not authorized).

**Tests** (`tests/test_scenario_kpis.py`, 54; synthetic only): hand-computed power, energy, peak and
delta for the three power structures; byte equality with the milestone-2 evaluation formula; offset and
near-zero-baseline rules (the 0.1 kWh contract threshold at its boundary); UNAVAILABLE; input checks
(shape, one run, dtype, NaN and infinity, broadcasting, missing power zones, parameter and power-model
validation); frozen results and unchanged inputs; determinism; no I/O imports; and an integration through
the 2b.3 builder and the 2b.1 simulator (HVAC_OFF on every power zone gives exactly zero modelled energy
for an offset-free model). Mutation checks: 24 mutants, 23 caught; the one not caught removes a defensive
copy that is never written to (equivalent).

**Limitations.** One run per scenario (S = 1). The power model and thermal parameters come from the caller;
in 2b.5 they come only from the execution guard's verified views. KPIs are modelled from simulated valves
and inherit the power model's limitations (12.2), the thermal models' limitations and the absence of
intervention ground truth; they are not savings.

### 13.17 Stage 2b.5: in-memory scenario orchestrator (2026-12-21; synthetic-only, authorized in 13.15)

**Purpose.** One what-if scenario end to end, in memory, through the stage 2a execution guard:
`twin/scenario_engine.run_scenario(raw_request, pairing_id)`.

**Flow.**
1. `parse_request` and `assess_validity` (2b.2), and the engine's action gate (SET_SETPOINT refused with
   422 CAPABILITY_MISSING: D-2b3-11 is not approved), before any database access.
2. `execution_guard.run_guarded`: ACTIVE pairing, manifest approval, verified artefacts, compatible views;
   the callback runs under the guard's FOR SHARE locks.
3. In the callback: the stored pairing scope is read (read-only) and cross-checked against the verified
   views (building, protocol, every scope zone's valve kind, thermal and controller structure); a mismatch
   is the guard's generic MODEL_NOT_READY. `check_capability` (2b.2). Zones simulated: the action zones,
   plus every power zone when the control model has a power model (each must be a scope zone with a
   verified controller, else 422: building energy needs them all). `load_inputs` (2b.3) on a separate
   read-only connection.
4. Per zone: baseline (constant timeline) and what-if (`zone_timeline`) through `simulate_timeline`
   (2b.1) with the verified thermal parameters and controller; zones without effectful actions reuse the
   baseline.
5. Energy and peak (2b.4) from the simulated valves; delta.
The frozen `ScenarioOutcome` carries the pairing and model identities, the normalized request, baseline,
result and delta KPIs, per-zone simulated minimum and maximum temperatures (trajectories, read-only, only
when requested), validity flags and notes, the 2b.3 input provenance and notes stating that results are
simulated replay, not measured, not validated, and which items are not applied (S2 comfort, stored heat,
D14, D-ENV, D9).

**Not done, by design.** No persistence (no `twin.scenario*` rows), no hashing, no logging, no HTTP route,
no CLI and no contract change. The production manifest is empty, so every real pairing is refused by the
guard; the engine runs only on synthetic models approved in a test's monkeypatched manifest.

**Tests as first implemented** (`2761704`, same code at the audited head `2724d7a`; historical figures,
superseded by the F1 and N1 records below; `tests/test_scenario_engine.py`, 36): the session's synthetic b-twin thermal and m2.1 control
models (trained by the real training code on synthetic data, test-scored on the synthetic test split) are
paired, composed, activated and approved in a test-only manifest; runs go through the real guard and
verified loader. Covered: baseline-only and HVAC_OFF / HVAC_REDUCE scenarios; byte equality with an
independent assembly of the stages; repeated, concurrent and reordered runs; invariance to `seg.Y`;
SET_SETPOINT and request errors refused before the guard is reached; split-policy and history refusals;
the flagged (not refused) out-of-distribution horizon; the empty manifest, unknown and retired pairings;
eight scope mismatches; a power zone outside the scope; capability errors; a failing load (no result,
locks released, next run works); a power model removed (UNAVAILABLE); broken invariants; frozen outputs;
no database writes; and the empty production manifest in a fresh interpreter. Full digital-twin suite (macOS
arm64, Python 3.12.13; Linux not tested): 2,546 passed, 3 skipped (platform `longdouble` cases), 0 failed.
Implementer's mutation checks at that head: 23 mutants, 22 caught; the survivor removes a scope check that duplicates the
guard's rule C7 (control and thermal structures already equal).

**Audit fix F1 (2026-12-22).** The independent audit of `2724d7a` found that `simulate` checked only the
building and step count of the loaded inputs: through the `loader` seam, inputs for another start were
accepted, and a missing zone without a power model gave an empty UNAVAILABLE result (not reachable from
`run_scenario`, whose loader builds every zone or refuses). `simulate` now also requires the request's
start and exactly the zones to simulate; any mismatch is the broken-invariant `AssertionError` (fixed
message), raised before any simulation or KPI. Nine tests added (45 in the file): another start (built
and relabelled), missing zones, an extra zone, a missing zone without a power model, and a pass-through
loader that gives the default path's outcome. At `d55074b`: full suite 2,555 passed, 3 skipped, 0
failed; implementer's F1 mutation checks 8 of 8 caught (the independent re-audit's own set: 10 of 11, see
below); valid-path outcomes unchanged.

**Limitations.** The callback runs under the guard's locks for the whole simulation (bounded: at most
192 steps per zone). The stored scope is trusted only after the cross-check; scope fields the views
cannot confirm (actions, setpoint policy) come from `pairing.compose_scope`. Results are modelled
quantities of the paired models on training-split replay: no forecast, no measurement, no intervention
accuracy and no savings.

**Re-audit and merge (2026-12-22).** The independent read-only re-audit of `d55074b` passed the F1 fix with
one Low test gap (N1: no test substituted one zone for another with the same count, so a count-only zone
check survived mutation) and one informational note (N2: "8 of 8" counts only the implementer's mutants).
N1 was closed in `6ab7f17` by a test only (production code unchanged): without a power model, inputs
loaded for z-2r in place of the requested z-1r are refused before any simulation or KPI; the test fails
on the old engine and is the only one that kills the count-only mutant. Engine tests 46; full suite
2,556 passed, 3 skipped, 0 failed. A fresh read-only re-audit of `6ab7f17` passed with no findings. Merged
in PR #31 (merge `dd2fc6e`); the full suite on merged `main` gave 2,556 passed, 3 skipped, 0 failed.

### 13.18 Blocked S4 items (2026-12-21)

These need real data, real models or research decisions that are not authorized; nothing was run or
changed for them.
- **2b.6 real-data runs and closure:** real-building scenario execution stays paused (13.8; 13.15 part
  3). It also needs production manifest entries (empty) for any real pairing.
- **R4 (DFAB power), R5 (SolAce power, needs approval), R6 (HVAC_OFF validity versus D9, needs approval),
  R7 (SolAce and UMAR setpoint support):** each is a real-data experiment with its own protocol and
  review (13.8), and none was started. The m2.2 protocol (13.1–13.7) fixes their rules; their real-data
  runs, and test scoring, need the owner's approval.
- **S2 comfort KPIs, stored heat, input hashing (D14), envelope checks (D-ENV), persistence, the CLI,
  HTTP routes and contract additions (M4):** not authorized (13.14 part 5, 13.15 part 3).
- **SET_SETPOINT in scenario execution:** refused by the engine until D-2b3-11 (and D5 beyond 2b.2's
  synthetic scope) is approved.

### 13.19 S4 engineering status after 2b.5 (2026-12-22)

**Merged.** Each stage 2b-α submilestone was reviewed before merging; 2b.3–2b.5 also had an independent
read-only audit and the owner's merge approval, and each merge was pinned to the audited head. SHAs are
taken from the Git history of `main`.

| Submilestone | PR | PR head | Merge commit | Merged (UTC) |
| --- | --- | --- | --- | --- |
| 2b.1 timeline simulator | #25 (closure record #26) | `6a8efed` | `9b1ac82a3c97ff1716d11030359d81ff7cc1b1ae` | 2026-12-19 21:10 |
| 2b.2 request parsing and validity | #27 (closure record #28) | `ffc3b23` | `1c611aee430607e0762ce3fc7609501f0be34c6a` | 2026-12-20 17:34 |
| 2b.3 input builder and split policy | #29 | `822b137` | `5f14b58b7e06d6738f2be4bbd2505cac1205c349` | 2026-12-21 17:44 |
| 2b.4 energy and peak KPIs | #30 | `0ac7e8b` | `945feec325bf0f30543ad8b765aed98243ab2086` | 2026-12-21 20:09 |
| 2b.5 in-memory orchestrator | #31 | `6ab7f17187b05787049d4738ca24b4c6f3757a2d` | `dd2fc6e3007baf1407e24f27a4d2e46dfe43095e` | 2026-12-22 13:59 |

Full digital-twin suite on merged `main` after #29: 2,457 passed, 2 skipped; after #30: 2,510 passed, 3
skipped; after #31: 2,556 passed, 3 skipped; 0 failed each time (macOS arm64, Python 3.12.13; Linux not
tested). The skipped cases are the platform `longdouble` checks.

**What this is and is not.** The authorized stage 2b-α engineering (2b.1–2b.5) is complete as software:
the engine runs end to end, in memory, only on synthetic models approved in a test's monkeypatched
manifest. It is not research or real-world validation. The production manifest is empty
(`APPROVED_SCENARIO_MODELS`), the protocol allowlists are `("m2", "m2.1")`, V11 is the latest migration,
and real-building scenario execution remains paused. Outputs are simulated what-if quantities on
historical (training-split) replay inputs: not measurements, not forecasts, and not evidence of an
intervention effect or an energy saving; none is claimed. Still blocked (13.18): 2b.6 real-data runs,
R4–R7, S2 comfort, stored heat, D14, D-ENV, persistence, CLI, HTTP and contracts, SET_SETPOINT. Separately,
D9 (the 6-h HVAC_OFF rule) remains unapproved and unapplied (13.15 part 3; the engine states this in its
notes); it is not a 13.18 item, though R6 there depends on it, and nothing implements it.

**Audit follow-ups.** Numbering is per audit report; severities are as reported. None blocks; none is
implemented here.

| Audit | Item | Severity | Finding | Status |
| --- | --- | --- | --- | --- |
| PR #29 | F1 | Low (pre-existing, frozen) | the frozen `data.py` "building not found" message repeats the building id the caller sent; no other identifier leaks | deferred: a fix needs a change to frozen `data.py`, which is not authorized |
| PR #29 | F2 | Low | `load_inputs` refuses a zone the building does not have as "insufficient measured history", not as a capability error; only a direct call reaches it (2b.2 and 2b.5 refuse unknown zones first) | open (optional) |
| PR #29 | F3 | Info | one mapping problem (missing, invalid or different split on any of the building's datasets) refuses every request for the building | noted: deliberately cautious, as planned |
| PR #29 | F4 | Process | the mutation scripts live only in the session scratchpad, so a reviewer cannot rerun them from the repository (also true for the 2b.4 and 2b.5 scripts) | open (process) |
| PR #30 | F1 | Low (docs) | `PROJECT_STATUS.md` still called 2b.3 in review | resolved by this status record |
| PR #30 | F2 | Low (test gap) | the 64-zone limit in `scenario_kpis` is never tested | open (optional) |
| PR #30 | F3 | Low (test gap) | the zero-step check is reached only together with a shape mismatch, never on its own | open (optional) |
| PR #30 | F4 | Info | energy is the sum over steps of the absolute total power: heating and cooling in different zones cancel within a step before the absolute value; the wording in `scenario_kpis` and 13.16 could say so | 13.16 and `PROJECT_STATUS.md` wording resolved (S4 audit follow-up docs PR); the `scenario_kpis.py` docstring is production code and is unchanged (open, optional) |
| PR #30 | F5 | Info | the extended-precision (`longdouble`) check cannot run on macOS arm64 and is skipped; Linux is not tested | open (platform limitation) |
| PR #31 | F1 | Medium | `simulate` did not check the inputs' start and zone set | resolved (`d55074b`, re-audited) |
| PR #31 | F2 | Low (test gap) | `thermal_version` / `control_version` in the outcome are never asserted | open (optional) |
| PR #31 | F3 | Low (test gap) | no test has a power zone in the scope without a verified controller (422 path in `simulation_zones`) | open (optional) |
| PR #31 | F4 | Low (test gap) | no test passes inputs built for another step count | open (optional) |
| PR #31 | F5 | Low (test gap) | the synthetic scope has no capability notes, so dropping them is not detected | open (optional) |
| PR #31 | F6 | Low (test gap) | the engine's `pairing_id` type check is not tested in isolation (the guard raises the same error) | open (optional) |
| PR #31 | F7 | Low (docs) | `PROJECT_STATUS.md` and `S4_AUTONOMOUS_PROGRESS.md` still called #29 and #30 unmerged | resolved by this status record |
| Re-audit of `d55074b` | N1 | Low (test gap) | no same-count zone substitution test | resolved (`6ab7f17`, re-audited) |
| Re-audit of `d55074b` | N2 | Info | "8 of 8" F1 mutations counted the implementer's set only | noted (re-audit of `6ab7f17`: 10 of 10 of its own set) |
| Re-audit of `6ab7f17` | — | — | no findings | — |

### 13.20 Amendment 8: real-building scenarios, service and validation (2026-12-30)

**Authorization.** On 2026-12-30 the owner asked for the remaining S4 module to be built as the project document
describes it (building state, what-if engine, scenario evaluator, API for the agent, experiments). That lifts the
pause on real-building scenario execution. Work done under it stays local until the owner approves a push.

**Decisions.**

| Item | Decision |
| --- | --- |
| Approved models | the six models behind the ACTIVE pairings of DFAB, SolAce and UMAR, frozen m1 thermal and m2.1 control, by id, version and artefact hash (`twin/manifest.py`) |
| Split (D4) | unchanged, option A: a scenario must lie in the training period. The validation year is read only by the setpoint-change experiment below; the test year is not read at all |
| SET_SETPOINT (D-2b3-11) | enabled in the engine; a pairing's scope still decides, so only the seven DFAB zones accept it, marked assumption-dependent |
| Training range (D-ENV) | start temperature, mean outdoor temperature, setpoint and length of an HVAC_OFF against the pairing's stored 1st to 99th percentiles. Outside: flagged, or refused on request |
| Input hash (D14) | SHA-256 over engine version, model ids, request and every input array |
| Comfort | asked from S2 for baseline and what-if, at every step. No answer from S2, no scenario (503) |
| Occupancy | measured (quality 0) only; otherwise the zone counts as occupied, which can only overstate discomfort. Never the synthetic schedule |
| Not done | D9 (6-h HVAC_OFF rule), stored heat, R4 to R7, SCHEDULE_SHIFT, BOPTEST. A result that ends warmer or cooler than its baseline says so (`final_temp_delta_degc`) |

**What each building supports.** DFAB: temperature, energy, all actions. SolAce and UMAR (272 to 274): temperature and
comfort for HVAC_REDUCE and HVAC_OFF; no energy (no power model) and no setpoints. ROBOD: state only.

**Experiment 1: prediction errors on measured data.** Stored when the models were accepted, not rescored. Test year,
RMSE; the reference is "stays as it is" for temperature, weather-only regression for load, yesterday's value for energy.

| Building | Temperature 6 h (K) | Temperature 24 h (K) | HVAC load, 15 min (kW) | HVAC energy, 24 h (kWh, mean 25.2) |
| --- | --- | --- | --- | --- |
| DFAB | 0.55 (0.81) | 0.75 (0.87) | 0.94 (1.01) | 13.8 (**9.8**) |
| SolAce | 0.97 (1.59) | 1.12 (1.20) | none | none |
| UMAR | 0.97 (1.05) | 1.23 (**1.11**) | none | none |

Bold: the simple reference is better. The twin should not be used to forecast a day's energy; that is S1's task.

**Experiment 2: setpoint changes people really made** (DFAB, validation year; a change of at least 1 K, one steady hour
before, six after). Thirteen changes in eight weeks. Six hours later the twin's error is 0.574 K with the change and
0.576 K with the old setpoint kept (-0.2%, 95% interval -6.0 to +0.1): **inconclusive**. Too few changes, and too small a
predicted effect (0.008 K on average), to say that the twin knows the effect of a setpoint. The changes are observed,
not controlled, so a clear result would not have been causal evidence either.

**Experiment 3: scenario accuracy on a simulated reference building** (`twin/reference.py`). A made-up two-zone building
with known 5-minute physics is run with and without each action; a twin is fitted to its noisy sensor data by the same
code as the real ones. Five buildings (seeds 20261230 to 20261234; the first was run alone first, nothing was tuned),
50 starts, seven actions, 4 h: 1,750 scenarios.

| Measure | Mean | Range over the five |
| --- | --- | --- |
| Error of the energy change (RMSE, kWh) | 2.71 | 2.29 to 3.48 |
| The same if no effect is assumed | 6.62 | 6.50 to 6.73 |
| Pairs of actions ranked correctly | 92.7% | 89.9 to 94.8% |
| Share of the best possible saving reached by the twin's choice | 96% | 95 to 99% |
| Baseline temperature error (RMSE, K) | 0.28 | 0.27 to 0.31 |
| Baseline energy error (RMSE, kWh; mean 11.6) | 3.94 | 3.33 to 4.67 |

| Action | Energy change, true / twin (kWh) | Final temperature change, true / twin (K) |
| --- | --- | --- |
| half power for 30 min | -0.50 / -0.52 | -0.01 / -0.01 |
| off for 60 min | -2.16 / -2.16 | -0.03 / -0.04 |
| off for 120 min | -4.77 / -4.50 | -0.06 / -0.08 |
| setpoint -1 K | -4.20 / -3.31 | -0.29 / -0.08 |
| setpoint +1 K | +3.69 / +3.39 | +0.25 / +0.08 |
| setpoint -2 K | -6.83 / -5.75 | -0.49 / -0.15 |
| setpoint +2 K | +6.27 / +6.01 | +0.42 / +0.15 |

Reductions and switch-offs are predicted well. For setpoints the energy is close on average, but the twin shows only
about a third of the true temperature change: its comfort answers for setpoint changes are too optimistic. This
experiment scores the method on a building whose rules are known; it does not validate the twin of a real building.

**What may be claimed.** That the twin answers what-if questions consistently, ranks actions well on a simulated
building, and predicts DFAB and SolAce temperatures better than persistence. Not that a saving it shows would be reached
in a real building: there is still no intervention ground truth.

**Items of 13.18 closed here:** 2b.6 (real-data runs, training period), S2 comfort, D14, D-ENV, persistence, HTTP and
contracts, SET_SETPOINT for DFAB. Still open: R4 to R7, stored heat, D9.

### 13.21 Amendment 9: improving the weak results (rules fixed 2026-12-30, before any fit)

The owner asked for stronger results. Three weaknesses of 13.20 have a known cause, and each gets one remedy. Models are
fitted and chosen on the training period only, by two folds (fit July 2019 to June 2020, score July 2020 to June 2021,
and the reverse; 4 days left out at the border). The validation year then confirms once. **The test year is not read.**
The validation year has been used before (model selection of milestones 1 and 2, R3, 13.20), so it is a check, not fresh
evidence. A remedy that fails its rule is reported and not adopted.

| | Remedy | Adopted if, on the training folds | and the validation year |
| --- | --- | --- | --- |
| E1 | HVAC power of SolAce and UMAR from `heating_power - cooling_power`, structure 'split' as DFAB | 15-min RMSE at least 5% below the weather-only regression on average, and below it in both folds | below weather-only |
| E2 | Daily energy that also starts from yesterday's meter: non-negative weights on the twin's energy and yesterday's energy, plus a constant (a); the same plus the change in weather since yesterday (b) | 24-h energy RMSE at least 5% below the better of twin and yesterday on average, and below it in both folds; (b) only if 2% better than (a) | below yesterday's energy |
| E3 | A share of the HVAC heat goes straight into the room air (one more parameter, `h` >= 0, in the 2R2C model) | 6-h and 24-h temperature RMSE of the building no more than 1% worse; plausible as before | the same, against the frozen model |

E3 must also bring the predicted temperature change of setpoint actions closer to the truth on simulated buildings:
developed on seeds 1 to 5, reported on seeds 101 to 105, which are run once at the end. The reference building itself
is not changed.

**Results (2026-12-30).** RMSE; fold A is fitted on the first training year and scored on the second, fold B the reverse.

E1, 15-min HVAC power (kW), twin against weather-only:

| Building | Fold A | Fold B | Validation | Decision |
| --- | --- | --- | --- | --- |
| SolAce | 0.592 / 0.628 | 0.468 / 0.597 | 0.408 / 0.492 | adopted |
| UMAR | 0.827 / 0.944 | 0.685 / 0.875 | 0.994 / 1.004 | adopted; on validation only 1% better |

E2, energy of 24 h (kWh), new estimate (b) against the better of twin and yesterday on the folds, yesterday on validation:

| Building | Fold A | Fold B | Validation (new / yesterday / twin alone; mean) | Decision |
| --- | --- | --- | --- | --- |
| DFAB | 9.22 / 10.44 | 8.31 / 11.10 | 7.06 / 9.96 / 9.98; 32.2 | adopted: 29% better than yesterday (95% CI 22 to 34) |
| UMAR | 9.32 / 10.63 | 8.75 / 9.65 | 9.08 / 10.91 / 14.78; 22.4 | adopted: 17% better (6 to 27) |
| SolAce | 7.27 / 7.10 | 6.41 / 7.63 | 5.70 / 7.00 / 7.88; 14.8 | **not adopted**: worse than yesterday in fold A, although better on validation |

(b) was 3 to 4% better than (a) on average for DFAB and UMAR, so (b) is used. Like every scenario it uses the recorded
weather of the day, which yesterday's meter does not; with a weather forecast the gain would be smaller.

E3, heat share into the air: **failed**. In DFAB and SolAce `h` came out at or near 0 (or, once, at its upper bound with a
worse error). In UMAR it was large and lowered the 6-h and 24-h temperature errors of rooms 272 and 273, but on fold A
both rooms became physically implausible and the power error rose above weather-only, so it fails there too. For the development buildings (seeds 1 to 5) the usual selection rule never picked the larger model, so
the results did not change. The code was removed and seeds 101 to 105 were not used. A setpoint's effect on temperature
stays understated. The 41 clean setpoint changes of DFAB (training and validation, mean 5.2 K) say the same: after 6 h
the room had moved 0.035 K per K (95% CI 0.012 to 0.068), the twin says 0.002; the valve moved 0.074 per K (0.055 to
0.093), the twin says 0.042 (0.026 to 0.055). A possible cause, not tested: fitting on data where the controller reacts
to the temperature hides the effect of heat.

**Limits.** Without yesterday's meter the twin's own day is still weak: it runs 10.3 kWh too low for UMAR and 3.8 kWh too
low for SolAce on validation (means 22.4 and 14.8), so `baseline.energy_kwh` there is a rough figure. UMAR's meter also
covers rooms 275 and 276, which the twin does not simulate; adding their valves to the fit lowers the cooling coefficient
from 6.8 to 5.6. The estimate describes the day without actions; `delta` stays the twin's own difference.

**What was built.** `twin/energy_upgrade.py` makes a new control model from a frozen one: the controllers are copied
unchanged, a power model (E1) and the daily weights (E2, `twin/daily_energy.py`) are added. 24-h scenarios answer
`expected_daily_energy_kwh` when the model has the weights (contract 1.3.0). Candidates, stored with DRAFT pairings:

| Building | Control model | Pairing |
| --- | --- | --- |
| DFAB | `c3d3659b-4222-4d89-903c-6fcc6619a3e7` | `4ddf31ad-4b4a-58e2-682d-d5af8f08c50d` |
| SolAce | `0c6e0700-bd9f-4d1d-8332-634bc8de04be` | `495703b2-128c-b33c-fa17-6e6223cebb77` |
| UMAR | `770a939a-81ac-42ed-84c7-150bf20017ee` | `75caa8ed-fce6-c71c-45c9-e83e200c7de8` |

They serve nothing yet. The only failed activation check is `control_test_scored`. **Owner decision:** score each once on
the test year, then list it in `twin/manifest.py` and activate its pairing. Until then the models of amendment 8 answer.

**Test scoring (approved by the owner on 2026-12-30; rule written before the test year was read).** Each candidate is
scored once and every number is reported. Going live is recommended for a building only if, on the test year, what the
candidate adds beats its simple reference: power below weather-only (SolAce, UMAR), daily estimate below yesterday's
energy (DFAB, UMAR). Nothing is refitted afterwards. Activation is a separate owner decision.

**Test results (July 2022 to June 2023, scored once on 2026-12-30; RMSE, simple reference in brackets).**

| Building | 15-min power (weather-only), kW | Energy of 24 h: daily estimate (yesterday), kWh | Twin's own day, kWh; bias | Metered mean, kWh | Rule |
| --- | --- | --- | --- | --- | --- |
| DFAB | 0.943 (1.012), as before | 8.67 (9.80) | 13.77; +2.5 | 25.2 | passed: 12% better than yesterday |
| SolAce | 0.401 (0.461) | none (5.77) | 7.43; -2.0 | 13.0 | passed: 13% better than weather-only |
| UMAR | 1.064 (0.972) | 10.16 (11.08) | 16.66; -9.8 | 22.2 | **failed**: power 9% worse than weather-only, although the daily estimate is 8% better |

DFAB's gain is smaller than on validation (29%), and its estimate runs 2.9 kWh too high. Going live is recommended for
DFAB and SolAce, not for UMAR. For SolAce the energy of a whole day stays worse than yesterday's meter.

**Local activation (2026-12-30, approved by the owner for this computer only).** Nothing was pushed, merged or deployed.
No model was retrained and the test year was not read again.

| Building | Active control model | Version | Pairing | Replaces (kept, still approved) |
| --- | --- | --- | --- | --- |
| DFAB | `c3d3659b-4222-4d89-903c-6fcc6619a3e7` | `pi-20261230123218-b13c743b` | `4ddf31ad-4b4a-58e2-682d-d5af8f08c50d` | `90c0fa5c-c8f2-4d9a-a058-afec4e15f82c`, `pi-20261209104457-4f10aaba`, pairing `0ecb5982-fe7d-5d44-2030-433d52637ff1` (RETIRED) |
| SolAce | `0c6e0700-bd9f-4d1d-8332-634bc8de04be` | `pi-20261230123206-fce0b3dd` | `495703b2-128c-b33c-fa17-6e6223cebb77` | `13ce60bb-7d45-4d6b-840e-1cc48479e562`, `pi-20261209104436-60b834d6`, pairing `d8313693-e5ab-e527-0184-4e045c9974af` (RETIRED) |
| UMAR | `6688670c-a694-4e4b-be07-a72d8767e8e6`, unchanged | `pi-20261209104505-5f057120` | `dabf6ada-5e85-2f77-371b-0379df30d133` | none; the failed candidate `770a939a-81ac-42ed-84c7-150bf20017ee` stays DRAFT and is not in the manifest |

*Changes.* Two entries added to `twin/manifest.py` (artefacts `022f4fa2...` and `5e405172...`), none changed; the pinned
lists in `tests/test_manifest.py` and `tests/test_scenario_engine.py` updated. The thermal models are the same. No row of
`ml.model` changed; only the status, activation time and checks of the four pairings did.

*Checks on the running service.* 36 requests (three buildings, two dates, 2 and 24 h, three actions) were asked before,
after activation, after rollback and after the second activation. After rollback all 36 answers equalled the first ones;
UMAR's never changed. DFAB keeps its energy, deltas and temperatures and gains `expected_daily_energy_kwh` (33.9 kWh for
2020-07-15 08:00 UTC; the twin's own day 29.7). SolAce keeps its temperatures and gains energy (HVAC off for 1 h:
-0.49 kWh of 1.53 over 2 h in July, -0.80 of 4.16 in January). The 24-h requests for January were refused before and
after, for a gap in the measured history. `check-digital-twin.py`: 0 failures.

*Tests.* Digital twin 2,628 passed, 1 failed, 3 skipped; other Python services 603 passed; backend 84 passed; contracts 0
failures. The failure is in `test_execution_guard_db.py`, which counts database connections immediately after they are
closed, before PostgreSQL has always ended them. It hits a different case from run to run, also happens in the code from
before this amendment (4 of 10 repeated runs), and the file passed 3 of 3 times on its own. The test was not changed.

*Rollback.* `./infrastructure/scripts/run-ml.sh twin twin.experiments pairing-activate --pairing <old pairing> --replace`,
once per building. No code change is needed. Backup: `data/derived/backups/before-s4-amendment9-activation`; image
`buildingmind-digital-twin:before-amendment-9-activation`.

*Remaining limitations.* SolAce's energy over a whole day is weaker than yesterday's meter (test RMSE 7.43 against 5.77
kWh). SolAce now needs complete data from both its rooms, since building energy needs both. DFAB's daily estimate runs 2.9
kWh too high on the test year and uses recorded weather. The effect of setpoints on temperature stays understated. UMAR
has no energy. Savings are simulated: there is no intervention ground truth.

### 13.22 Amendment 10: the fast response of a room (rules written 2026-12-30, before any fit)

**Correction to 13.20.** "Reductions and switch-offs are predicted well" holds for energy and for the temperature at the end
of the 4 hours only. During the action the twin is far off: on development building 1 two hours without HVAC cool the rooms
by 0.39 K, the twin says 0.08 K. The room air reacts to a change of heat within about an hour; the twin has no such part.
E3 could not find it because a 24-h fit is dominated by other influences, and because the controller heats when the room is
cold, which hides the effect of heat.

| | Remedy | Fitted on |
| --- | --- | --- |
| E4 | Room temperature = frozen model + x, where x follows the heat q: x' = x + r (h q - x), h >= 0, 0 < r <= 1. One r and h per building | only the hours after setpoint changes, which do not depend on the room's temperature; compared with runs at the same hour without a change |
| E5 | The error the frozen model made over the last 24 h is carried forward: + k (1 - exp(-t/tau)) times that error, 0 <= k <= 1 | all training runs |

Folds, embargo and validation as in 13.21. **No test year.** E4 is adopted for a building if all hold: (1) simulated
buildings, seeds 201 to 205, run once at the end: RMSE of the temperature change over all actions and steps at least 30%
lower, energy-change RMSE at most 5% higher; (2) both folds: error of the measured response to setpoint changes lower than
the frozen model's, and temperature RMSE at 1, 6 and 24 h at most 1% higher on average; (3) the same on validation. A
building with fewer than 10 setpoint changes in a fold cannot be judged and keeps its model. E5 is adopted if the mean
of the 6-h and 24-h temperature RMSE is at least 3% lower on average over the folds, lower in both, and lower on
validation. Development on seeds 1 to 5.

**Results (2026-12-30). E5 passed for DFAB and SolAce; E4 is not adopted. The test year was not read.**

E4, development buildings 1 to 5: RMSE of the temperature change 0.232 to 0.147 K (-37%), but energy-change RMSE +7.3%,
above the 5% limit. Real buildings: UMAR's temperature RMSE rose 6.0% and 7.8% (limit 1%). DFAB has 26 and 2 setpoint
changes in the folds and SolAce 1 and 4, too few to judge under rule (2). No building could adopt it, so
buildings 201 to 205 were not run and the code was not added. **The understated fast temperature response remains.** Closing
it needs setpoint or on/off changes made on purpose in a real building.

E5, closed-loop temperature RMSE (K), mean over zones, held-out fold (fitted on the other):

| Building, fitted on | 6 h | 24 h | Mean of both |
| --- | --- | --- | --- |
| DFAB, A | 0.516 to 0.506 | 0.722 to 0.664 | -5.5% |
| DFAB, B | 0.556 to 0.553 | 0.730 to 0.697 | -2.8% |
| SolAce, A | 1.015 to 0.997 | 1.256 to 1.181 | -4.1% |
| SolAce, B | 1.003 to 0.977 | 1.213 to 1.161 | -3.6% |
| UMAR, A | 1.258 to 1.239 | 1.396 to 1.385 | -1.2% (failed) |
| UMAR, B | 1.258 to 1.254 | 1.264 to 1.262 | -0.2% (failed) |

Validation, 24 h: DFAB 0.656 to 0.612 K, SolAce 1.217 to 1.155 K; mean of 6 and 24 h -4.3% (95% interval -5.8 to -2.8) and
-2.9% (-3.7 to -2.0). At 6 h the gain is about 1% or less; most of it is at 24 h.

*Deviation.* Validation was looked at twice. The first form also passed the corrected temperature to the controller (-4.0% and
-2.8%). The second corrects only the reported temperature. It was built because it leaves energy and all differences between
with and without the actions exactly as they are; both forms pass every E5 rule.

*Built in* (`twin/carry.py`): an optional `carry` (k, tau) per room in a control model. Scenario temperatures and comfort then
include the carried error and say so in `validity_notes`. Energy, valves and temperature differences do not change.
Scenarios start in the training period, where k and tau were fitted, so scenario results are not evidence of the gain.

*Candidates*, local, not scored on the test year, not in the manifest, not active: DFAB
`b859ebe9-b375-4187-af98-171cb086b8d7` (pairing `33dd4af8-8ac6-b1a5-aa9d-518a44bbd678`, DRAFT), SolAce
`fab191c0-fd32-4c2a-8e31-d17f19053163` (pairing `63017a00-186b-7caf-c664-7b677fc06724`, DRAFT). With the new code and the
unchanged active models, 36 live answers are identical to before.

**Test scoring of the E5 candidates (approved by the owner on 2026-12-30; rule written before they were scored).** Both
are scored once and every horizon is reported. Going live is recommended for a building only if, on the test year, the mean
of the 6-h and 24-h closed-loop temperature RMSE with the carried error is lower than that of the same model without it,
and the 1-h RMSE is not more than 1% higher. Nothing is refitted afterwards. The manifest entry and activation are separate
owner decisions.

**Test results (July 2022 to June 2023, scored once on 2026-12-30; closed-loop temperature RMSE in K, without and with the
carried error).**

| Building | 1 h | 6 h | 24 h | Mean of 6 and 24 h | Persistence, 24 h | Rule |
| --- | --- | --- | --- | --- | --- | --- |
| DFAB | 0.238 to 0.237 | 0.548 to 0.542 | 0.724 to 0.679 | -3.9% | 0.875 | passed |
| SolAce | 0.416 to 0.403 | 0.964 to 0.959 | 1.125 to 1.068 | -2.9% | 1.217 | passed |

The 24-h error is 6.2% (DFAB) and 5.0% (SolAce) lower, and lower in all nine rooms; at 6 h the gain is 1% or less. This is
close to validation (-4.3% and -2.9%). Power and energy scores are those of the active models. The rule asked only for a
lower error; no confidence interval was computed on the test year. Going live is recommended for both. They remain DRAFT
pairings, not in the manifest.

**Local activation (2026-12-30, approved by the owner for this computer only).** Nothing was pushed, merged or deployed. No
model was retrained and the test year was not read again.

| Building | Active control model | Pairing | Replaces (kept, still approved) |
| --- | --- | --- | --- |
| DFAB | `b859ebe9-b375-4187-af98-171cb086b8d7`, `pi-20261230130452-52e4269e` | `33dd4af8-8ac6-b1a5-aa9d-518a44bbd678` | pairing `4ddf31ad-4b4a-58e2-682d-d5af8f08c50d` (RETIRED) |
| SolAce | `fab191c0-fd32-4c2a-8e31-d17f19053163`, `pi-20261230130443-66b9fa4c` | `63017a00-186b-7caf-c664-7b677fc06724` | pairing `495703b2-128c-b33c-fa17-6e6223cebb77` (RETIRED) |
| UMAR | unchanged | `dabf6ada-5e85-2f77-371b-0379df30d133` | none |

Two manifest entries added, none changed; the pinned lists in the tests updated. No row of `ml.model` changed. The same 36
requests as in 13.21 were asked before, after activation, after rollback and after the second activation: after rollback
all equalled the first ones, and UMAR's never changed. For DFAB and SolAce only temperatures, comfort values, the note and
the model version change. Energy and savings do not. Comfort hours can move noticeably, because a small shift crosses a comfort
limit: DFAB, 24 h from 2020-07-15 08:00 UTC, 8.5 to 16.0 zone-hours outside the limits, equally with and without the actions.

*Tests.* Digital twin 2,636 passed, 3 skipped (with the uncommitted correction of `test_execution_guard_db.py`; without it
that file can fail from time to time); other Python services 603, backend 84, contracts and `check-digital-twin.py` 0 failures.

*Rollback.* As in 13.21, with the two replaced pairings above. Backup `data/derived/backups/before-s4-amendment10-activation`,
image `buildingmind-digital-twin:before-amendment-10-activation`.

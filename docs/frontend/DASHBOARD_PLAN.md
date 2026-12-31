# Dashboard implementation plan

Written 2026-12-31, before the first line of frontend code. `frontend/` was empty: there is nothing to reuse and nothing
to rewrite. The stack is the one recorded in ARCHITECTURE section 3.

## 1. What the platform really offers

| Area | Endpoint | DFAB | SolAce | UMAR | ROBOD |
| --- | --- | --- | --- | --- | --- |
| Measured series | `GET /telemetry/series` | yes | yes | yes | yes, room meters only |
| Energy forecast 15/30/60 min, 24 h | `POST /forecasts` | yes | yes (gross load) | yes | no building meter |
| Occupancy and comfort forecast | `POST /occupancy/predict`, `/comfort/forecast` | no occupancy sensors | presence | no occupancy sensors | presence and count |
| Anomaly events | `/anomalies` | yes | yes | yes | yes |
| Twin scenarios | `POST /twin/scenarios` | setpoint, reduce, off | reduce, off | temperature only, no energy | no twin |
| Decision cycles | `/agent/*` | HVAC | HVAC | no energy model | lighting only |

Facts that shape the design:

- **The data is a historical record**, not a live feed (NEST July 2019 to June 2023, ROBOD September to December 2021).
  The app therefore runs on a *replay moment*. It never says "live".
- Twin scenarios and decision cycles exist only for July 2019 to June 2021.
- Actions are applied to a simulation, never to a building.
- Forecasts exist at four horizons only. A 24-hour curve is drawn from forecasts that were issued 24 hours before each
  point, so nothing after the replay moment leaks into it.

### Gap found

`GET /models` is in the backend contract (`listAllModels`) and every Python service serves its list, but the backend never
had a controller for it. It is implemented as a read-only pass-through with **no contract or schema change**. The training
and activation routes stay unimplemented: activation is a deliberate manual step.

## 2. Design direction: the survey sheet

The interface borrows from architectural section drawings and measuring instruments, not from admin templates.

- **Replay rail** (signature element). A dark strip along the bottom holds the whole measured record of the building. Its
  yellow playhead is the moment every page shows. Drag it, step it or let it run.
- **Provenance is the colour system.** One meaning, one mark, everywhere:

  | Meaning | Colour | Mark |
  | --- | --- | --- |
  | Measured | ink | solid line |
  | Predicted | cobalt, as in a blueprint | dashed line and interval band |
  | Simulated | plum | dotted line, hatched fill |

- **Section drawing.** Each building is drawn from its real zones; room colour is measured air temperature.
- **Rules, not cards.** Sections are separated by hairlines and whitespace on a cool mineral ground. Corners are square to
  2 px. No gradients, glow or glass.
- **Type.** Archivo at expanded width for headings and figures, IBM Plex Sans for text and tabular numbers.
- **Each page has its own composition.** The digital twin is a dark drawing stage, decisions are a process line, anomalies
  are a time field.

## 3. Structure

```text
frontend/src/
  app/       providers, router, theme, shell (header, replay rail, notifications)
  pages/     one file per route, composition only
  features/  buildings, forecasting, comfort, anomalies, twin, agent: hooks, logic, parts
  shared/    api (generated types, client, errors), auth, ui (chart, panel, states), lib (time, units, statistics)
```

| Route | Page | Lead element |
| --- | --- | --- |
| `/` | Command | measured load running into its forecast |
| `/buildings` | Building Explorer | the four buildings drawn side by side |
| `/forecast` | Energy forecasting | actual against predicted, with interval |
| `/comfort` | Occupancy and comfort | presence ribbon by room |
| `/anomalies` | Anomalies | time field of events and an investigation sheet |
| `/twin` | Digital twin | section drawing with scenario bench |
| `/decisions` | Decisions | observation to verification process line |

Server data lives in TanStack Query, interface state in Zustand, building and moment in the URL so a view can be shared.

## 4. Safety rules in the interface

- Roles hide or disable what the backend would refuse; the backend still decides.
- Approve, reject, autonomy and kill-switch changes always pass a confirmation dialog that names the effect.
- Status words come from the backend record. `APPROVED` is never shown as applied; `APPLIED` reads "applied in simulation".
- The twin's refusals and validity notes are shown as returned.
- The language model that explained a decision is named. Cycles without one say "no language model".
- No demo data. If something is unavailable, the page says why.

## 5. Order of work

1. Backend `GET /models`, with tests. 2. Tokens, theme, shell, login. 3. Command and Buildings. 4. Forecast, Comfort,
Anomalies. 5. Twin, Decisions. 6. Unit tests, browser tests at four sizes, README.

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

## 2. Design direction: dark operations view

Redesigned at the owner's request after the first version ("survey sheet", light) was found confusing. One dark theme.

- **Sidebar with named pages** in three groups: Look, Understand, Act. Open alerts and waiting decisions are counted there.
- **Time control in the top bar**: one hour back or on, play, and a panel with the date and the whole measured record.
- **Every page starts the same way**: its name, one sentence with the present answer, then tabs. One part is shown at a time.
- **Provenance is the colour system.** One meaning, one mark, everywhere:

  | Meaning | Colour | Mark |
  | --- | --- | --- |
  | Measured | white | solid line |
  | Predicted | orange | dashed line and interval band |
  | Simulated | teal | dotted line, hatched fill |

  The replay moment is a purple line. Orange is also the accent of buttons; severities carry their own shapes.
- **Section drawing.** Each building is drawn from its real zones; room colour is measured air temperature.
- **Type.** Archivo for headings and figures, IBM Plex Sans for text and tabular numbers.

## 3. Structure

```text
frontend/src/
  app/       providers, router, theme, shell (sidebar, top bar, time control, notifications)
  pages/     one file per route, composition only
  features/  buildings, forecasting, comfort, anomalies, twin, agent: hooks, logic, parts
  shared/    api (generated types, client, errors), auth, ui (chart, panel, states), lib (time, units, statistics)
```

| Route | Page | Lead element |
| --- | --- | --- |
| `/` | Overview | the building now, four numbers, energy, what needs a look |
| `/buildings` | Building Explorer | the four buildings drawn side by side |
| `/forecast` | Energy forecasting | actual against predicted, with interval |
| `/comfort` | Occupancy and comfort | presence ribbon by room |
| `/anomalies` | Alerts | list of events with an investigation sheet, timeline |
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

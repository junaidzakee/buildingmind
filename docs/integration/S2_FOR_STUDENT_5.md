# Using S2 (occupancy and comfort) from the agent and the optimiser

Contract: [`occupancy-comfort.v1.yaml`](../../contracts/openapi/occupancy-comfort.v1.yaml) 1.4.0. Working example: [`student5_client.py`](../../ml-services/occupancy-comfort/examples/student5_client.py). All answers below are real, shortened with `…`: ROBOD room 1, 29 September 2021, 12:00 in Singapore.

**Token.** Your services have their own Keycloak clients: `bm-agentic-ai` (`occupancy:read`, `comfort:evaluate`) and `bm-optimization` (`comfort:evaluate`). Create them with `create-service-clients.sh`; get tokens with `bm_common.service_token`. Never pass on a user's token. Other services' scopes are added when you build those calls.

## Which question goes where

| Question | Call |
| --- | --- |
| Who is there now, who is expected? | `POST /v1/occupancy/predict` |
| The same, and will it be comfortable? | `POST /v1/comfort/forecast` (contains the occupancy answer; do not ask for both) |
| Which limits apply to this zone? | `GET /v1/comfort/constraints` |
| Are these (simulated) conditions comfortable? | `POST /v1/comfort/evaluate` |
| How comfortable was the zone in a past period? | `GET /v1/comfort/zones/{zone_id}/score` |
| What happens, or how much energy is used, if I change a setpoint? | **Not S2.** S4 `POST /v1/twin/scenarios:batch`. The PMV forecast assumes the building goes on as before; it is not a what-if |

```text
POST /v1/occupancy/predict   {"building_id":"b-robod","zone_ids":["z-robod-room1"],"issue_time":"2021-09-29T04:00:00Z","horizons_min":[60]}
→ {"data_through":"2021-09-29T04:15:00Z","predictions":[{"zone_id":"z-robod-room1",
   "current":{"count":19.0,"presence":true,"source":"MEASURED_COUNT","measured":true},
   "forecast":[{"horizon_min":60,"lead_time_min":45,"target_time":"2021-09-29T05:00:00Z","presence_prob":0.9665,"count":14.87,…}],…}],…}

POST /v1/comfort/forecast    (same request)
→ {…,"forecasts":[{…,"forecast":[{…,"air_temperature_degc":25.55,"pmv":0.013,"ppd":5.0,"within_limits":true,
   "limits":{"t_min_degc":19.0,"t_max_degc":27.0,…},"allowed_range":{"t_min_degc":24.15,"t_max_degc":26.86,"room_to_raise_k":1.31,…}}],…}]}

GET /v1/comfort/constraints?zone_id=z-robod-room1&time=2021-09-29T04:00:00Z
→ {"pmv_min":-0.5,"pmv_max":0.5,"t_min_degc":19.0,"t_max_degc":27.0,"hard_t_min_degc":18.0,"hard_t_max_degc":28.0,
   "strictness":"OCCUPIED_LOW","basis":"occupancy_count=19 < 20 (measured at 2021-09-29T04:00:00Z)",…}

POST /v1/comfort/evaluate    {"items":[{"ref":"room1+2K","air_temperature_degc":27.5,"relative_humidity_pct":78,"air_velocity_mps":0.2,"outdoor_temperature_degc":30.4}]}
→ {"results":[{"ref":"room1+2K","pmv":0.535,"ppd":10.98,"comfort_class":"WARM","within_limits":false,…}],…}

GET /v1/comfort/zones/z-robod-room1/score?start=2021-09-29T00:00:00Z&end=2021-09-30T00:00:00Z
→ {"comfort_score":0.8417,"violation_zone_h":6.75,"mean_pmv":0.434,"assessed_h":11.0,"unknown_occupancy_h":0.0,…}
```

In the zone score, `unknown_occupancy_h` is the part of `assessed_h` in which nobody knows whether people were there: no reading, or a value filled in over a gap. These hours are scored as occupied. Only measured empty steps are left out. If this part is large, read the score with care.

## Time

- A 15-minute step is named by its start. Pass the **last completed step** as `issue_time`: at 09:17 pass 09:00.
- `data_through` is where the data end (09:15). `lead_time_min` is the real time ahead of that: `horizon_min` − 15. So horizon 15 is the step that is starting now.

## Errors

| Answer | Meaning | What to do |
| --- | --- | --- |
| 400 `VALIDATION_FAILED` | The request is wrong; or, with `errors[].field = issue_time`, **there is no occupancy reading for that step** | Fix the request; for a missing reading: UNKNOWN |
| 404 `NOT_FOUND` | Unknown building or zone | Fix the request |
| 409 `MODEL_NOT_READY` | No active model for this building | UNKNOWN. `comfort/constraints` with `time` still works: it needs no model |
| 422 `CAPABILITY_MISSING` | The zone has no such sensor (`missing` names it) | UNKNOWN, permanently for this zone |
| 503, 5xx, timeout, no token | S2 or Keycloak is down | UNKNOWN, try again next cycle |
| 401, 403 | Your token or its scope | Get a new token; then check the Keycloak client |

**UNKNOWN is not "empty".** Treat the zone as occupied and do not set it back. The same holds for `current.measured = false` (the value was filled in over a gap) and for old data. `comfort/constraints` without `time` and count gives the strictest band. With `time` it gives the same band when an empty step was only filled in over a gap; `basis` then says "occupancy unknown … filled in over a gap". Only a measured empty step gets 16 to 30 °C.

## Who enforces the limits

- `limits.t_min_degc` and `t_max_degc` are hard limits for every plan and every setpoint you propose; PMV within ±0.5 applies whenever people are present. The wider `hard_t_*` values are the last line for the action guard, not room to use.
- `allowed_range` is where both hold with the present weather, clothing and humidity. It can be null, when they contradict each other: then do not change the setpoint.
- S2 only informs. **You** must keep the limits in the optimiser and the comfort check; the backend's action service has the last word and is the only one that writes a setpoint.

## Control advice (simulated, validation data)

1. **Start from measured occupancy now.** Against heating or cooling around the clock it used 21.7% less electricity on ROBOD and 52.9% on SolAce, with 18 and 698 occupied hours outside the comfort limit. Against a timetable that keeps ROBOD's people comfortable it is 12%, and all of ROBOD's saving comes from the night.
2. **Add predicted arrivals where comfort on arrival matters** (`presence_prob` ≥ 0.5 within 30 minutes): 11 instead of 18 hours outside on ROBOD for 0.6% more electricity than rule 1; on SolAce 645 instead of 698 for 2.5% more. It buys comfort, not energy. In rooms with regular days, 60 minutes ahead avoids 12 of ROBOD's 18 hours for 2.5% more.
3. **Do not ease off on predicted departures.** It saves 0 to 3% and costs some comfort.
4. **Do not use "fewer than 5 people" as a comfortable baseline.** It left people too warm in 382 of 766 occupied hours on ROBOD.
5. **Setback:** 16 to 30 °C is the widest band allowed, not a target. Start with 20 to 27 °C: 16.1% saving and no hour outside on ROBOD. Not proven to be the best.
6. **Keep each state for at least 30 minutes**, as the study did.

**Limits:** 23 dates of ROBOD, one building per climate, a simple room model, no moisture removal, assumed floor area and fan. Slow radiant rooms such as SolAce stay too cold for many hours after a setback.

**Never claim** that a real building saved energy, or that S2 or your agent will save these percentages in one. Write "simulated saving".

## The example client

`Student5Client.advise(building_id, zone_id, now)` returns `state` (COMFORT, PRECONDITION, SETBACK, UNKNOWN), `reason`, `limits`, `data_through` and `data_age_min`. It follows rules 1 to 3 and never acts. Rule 6 needs memory, so it is yours.

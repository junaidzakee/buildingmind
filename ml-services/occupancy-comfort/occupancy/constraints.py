"""Occupancy-dependent comfort limits for the agent's comfort check and the optimiser.

Project decision: the PMV target is +-0.5 whenever people are present; a temperature band is the
hard limit the action guard enforces. Bands (degC):

| strictness    | when                       | PMV        | soft band | hard band |
| OCCUPIED_HIGH | count >= 20, or unknown    | -0.5..0.5  | 20..26    | 18..28    |
| OCCUPIED_LOW  | 0 < count < 20 or presence | -0.5..0.5  | 19..27    | 18..28    |
| UNOCCUPIED    | count 0 / no presence      | -1.0..1.0  | 16..30    | 16..30    |

Unknown occupancy gets the strictest band. The unoccupied PMV band is nominal: nobody is
there to feel it, and the setback band protects the building and the recovery time.
"""

from __future__ import annotations

from typing import Any

HIGH_COUNT = 20
BANDS = {
    "OCCUPIED_HIGH": {"pmv_min": -0.5, "pmv_max": 0.5, "t_min_degc": 20.0, "t_max_degc": 26.0,
                      "hard_t_min_degc": 18.0, "hard_t_max_degc": 28.0},
    "OCCUPIED_LOW": {"pmv_min": -0.5, "pmv_max": 0.5, "t_min_degc": 19.0, "t_max_degc": 27.0,
                     "hard_t_min_degc": 18.0, "hard_t_max_degc": 28.0},
    "UNOCCUPIED": {"pmv_min": -1.0, "pmv_max": 1.0, "t_min_degc": 16.0, "t_max_degc": 30.0,
                   "hard_t_min_degc": 16.0, "hard_t_max_degc": 30.0},
}


def strictness(count: float | None, presence: bool | None) -> tuple[str, str]:
    if count is not None:
        if count <= 0:
            return "UNOCCUPIED", f"occupancy_count={count:g} = 0"
        if count >= HIGH_COUNT:
            return "OCCUPIED_HIGH", f"occupancy_count={count:g} >= {HIGH_COUNT}"
        return "OCCUPIED_LOW", f"occupancy_count={count:g} < {HIGH_COUNT}"
    if presence is not None:
        return ("OCCUPIED_LOW", "presence=true, count unknown") if presence else ("UNOCCUPIED", "presence=false")
    return "OCCUPIED_HIGH", "occupancy unknown; strictest band"


def constraints(zone_id: str, count: float | None, presence: bool | None, source: str | None = None) -> dict[str, Any]:
    level, basis = strictness(count, presence)
    return {"zone_id": zone_id, **BANDS[level], "strictness": level,
            "basis": basis + (f" ({source})" if source else "")}

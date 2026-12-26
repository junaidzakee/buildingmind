"""Occupancy-dependent comfort limits for the agent's comfort check and the optimiser.

Project decision: the PMV target is +-0.5 whenever people are present; a temperature band is the
hard limit the action guard enforces. Bands (degC):

| strictness    | when                       | PMV        | soft band | hard band |
| OCCUPIED_HIGH | count >= 20, or unknown    | -0.5..0.5  | 20..26    | 18..28    |
| OCCUPIED_LOW  | 0 < count < 20 or presence | -0.5..0.5  | 19..27    | 18..28    |
| UNOCCUPIED    | count 0 / no presence      | -1.0..1.0  | 16..30    | 16..30    |

Unknown occupancy gets the strictest band, and so does an empty step that was not measured but
filled in over a gap (for_filled). The unoccupied PMV band is nominal: nobody is
there to feel it, and the setback band protects the building and the recovery time.

A measured count decides alone. A forecast has two separate predictions, a presence probability
and a count, which can disagree: for_prediction treats a zone as occupied if either says so.
"""

from __future__ import annotations

from typing import Any

HIGH_COUNT = 20
LIKELY = 0.5   # a predicted presence probability from here on means occupied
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


def uncounted(count: float | None, presence_prob: float | None) -> bool:
    """Someone is likely there although the predicted count is 0: the count is then not usable."""
    return presence_prob is not None and presence_prob >= LIKELY and count is not None and count <= 0


def predicted_strictness(count: float | None, presence_prob: float | None) -> tuple[str, str]:
    """The one rule for predicted occupancy. The count only chooses between the low and high band."""
    likely = None if presence_prob is None else presence_prob >= LIKELY
    if uncounted(count, presence_prob):
        return "OCCUPIED_LOW", (f"presence_prob={presence_prob:g} >= {LIKELY:g} although occupancy_count={count:g}; "
                                "a likely occupied zone keeps the occupied limits")
    return strictness(count, likely)


def for_prediction(zone_id: str, count: float | None, presence_prob: float | None, source: str | None = None) -> dict[str, Any]:
    return _limits(zone_id, *predicted_strictness(count, presence_prob), source)


def constraints(zone_id: str, count: float | None, presence: bool | None, source: str | None = None) -> dict[str, Any]:
    return _limits(zone_id, *strictness(count, presence), source)


def for_filled(zone_id: str, count: float | None, presence: bool, source: str) -> dict[str, Any]:
    """Occupancy filled in over a gap is a guess: "occupied" keeps its limits, "empty" counts as unknown."""
    level, basis = strictness(count, presence)
    if level == "UNOCCUPIED":
        level, unknown = strictness(None, None)
        basis = f"{unknown}: {basis} is a guess"
    return _limits(zone_id, level, basis, source)


def _limits(zone_id: str, level: str, basis: str, source: str | None) -> dict[str, Any]:
    return {"zone_id": zone_id, **BANDS[level], "strictness": level,
            "basis": basis + (f" ({source})" if source else "")}

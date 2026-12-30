"""J = alpha*E + beta*C + gamma*D of one simulated candidate, and whether it is feasible.

Definitions: docs/research/S5_AGENTIC_AI.md section 3. The twin understates how much a room's temperature reacts
within the first hours, so every temperature change is multiplied by SAFETY_FACTOR before it is judged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from bm_common.problems import ApiError
from optimization.problem import Weights

SAFETY_FACTOR = 5.0                 # 0.39 K in the reference building against 0.08 K in the twin (S4 doc 13.22)
DEVIATION_SCALE_K = 2.0
WORSE_K = 0.1                       # a zone already outside a limit may not go further out than this


@dataclass(frozen=True)
class Outcome:
    candidate_id: str
    actions: tuple[dict[str, Any], ...]             # without the zones left alone
    E: float
    C: float
    D: float
    saving_pct: float
    energy_kwh: float
    violation_zone_h: float
    max_abs_pmv: float | None
    feasible: bool
    reasons: tuple[str, ...]

    def objective(self, w: Weights) -> float:
        return w.alpha * self.E + w.beta * self.C + w.gamma * self.D

    def rank(self, w: Weights) -> tuple[bool, float, float, int]:
        """Feasible first, then J, then energy, then fewer actions."""
        return not self.feasible, round(self.objective(w), 9), self.energy_kwh, len(self.actions)


def _clip(x: float) -> float:
    return min(1.0, max(0.0, x))


def cautious_range(zone: Mapping[str, Any]) -> tuple[float, float, float]:
    """(lowest, highest, largest change) of the zone's temperature with the actions, changes times the factor."""
    final = zone.get("final_temp_delta_degc") or 0.0
    down = min(0.0, zone["min_temp_degc"] - zone["baseline_min_temp_degc"], final)
    up = max(0.0, zone["max_temp_degc"] - zone["baseline_max_temp_degc"], final)
    return (zone["baseline_min_temp_degc"] + SAFETY_FACTOR * down, zone["baseline_max_temp_degc"] + SAFETY_FACTOR * up,
            SAFETY_FACTOR * max(-down, up))


def evaluate(result: Mapping[str, Any], horizon_min: int, limits: Mapping[str, Mapping[str, Any]],
             use_comfort: bool = True, hard_limits: bool = True) -> Outcome:
    """The outcome of one ScenarioResult. limits: S2's ComfortConstraints per zone."""
    base, energy = result["baseline"]["energy_kwh"], result["result"]["energy_kwh"]
    if base is None or energy is None:
        raise ApiError("CAPABILITY_MISSING", "This building has no HVAC energy model, so energy cannot be optimised",
                       missing=["hvac_power"])
    pct = result["delta"]["energy_pct"]             # null for a baseline near zero: nothing to save
    actions = tuple(a for a in result.get("actions", []) if a["action_type"] != "NO_ACTION")
    acted = {a["zone_id"] for a in actions}
    zones = result.get("zones", [])
    hours = horizon_min / 60 * max(1, len(zones))
    reasons: list[str] = []
    changes: list[float] = []
    for z in zones:
        if z["zone_id"] not in acted:
            continue
        low, high, change = cautious_range(z)
        changes.append(_clip(change / DEVIATION_SCALE_K))
        limit = limits.get(z["zone_id"], {})
        for name, wanted, t_low, t_high in (("comfort band", use_comfort, limit.get("t_min_degc"), limit.get("t_max_degc")),
                                            ("hard limit", hard_limits, limit.get("hard_t_min_degc"), limit.get("hard_t_max_degc"))):
            if not wanted:
                continue
            if t_high is not None and high > max(t_high, z["baseline_max_temp_degc"] + WORSE_K):
                reasons.append(f"zone {z['zone_id']} could reach {high:.1f} degC, above the {name} of {t_high:g} degC")
            if t_low is not None and low < min(t_low, z["baseline_min_temp_degc"] - WORSE_K):
                reasons.append(f"zone {z['zone_id']} could fall to {low:.1f} degC, below the {name} of {t_low:g} degC")
    if use_comfort and result["comfort"].get("added_violation_zone_h", 0) > 0:
        reasons.append(f"adds {result['comfort']['added_violation_zone_h']:g} zone-hours outside the PMV limits")
    if actions and not result["in_distribution"]:
        reasons.append("outside the range the twin was trained on")
    pmvs = [z["max_abs_pmv"] for z in zones if z.get("max_abs_pmv") is not None]
    return Outcome(
        candidate_id=result["candidate_id"], actions=actions,
        E=1.0 if pct is None else _clip(1 + pct / 100),
        C=_clip(sum(z.get("comfort_violation_h") or 0.0 for z in zones) / hours),
        D=sum(changes) / len(changes) if changes else 0.0,
        saving_pct=0.0 if pct is None else round(-pct, 2) + 0.0, energy_kwh=float(energy),
        violation_zone_h=float(result["result"]["comfort_violation_zone_h"]), max_abs_pmv=max(pmvs) if pmvs else None,
        feasible=not reasons, reasons=tuple(reasons))

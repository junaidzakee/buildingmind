"""Thermal comfort: PMV/PPD (ISO 7730:2005 or ASHRAE 55-2023), comfort class, comfort score
and the adaptive model (EN 16798-1), vectorised over many zone conditions (pythermalcomfort).

Definitions (contracts/openapi/occupancy-comfort.v1.yaml, ComfortResult):
- comfort_class from PMV: COLD < -1.5 <= COOL < -0.5 <= ACCEPTABLE <= 0.5 < WARM <= 1.5 < HOT.
  The same thresholds turn survey sensation votes into classes.
- comfort_score = max(0, 1 - |PMV| / 3): 1 at neutral, 0 at the ends of the 7-point scale.
- within_limits: |PMV| <= 0.5 (project decision; ISO 7730 category B). For ADAPTIVE_EN16798:
  operative temperature inside the category II band.
- occupied_violation: not within_limits, except in a zone known to be empty. Unknown occupancy is
  treated as occupied, as predict.zone_score does. PMV never depends on occupancy.

Missing inputs get documented defaults and an assumption entry each:
- mean radiant temperature = air temperature
- relative humidity 50 %
- air speed 0.1 m/s
- metabolic rate 1.2 met (seated office work)
- clothing from the outdoor temperature with the Schiavon and Lee (2013) model, or 0.7 clo
  when the outdoor temperature is unknown

Inputs outside the standard's applicability range are still computed, and flagged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pythermalcomfort.models import adaptive_en, pmv_ppd_ashrae, pmv_ppd_iso
from pythermalcomfort.clothing import clo_dynamic_ashrae, clo_dynamic_iso
from pythermalcomfort.environment import v_relative

STANDARDS = ("ISO7730_PMV", "ASHRAE55_PMV", "ADAPTIVE_EN16798")
CLASSES = ("COLD", "COOL", "ACCEPTABLE", "WARM", "HOT")
PMV_LIMIT = 0.5
ISO_EDITION = "7730-2005"
ASHRAE_EDITION = "55-2023"

DEFAULTS = {"relative_humidity_pct": 50.0, "air_velocity_mps": 0.1, "metabolic_rate_met": 1.2, "clothing_clo": 0.7}
# ISO 7730 applicability ranges (section 4.2), also used for the ASHRAE variant.
RANGES = {"air_temperature_degc": (10, 30), "mean_radiant_temperature_degc": (10, 40), "air_velocity_mps": (0, 1),
          "metabolic_rate_met": (0.8, 4), "clothing_clo": (0, 2)}


def comfort_class(pmv: np.ndarray) -> np.ndarray:
    pmv = np.asarray(pmv, dtype=float)
    idx = np.digitize(pmv, [-1.5, -0.5, 0.5 + 1e-12, 1.5 + 1e-12])
    return np.array(CLASSES, dtype=object)[idx]


def comfort_score(pmv: np.ndarray) -> np.ndarray:
    return np.clip(1 - np.abs(np.asarray(pmv, dtype=float)) / 3, 0, 1)


def clothing_from_outdoor(t_out: np.ndarray) -> np.ndarray:
    """Schiavon and Lee (2013) clothing model, outdoor air temperature in degC (ASHRAE 55 appendix)."""
    t = np.asarray(t_out, dtype=float)
    return np.select([t < -5, t < 5, t < 26], [1.0, 0.818 - 0.0364 * t, 10 ** (-0.1635 - 0.0066 * t)], 0.46)


@dataclass
class Inputs:
    ta: np.ndarray
    tr: np.ndarray
    rh: np.ndarray
    v: np.ndarray
    met: np.ndarray
    clo: np.ndarray
    t_out: np.ndarray
    assumptions: list[list[dict[str, Any]]]


def fill_defaults(items: list[dict[str, Any]], available: set[str] | None = None, dataset_id: str | None = None) -> Inputs:
    """Arrays for the calculation plus per-item assumption lists. `available` is the set of point
    types the dataset has (None when no dataset was given), used only to explain defaults."""
    n = len(items)
    col = {k: np.array([np.nan if it.get(k) is None else float(it[k]) for it in items], dtype=float)
           for k in ("air_temperature_degc", "mean_radiant_temperature_degc", "relative_humidity_pct",
                     "air_velocity_mps", "metabolic_rate_met", "clothing_clo", "outdoor_temperature_degc")}
    notes: list[list[dict[str, Any]]] = [[] for _ in range(n)]

    def why(capability: str) -> str:
        if available is None:
            return "not provided"
        state = "has" if capability in available else "has no"
        return f"not provided; dataset {dataset_id} {state} {capability}"

    ta = col["air_temperature_degc"]
    tr = col["mean_radiant_temperature_degc"].copy()
    for i in np.flatnonzero(np.isnan(tr)):
        tr[i] = ta[i]
        notes[i].append({"field": "mean_radiant_temperature", "value": round(float(ta[i]), 2), "unit": "degC",
                         "reason": "set equal to air temperature"})
    filled = {}
    for key, field, unit, capability in (("relative_humidity_pct", "relative_humidity", "%", "indoor_humidity"),
                                         ("air_velocity_mps", "air_velocity", "m/s", "air_velocity"),
                                         ("metabolic_rate_met", "metabolic_rate", "met", None)):
        arr = col[key].copy()
        for i in np.flatnonzero(np.isnan(arr)):
            arr[i] = DEFAULTS[key]
            reason = why(capability) if capability else "not provided; seated office work assumed"
            notes[i].append({"field": field, "value": DEFAULTS[key], "unit": unit, "reason": reason})
        filled[key] = arr
    clo = col["clothing_clo"].copy()
    t_out = col["outdoor_temperature_degc"]
    for i in np.flatnonzero(np.isnan(clo)):
        if np.isnan(t_out[i]):
            clo[i] = DEFAULTS["clothing_clo"]
            notes[i].append({"field": "clothing", "value": DEFAULTS["clothing_clo"], "unit": "clo",
                             "reason": "not provided and outdoor temperature unknown; mid-season clothing assumed"})
        else:
            clo[i] = float(clothing_from_outdoor(t_out[i]))
            notes[i].append({"field": "clothing", "value": round(float(clo[i]), 3), "unit": "clo",
                             "reason": "not provided; Schiavon and Lee (2013) model from outdoor temperature"})
    return Inputs(ta, tr, filled["relative_humidity_pct"], filled["air_velocity_mps"], filled["metabolic_rate_met"],
                  clo, t_out, notes)


def occupancy_basis(count: float | None) -> str:
    if count is None:
        return "UNKNOWN_ASSUMED_OCCUPIED"
    return "OCCUPIED" if count > 0 else "UNOCCUPIED"


def pmv_ppd(x: Inputs, standard: str) -> tuple[np.ndarray, np.ndarray]:
    """PMV and PPD with relative air speed and dynamic clothing as each standard prescribes."""
    vr = v_relative(x.v, x.met)
    if standard == "ASHRAE55_PMV":
        clo_d = clo_dynamic_ashrae(x.clo, x.met, model=ASHRAE_EDITION)
        r = pmv_ppd_ashrae(tdb=x.ta, tr=x.tr, vr=vr, rh=x.rh, met=x.met, clo=clo_d, model=ASHRAE_EDITION,
                           limit_inputs=False, round_output=False)
    else:
        clo_d = clo_dynamic_iso(x.clo, x.met, x.v)
        r = pmv_ppd_iso(tdb=x.ta, tr=x.tr, vr=vr, rh=x.rh, met=x.met, clo=clo_d, model=ISO_EDITION,
                        limit_inputs=False, round_output=False)
    return np.asarray(r.pmv, dtype=float), np.asarray(r.ppd, dtype=float)


def evaluate(items: list[dict[str, Any]], standard: str = "ISO7730_PMV", available: set[str] | None = None,
             dataset_id: str | None = None) -> list[dict[str, Any]]:
    x = fill_defaults(items, available, dataset_id)
    pmv, ppd = pmv_ppd(x, standard)
    within = np.abs(pmv) <= PMV_LIMIT
    if standard == "ADAPTIVE_EN16798":
        a = adaptive_en(tdb=x.ta, tr=x.tr, t_running_mean=x.t_out, v=x.v, limit_inputs=False, round_output=False)
        to = (x.ta + x.tr) / 2
        within = (to >= np.asarray(a.tmp_cmf_cat_ii_low)) & (to <= np.asarray(a.tmp_cmf_cat_ii_up))
        for i in range(len(items)):
            x.assumptions[i].append({"field": "running_mean_outdoor_temperature", "value": round(float(x.t_out[i]), 2),
                                     "unit": "degC", "reason": "outdoor temperature used as the running mean; the "
                                     "adaptive model applies to spaces without mechanical cooling"})
    results = []
    classes, scores = comfort_class(pmv), comfort_score(pmv)
    for i, item in enumerate(items):
        notes = x.assumptions[i]
        outside = [k for k, (lo, hi) in RANGES.items()
                   if not lo <= {"air_temperature_degc": x.ta, "mean_radiant_temperature_degc": x.tr,
                                 "air_velocity_mps": x.v, "metabolic_rate_met": x.met, "clothing_clo": x.clo}[k][i] <= hi]
        if outside or abs(pmv[i]) > 2:
            notes.append({"field": "applicability", "value": outside or ["pmv"], "unit": None,
                          "reason": "outside the ISO 7730 range for PMV (inputs, or |PMV| > 2); value is indicative"})
        basis = occupancy_basis(item.get("occupancy_count"))
        results.append({"ref": item["ref"], "pmv": round(float(pmv[i]), 3), "ppd": round(float(min(max(ppd[i], 0), 100)), 2),
                        "comfort_class": classes[i], "comfort_score": round(float(scores[i]), 4),
                        "within_limits": bool(within[i]),
                        "occupied_violation": basis != "UNOCCUPIED" and not within[i],
                        "occupancy_basis": basis, "assumptions": notes})
    return results

"""Energy and peak KPIs of a simulated scenario (milestone 3, stage 2b.4; research doc 13.15 and 13.16).

What is computed. For one scenario run (S = 1) of H steps, from the digital twin's *simulated* delivered
valves of every zone of the building's power model:

    q_z[k]  = u_z[k] (c_z + d_z Trm_z[k])               valve heat of zone z (K per step; the frozen thermal
                                                         model's term, as in control.closed_loop)
    P[k]    = control.predict_power(fit, q[k], structure)   modelled HVAC thermal power (kW)
    energy  = control.thermal_energy_kwh(P)              heat delivered plus heat removed, sum |P| DT (kWh)
    peak    = max_k |P[k]|                               (kW; the PEAK24 definition of the R1 evaluation)

These are the approved milestone-3 rules (research doc 11 and 9.9): energy basis HVAC_THERMAL only where
the control model has an HVAC power model; otherwise UNAVAILABLE with energy and peak null. Thermal energy
is not electricity, so cost and CO2 are always null. A power model with a constant offset (milestone-2
'pooled', 'per_zone') keeps a caveat note: its offset is counted at every step, so differences are biased.

Delta (contract ScenarioResult.delta): energy_kwh and peak_kw are result minus baseline; energy_pct is
100 x delta / baseline, null when the baseline energy is below 0.1 kWh (contract) or energy is unavailable.

Outcome boundary (research doc 13.15 part 4). Every number here is a simulated, modelled quantity from
simulated valves: never a measurement, never computed from seg.Y or a meter reading, and never evidence of
an intervention effect or a saving (there is no intervention ground truth). Each result carries notes that
say so. Comfort KPIs (S2) and stored heat are not computed (not authorized).

Pure: no database, file, network or model access. Inputs are never modified; results are frozen.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from twin import control

STRUCTURES = tuple(dict.fromkeys(control.POWER_STRUCTURES + control.POWER_STRUCTURES_M21))
NEAR_ZERO_BASELINE_KWH = 0.1                 # contract ScenarioResult.delta.energy_pct
BASES = ("HVAC_THERMAL", "UNAVAILABLE")
SIMULATED_NOTE = ("simulated by the digital twin, not measured; no intervention ground truth: "
                  "intervention effects are not empirically validated")
THERMAL_NOTE = "thermal energy (heat delivered plus heat removed), not electricity: no cost or CO2"
UNAVAILABLE_NOTE = "no HVAC power model: energy and peak are unavailable"
MAX_ZONES = 64


def _finite_float(name: str, value: object) -> float:
    if type(value) is bool or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number")
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
    return x


def _array(name: str, value: object) -> np.ndarray:
    if type(value) is not np.ndarray:
        raise TypeError(f"{name} must be a numpy array")
    if value.dtype.kind not in "iuf" or value.dtype.itemsize > 8:
        raise TypeError(f"{name} must have an integer or floating dtype (at most 64-bit)")
    a = np.array(value, dtype=float, copy=True)
    if a.ndim != 2 or a.shape[0] != 1 or a.shape[1] < 1:
        raise ValueError(f"{name} must have shape [1, steps]")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


@dataclass(frozen=True, slots=True)
class PowerSpec:
    """The power model of a control model (bundle_validation.PowerModel, selected fit): structure, the power
    zones in model order, coefficients C (kWh/K) and offset p0 (kW)."""

    structure: str
    zones: tuple[str, ...]
    C: tuple[float, ...]
    p0: float

    def __post_init__(self) -> None:
        if self.structure not in STRUCTURES:
            raise ValueError("unknown power structure")
        if type(self.zones) is not tuple or not self.zones or len(self.zones) > MAX_ZONES:
            raise ValueError("power zones must be a non-empty tuple")
        if any(type(z) is not str or not z for z in self.zones) or len(set(self.zones)) != len(self.zones):
            raise ValueError("power zones must be distinct non-empty str")
        if type(self.C) is not tuple:
            raise TypeError("C must be a tuple")
        length = {"pooled": 1, "split": 2, "per_zone": len(self.zones)}[self.structure]
        if len(self.C) != length:
            raise ValueError("C does not match the power structure")
        C = tuple(_finite_float("C", c) for c in self.C)
        if any(c < 0.0 for c in C):
            raise ValueError("C must be >= 0")
        p0 = _finite_float("p0", self.p0)
        if self.structure in control.OFFSET_FREE and p0 != 0.0:
            raise ValueError("an offset-free power model has p0 = 0")
        object.__setattr__(self, "C", C)
        object.__setattr__(self, "p0", p0)

    @property
    def offset_free(self) -> bool:
        return self.structure in control.OFFSET_FREE


@dataclass(frozen=True, slots=True)
class Kpis:
    energy_kwh: float | None
    peak_kw: float | None
    energy_basis: str
    cost: None
    co2_kg: None
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class KpiDelta:
    energy_kwh: float | None
    energy_pct: float | None
    peak_kw: float | None


def valve_heat(u: np.ndarray, thermal: Mapping[str, float], Trm: np.ndarray) -> np.ndarray:
    """q = u (c + d Trm) [1, H], the frozen thermal model's valve heat (K per step), read-only."""
    ua, ta = _array("u", u), _array("Trm", Trm)
    if ua.shape != ta.shape:
        raise ValueError("u and Trm must have the same shape")
    if not isinstance(thermal, Mapping) or "c" not in thermal or "d" not in thermal:
        raise TypeError("thermal must be a mapping with c and d")
    c, d = _finite_float("c", thermal["c"]), _finite_float("d", thermal["d"])
    q = ua * (c + d * ta)
    q.flags.writeable = False
    return q


def building_power(spec: PowerSpec, heat: Mapping[str, np.ndarray]) -> np.ndarray:
    """Modelled HVAC thermal power P [1, H] (kW) from every power zone's valve heat, read-only. Zones outside
    the power model are ignored (the model was not fitted on them); a missing power zone is an error."""
    if type(spec) is not PowerSpec:
        raise TypeError("spec must be a PowerSpec")
    if not isinstance(heat, Mapping):
        raise TypeError("heat must be a mapping of zone id to valve heat")
    missing = [z for z in spec.zones if z not in heat]
    if missing:
        raise ValueError("building energy needs the valve heat of every power zone")
    qs = [_array("valve heat", heat[z]) for z in spec.zones]
    if len({q.shape for q in qs}) != 1:
        raise ValueError("valve heat arrays must have the same shape")
    qz = np.stack(qs, axis=-1)                                             # [1, H, Z]
    S, H, Z = qz.shape
    model = {"C_kwh_per_k": list(spec.C), "p0_kw": spec.p0}
    P = control.predict_power(model, qz.reshape(-1, Z), spec.structure).reshape(S, H)
    P.flags.writeable = False
    return P


def kpis(spec: PowerSpec | None, heat: Mapping[str, np.ndarray]) -> Kpis:
    """Energy and peak of one simulated run; UNAVAILABLE (null energy and peak) without a power model."""
    if spec is None:
        return Kpis(energy_kwh=None, peak_kw=None, energy_basis="UNAVAILABLE", cost=None, co2_kg=None,
                    notes=(UNAVAILABLE_NOTE, SIMULATED_NOTE))
    P = building_power(spec, heat)
    energy = float(control.thermal_energy_kwh(P)[0])
    peak = float(np.abs(P).max())
    notes = [THERMAL_NOTE, SIMULATED_NOTE]
    if not spec.offset_free:
        notes.append(f"power model has a constant offset of {spec.p0:.3f} kW, counted at every step: "
                     "differences are biased (milestone-2 model; comparison only)")
    return Kpis(energy_kwh=energy, peak_kw=peak, energy_basis="HVAC_THERMAL", cost=None, co2_kg=None,
                notes=tuple(notes))


def delta(baseline: Kpis, result: Kpis) -> KpiDelta:
    """result minus baseline (contract ScenarioResult.delta); both must share the energy basis."""
    if type(baseline) is not Kpis or type(result) is not Kpis:
        raise TypeError("delta compares Kpis")
    if baseline.energy_basis != result.energy_basis:
        raise ValueError("baseline and result must have the same energy basis")
    if baseline.energy_basis == "UNAVAILABLE":
        return KpiDelta(energy_kwh=None, energy_pct=None, peak_kw=None)
    d_energy = result.energy_kwh - baseline.energy_kwh
    pct = None if baseline.energy_kwh < NEAR_ZERO_BASELINE_KWH else 100.0 * d_energy / baseline.energy_kwh
    return KpiDelta(energy_kwh=d_energy, energy_pct=pct, peak_kw=result.peak_kw - baseline.peak_kw)

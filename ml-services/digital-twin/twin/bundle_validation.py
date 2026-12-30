"""Bundle validation for scenario use (milestone 3, stage 2a, M2a.3; research doc 13.13 part 9).

validate_bundle(artefact) checks the bundle of one VerifiedArtefact (M2a.2) against its approved-model
manifest entry (M2a.1) and against the bundle formats the training code writes, and returns an
immutable inference view built from the validated values only:

- ThermalView for a thermal model (training.py, unchanged since milestone 1);
- ControlView for a control model of protocol m2 (milestone 2; a missing spec.protocol means m2, as in
  pairing.DEFAULT_PROTOCOL) or m2.1 (milestone 2.1, which always writes lag and instant_structure).

Everything else is refused: protocol m2.2 or any other protocol, the m2.2-only top-level keys, the
research-only controller flags closure_gate and meter_mode, and m2.1-only features in an m2 bundle.

Identity comes from the manifest entry, never from the bundle: the bundle's kind, version, building and
(for control models) effective protocol must equal the entry's. Cross-model checks (the control model's
thermal_model_id and thermal_version against its paired thermal model, zone compatibility) belong to
M2a.4; here they are checked for format only. Within the bundle, spec.thermal_model_id (the training
request's thermal model id, or None when training used the building's ACTIVE thermal model) must name
the same UUID as the bundle's thermal_model_id.

Schema. Exact key sets at the top level, in spec, power, each power fit, params, controller and lag.
Zone records may carry further diagnostic keys, which are ignored. Every value the view uses must have
an exact type: real numbers are exactly float (bool, int and numpy scalars are refused; training writes
Python floats) and finite, within the bounds the fitting code uses (rc.bounds, control.BOUNDS), with
unfitted parameters exactly 0.0 as rc.full_params and control.full write them.

Diagnostics are never copied into a view, and are checked at two levels:
- Strict (m2.1 lag selection record): lag.rule is exactly str; lag.closed_loop_criterion and
  lag.valve_replay_rmse are each an exact dict with exactly the keys instant_structure and
  instant_structure + "_lag" (exact str), each value an exact finite float or None (choose_lag writes None
  for a missing score). Validated, not exposed.
- Type only (the container's exact type, nothing inside it): top-level split, filtered_rows,
  hvac_sign_validation (or None) and result_types; power.weather_linear, train_steps, selection and
  validation. Other keys of a zone record (fits, validation, selection, envelope ...) are not checked;
  of plausibility only the exact bool plausible is read.

Immutable view. Every mapping in a view is a new dict of validated values behind a MappingProxyType,
sequences are tuples, records are frozen slotted dataclasses, and leaves are str, float, int, bool or
None. No mutable object reachable from a view is shared with the bundle, so later changes to the bundle
cannot change a view. A view holds the frozen manifest entry, the SHA-256 and the size, never the
VerifiedArtefact or its bundle. Views are sealed: only this module can construct them. (Python cannot
stop deliberate circumvention such as object.__setattr__ or gc.get_referents; the guarantee covers
ordinary use.)

Safety. Every artefact-supplied object has its exact type checked (type(x) is ...) before it is indexed,
iterated, compared or hashed, and every dict that is looked into has exact str keys first, so no method
of a subclass in the bundle is ever called. Checks are fixed-depth; no recursive walk. Work is bounded
by MAX_ZONES (zones plus skipped zones, provisional) and fixed structure sizes. The bundle is only read.

Failures. Any refusal raises ApiError MODEL_NOT_READY with the M2a.2 generic detail (callers cannot
tell which stage failed) and logs one warning with a fixed reason code from REASONS. No bundle value,
zone name, version, building, id, hash or path reaches the error or the log. A wrong argument type is a
caller defect and raises TypeError. Programming defects propagate; KeyboardInterrupt and SystemExit are
never caught.

Trust boundary (unchanged from M2a.2). The bundle was unpickled before this runs; validation does not
make pickle/joblib deserialization safe. It checks the structure of bytes whose identity the manifest
hash already established.

Scope: no database, no filesystem, no pairing logic, no cross-bundle checks. Nothing outside the tests
uses this module yet.
"""

from __future__ import annotations

import logging
import math
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from bm_common.problems import ApiError
from twin import control, manifest, rc
from twin.manifest import ApprovedModel
from twin.verified_loader import DETAIL, VerifiedArtefact

log = logging.getLogger(__name__)

# Provisional (owner-approved) cap on zones plus skipped zones per bundle. The supported buildings have
# 7 (DFAB), 5 (UMAR) and 2 (SolAce) zones; training itself has no limit. Bounds the view and the work.
MAX_ZONES = 64

# The only values ever logged.
REASONS = frozenset({
    "bad_type", "not_finite", "out_of_bounds", "too_large", "bundle_kind", "bundle_identity",
    "bundle_protocol", "bundle_keys", "research_flag", "zones", "zone", "params", "controller", "lag",
    "power"})

# Literals the producers write inline (no importable constant without the database layer):
VALVE_KINDS = ("mixed", "heating", "cooling")                    # data.BuildingInfo.valve_kind
SETPOINT_EVIDENCE = ("consistent", "not_consistent", "inconclusive")   # control.evidence
RESEARCH_FLAGS = frozenset({"closure_gate", "meter_mode"})        # R3 (evaluation only), R2 (m2.2 only)
M22_KEYS = frozenset({"base_control_model", "meter", "confirmation"})  # control_training.train_m22
LAG_PROTOCOLS = ("m2.1",)                                         # control_training.fit_zone: choose_lag

THERMAL_KEYS = frozenset({"kind", "version", "building_id", "timezone", "split", "spec", "zones", "skipped",
                          "filtered_rows", "hvac_sign_validation"})
CONTROL_KEYS = frozenset({"kind", "version", "building_id", "thermal_model_id", "thermal_version", "split",
                          "spec", "zones", "skipped", "power", "result_types"})
THERMAL_SPEC_KEYS = frozenset({"building_id", "algorithm", "structures"})
CONTROL_SPEC_LEGACY_KEYS = frozenset({"building_id", "algorithm", "structures", "thermal_model_id"})
CONTROL_SPEC_KEYS = CONTROL_SPEC_LEGACY_KEYS | {"protocol"}
THERMAL_ZONE_REQUIRED = frozenset({"kind", "structure", "params", "plausibility"})
CONTROL_ZONE_REQUIRED = frozenset({"kind", "thermal_structure", "structure", "controller", "plausibility",
                                   "setpoint_median_degc", "setpoint_evidence", "switch_over_trm_degc"})
LAG_ZONE_KEYS = frozenset({"lag", "instant_structure"})
LAG_KEYS = frozenset({"rule", "selected", "plausible", "closed_loop_criterion", "valve_replay_rmse", "alpha",
                      "valve_time_constant_h"})
POWER_KEYS = frozenset({"zones", "fits", "weather_linear", "train_steps", "structure", "selection", "validation"})
FIT_KEYS = frozenset({"C_kwh_per_k", "p0_kw", "at_zero"})
POWER_FITS = {"m2": control.POWER_STRUCTURES, "m2.1": control.POWER_STRUCTURES_M21}
DAILY_KEYS = frozenset({"weights", "runs"})                       # daily_energy.fit (optional, amendment 9)
CARRY_KEYS = frozenset({"k", "tau_steps"})                        # carry.fit (optional, amendment 10)
DAILY_WEIGHTS = 5                                                 # len(daily_energy.WEIGHTS)
SPLIT_LABELS = ("heating", "cooling")
_CONTROLLER_BASE = frozenset({"kp", "ki", "u0"})                  # control.full always writes these
_ZONE_ID = re.compile(r"[a-z0-9][a-z0-9-]*")                      # core.zone id CHECK (migration V2)

_SEAL = object()


def _sealed(seal: object) -> None:
    if seal is not _SEAL:
        raise TypeError("bundle views are created only by validate_bundle")


@dataclass(frozen=True, slots=True)
class ThermalZone:
    kind: str | None                    # "mixed" | "heating" | "cooling" | None (no valve)
    structure: str                      # rc.STRUCTURES
    params: Mapping[str, float]         # keys == rc.NAMES[structure]
    plausible: bool
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _sealed(self._seal)


@dataclass(frozen=True, slots=True)
class ThermalView:
    model: ApprovedModel                # the manifest entry: the authoritative identity
    sha256: str
    size: int
    zones: Mapping[str, ThermalZone]
    skipped: Mapping[str, str]
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _sealed(self._seal)


@dataclass(frozen=True, slots=True)
class ValveLag:
    """m2.1 valve-lag decision. The selection diagnostics (rule, closed_loop_criterion,
    valve_replay_rmse) are validated but not part of the view."""
    selected: bool
    plausible: bool
    alpha: float
    valve_time_constant_h: float
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _sealed(self._seal)


@dataclass(frozen=True, slots=True)
class ControlZone:
    kind: str                           # "mixed" | "heating" | "cooling"
    thermal_structure: str              # rc.STRUCTURES
    structure: str                      # control.STRUCTURES (+ LAG_STRUCTURES for m2.1)
    controller: Mapping[str, float]     # kp, ki, u0 (+ alpha for *_lag)
    plausible: bool
    setpoint_median_degc: float
    setpoint_evidence: str
    switch_over_trm_degc: float | None
    lag: ValveLag | None                # m2.1: always; m2: None
    instant_structure: str | None       # m2.1: always; m2: None
    carry: tuple[float, float] | None = None    # (k, tau in steps) of twin.carry, optional (amendment 10)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _sealed(self._seal)


@dataclass(frozen=True, slots=True)
class PowerFit:
    C_kwh_per_k: tuple[float, ...]
    p0_kw: float
    at_zero: tuple[int, ...]
    C_labels: tuple[str, ...] | None    # ("heating", "cooling") for "split" only
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _sealed(self._seal)


@dataclass(frozen=True, slots=True)
class PowerModel:
    structure: str
    zones: tuple[str, ...]
    fits: Mapping[str, PowerFit]
    daily_weights: tuple[float, ...] | None = None    # daily_energy.WEIGHTS order
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _sealed(self._seal)


@dataclass(frozen=True, slots=True)
class ControlView:
    model: ApprovedModel                # the manifest entry: the authoritative identity
    sha256: str
    size: int
    protocol: str                       # effective protocol, equal to model.protocol
    thermal_model_id: str               # format only; matching the paired thermal model is M2a.4
    thermal_version: str                # format only; matching the paired thermal model is M2a.4
    zones: Mapping[str, ControlZone]
    skipped: Mapping[str, str]
    power: PowerModel | None
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _sealed(self._seal)


class _Invalid(Exception):
    """Internal only: carries a fixed reason code; never leaves this module."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def validate_bundle(artefact: VerifiedArtefact) -> ThermalView | ControlView:
    """The immutable inference view of a verified artefact's bundle, or MODEL_NOT_READY."""
    if type(artefact) is not VerifiedArtefact:
        raise TypeError("validate_bundle needs a VerifiedArtefact")
    model = artefact.model
    if type(model) is not ApprovedModel or type(artefact.sha256) is not str or type(artefact.size) is not int:
        raise TypeError("validate_bundle needs a VerifiedArtefact from load_verified")
    reason = None
    try:
        if model.kind == "thermal":
            view: ThermalView | ControlView = _thermal(artefact)
        elif model.kind == "control":
            view = _control(artefact)
        else:
            raise _Invalid("bundle_kind")
    except _Invalid as invalid:
        reason = invalid.reason
    if reason is not None:                               # raised outside the handler: no cause, no context
        log.warning("bundle refused: %s", reason if reason in REASONS else "unknown")
        raise ApiError("MODEL_NOT_READY", DETAIL)
    return view


# ---------------------------------------------------------------- exact-type primitives

def _mapping(x: object, reason: str = "bad_type") -> dict:
    """An exact dict whose keys are all exact str (checked before any lookup can call a key's __eq__)."""
    if type(x) is not dict:
        raise _Invalid(reason)
    for key in x:                                        # dict iteration calls no method of the keys
        if type(key) is not str:
            raise _Invalid("bad_type")
    return x


def _diagnostic(x: object, typ: type) -> None:
    """Container type only: diagnostics are never looked into or copied."""
    if type(x) is not typ:
        raise _Invalid("bad_type")


def _keys(d: dict, expected: frozenset, reason: str) -> None:
    if d.keys() != expected:
        raise _Invalid(reason)


def _str(x: object) -> str:
    if type(x) is not str:
        raise _Invalid("bad_type")
    return x


def _bool(x: object) -> bool:
    if type(x) is not bool:
        raise _Invalid("bad_type")
    return x


def _real(x: object) -> float:
    if type(x) is not float:
        raise _Invalid("bad_type")
    if not math.isfinite(x):
        raise _Invalid("not_finite")
    return x


def _bounded(x: object, lo: float, hi: float) -> float:
    value = _real(x)
    if not lo <= value <= hi:
        raise _Invalid("out_of_bounds")
    return value


def _real_or_none(x: object) -> float | None:
    return None if x is None else _real(x)


def _canonical_uuid(x: object) -> str:
    value = _str(x)
    try:
        canonical = str(uuid.UUID(value))
    except ValueError:
        raise _Invalid("bundle_identity") from None
    if canonical != value:
        raise _Invalid("bundle_identity")
    return value


def _frozen(d: dict) -> Mapping:
    return MappingProxyType(d)


# ---------------------------------------------------------------- shared parts

def _identity(bundle: dict, model: ApprovedModel) -> None:
    """kind first (so a bundle of the other kind is reported as such), then the research keys, then the
    exact top-level key set, then version and building against the manifest entry."""
    if "kind" not in bundle or type(bundle["kind"]) is not str or bundle["kind"] != model.kind:
        raise _Invalid("bundle_kind")
    if M22_KEYS & bundle.keys():
        raise _Invalid("research_flag")
    _keys(bundle, THERMAL_KEYS if model.kind == "thermal" else CONTROL_KEYS, "bundle_keys")
    if _str(bundle["version"]) != model.version or _str(bundle["building_id"]) != model.building_id:
        raise _Invalid("bundle_identity")


def _spec_common(spec: dict, model: ApprovedModel, algorithm: str, vocabulary: tuple[str, ...]) -> tuple[str, ...]:
    if _str(spec["building_id"]) != model.building_id or _str(spec["algorithm"]) != algorithm:
        raise _Invalid("bundle_identity")
    structures = spec["structures"]
    if type(structures) is not list:
        raise _Invalid("bad_type")
    if not structures or len(structures) > len(vocabulary):
        raise _Invalid("bundle_identity")
    names = tuple(_str(s) for s in structures)
    if len(set(names)) != len(names) or any(s not in vocabulary for s in names):
        raise _Invalid("bundle_identity")
    return names


def _zone_maps(bundle: dict) -> tuple[dict, dict]:
    """zones (non-empty) and skipped: exact dicts keyed by valid zone ids, disjoint, together at most
    MAX_ZONES (checked before any per-zone work)."""
    zones, skipped = _mapping(bundle["zones"]), _mapping(bundle["skipped"])
    if len(zones) + len(skipped) > MAX_ZONES:
        raise _Invalid("too_large")
    if not zones:
        raise _Invalid("zones")
    for z in (*zones, *skipped):
        if not _ZONE_ID.fullmatch(z):
            raise _Invalid("zones")
    if zones.keys() & skipped.keys():
        raise _Invalid("zones")
    return zones, skipped


def _skipped_view(skipped: dict) -> Mapping[str, str]:
    return _frozen({z: _str(reason) for z, reason in skipped.items()})


def _zone_record(record: object, required: frozenset) -> dict:
    zone = _mapping(record)
    if RESEARCH_FLAGS & zone.keys():
        raise _Invalid("research_flag")
    if not required <= zone.keys():
        raise _Invalid("zone")
    return zone


def _plausible(zone: dict) -> bool:
    """Exact bool only: plausibility never decides acceptance here (pairing's scope does that)."""
    plausibility = _mapping(zone["plausibility"])
    if "plausible" not in plausibility:
        raise _Invalid("zone")
    return _bool(plausibility["plausible"])


# ---------------------------------------------------------------- thermal

def _thermal(artefact: VerifiedArtefact) -> ThermalView:
    model = artefact.model
    bundle = _mapping(artefact.bundle)
    _identity(bundle, model)
    spec = _mapping(bundle["spec"])
    _keys(spec, THERMAL_SPEC_KEYS, "bundle_keys")
    structures = _spec_common(spec, model, "rc", rc.STRUCTURES)
    _str(bundle["timezone"])
    _diagnostic(bundle["split"], dict)
    _diagnostic(bundle["filtered_rows"], list)
    if bundle["hvac_sign_validation"] is not None:
        _diagnostic(bundle["hvac_sign_validation"], dict)
    zones, skipped = _zone_maps(bundle)
    out = {z: _thermal_zone(record, structures) for z, record in zones.items()}
    return ThermalView(model=model, sha256=artefact.sha256, size=artefact.size, zones=_frozen(out),
                       skipped=_skipped_view(skipped), _seal=_SEAL)


def _thermal_zone(record: object, structures: tuple[str, ...]) -> ThermalZone:
    zone = _zone_record(record, THERMAL_ZONE_REQUIRED)
    kind = zone["kind"]
    if kind is not None and (type(kind) is not str or kind not in VALVE_KINDS):
        raise _Invalid("zone")
    structure = _str(zone["structure"])
    if structure not in rc.STRUCTURES or structure not in structures:
        raise _Invalid("zone")
    params = _thermal_params(zone["params"], structure, kind)
    return ThermalZone(kind=kind, structure=structure, params=params, plausible=_plausible(zone), _seal=_SEAL)


def _thermal_params(raw: object, structure: str, kind: str | None) -> Mapping[str, float]:
    params = _mapping(raw)
    names = rc.NAMES[structure]
    _keys(params, frozenset(names), "params")
    lo, hi = rc.bounds(names, kind)                      # the fit's bounds, c narrowed per valve kind
    out = {n: _bounded(params[n], float(lo[i]), float(hi[i])) for i, n in enumerate(names)}
    unfitted = [n for n in ("c", "d") if n not in rc.free_names(structure, kind)]
    if any(out[n] != 0.0 for n in unfitted):            # rc.full_params writes 0.0 for unfitted names
        raise _Invalid("params")
    return _frozen(out)


# ---------------------------------------------------------------- control

def _control(artefact: VerifiedArtefact) -> ControlView:
    model = artefact.model
    bundle = _mapping(artefact.bundle)
    _identity(bundle, model)
    spec = _mapping(bundle["spec"])
    if "protocol" in spec:
        protocol = _str(spec["protocol"])
        expected_spec = CONTROL_SPEC_KEYS
    else:
        protocol, expected_spec = "m2", CONTROL_SPEC_LEGACY_KEYS      # milestone 2 wrote no protocol
    if protocol not in manifest.SCENARIO_CONTROL_PROTOCOLS or protocol not in POWER_FITS \
            or protocol != model.protocol:
        raise _Invalid("bundle_protocol")
    _keys(spec, expected_spec, "bundle_keys")
    structures = _spec_common(spec, model, "pi", control.STRUCTURES)
    requested_thermal = spec["thermal_model_id"]
    if requested_thermal is not None:
        _str(requested_thermal)
    thermal_model_id = _canonical_uuid(bundle["thermal_model_id"])
    if requested_thermal is not None:
        _same_thermal(requested_thermal, thermal_model_id)
    thermal_version = _str(bundle["thermal_version"])
    if not manifest._VERSION["thermal"].fullmatch(thermal_version):      # training.model_version format
        raise _Invalid("bundle_identity")
    _diagnostic(bundle["split"], dict)
    _diagnostic(bundle["result_types"], dict)
    zones, skipped = _zone_maps(bundle)
    out = {z: _control_zone(record, structures, protocol) for z, record in zones.items()}
    power = None if bundle["power"] is None else _power(bundle["power"], protocol, zones.keys() | skipped.keys())
    return ControlView(model=model, sha256=artefact.sha256, size=artefact.size, protocol=protocol,
                       thermal_model_id=thermal_model_id, thermal_version=thermal_version, zones=_frozen(out),
                       skipped=_skipped_view(skipped), power=power, _seal=_SEAL)


def _same_thermal(requested: str, thermal_model_id: str) -> None:
    """spec.thermal_model_id must name the thermal model the bundle was fitted against.

    control_training.spec stores the request's config.thermal_model_id exactly as given (any non-empty
    string), or None when training used the building's ACTIVE thermal model; this is the same for m2 and
    m2.1. A given id is resolved through registry.get (uuid.UUID, then PostgreSQL's uuid input), and the
    bundle-level thermal_model_id is the resolved row's canonical id (control_training.train). So a
    legitimate request id may be spelled differently (upper case, braces, no hyphens) but always names
    the same UUID: it is compared as a UUID, never rewritten or exposed. Anything else is refused."""
    try:
        same = str(uuid.UUID(requested)) == thermal_model_id
    except ValueError:
        raise _Invalid("bundle_identity") from None
    if not same:
        raise _Invalid("bundle_identity")


def _control_zone(record: object, structures: tuple[str, ...], protocol: str) -> ControlZone:
    zone = _zone_record(record, CONTROL_ZONE_REQUIRED)
    kind = _str(zone["kind"])
    if kind not in VALVE_KINDS or _str(zone["thermal_structure"]) not in rc.STRUCTURES:
        raise _Invalid("zone")
    structure = _str(zone["structure"])
    allowed = control.STRUCTURES + (control.LAG_STRUCTURES if protocol in LAG_PROTOCOLS else ())
    if structure not in allowed or control.base(structure) not in structures:
        raise _Invalid("zone")
    evidence = _str(zone["setpoint_evidence"])
    if evidence not in SETPOINT_EVIDENCE:
        raise _Invalid("zone")
    controller = _controller(zone["controller"], structure)
    lag, instant = None, None
    if protocol in LAG_PROTOCOLS:
        if not LAG_ZONE_KEYS <= zone.keys():            # m2.1 always writes both (fit_zone, choose_lag)
            raise _Invalid("lag")
        lag, instant = _lag(zone["lag"], zone["instant_structure"], structure, controller)
    elif LAG_ZONE_KEYS & zone.keys():                   # m2.1-only fields in an m2 bundle
        raise _Invalid("lag")
    return ControlZone(kind=kind, thermal_structure=zone["thermal_structure"], structure=structure,
                       controller=controller, plausible=_plausible(zone),
                       setpoint_median_degc=_real(zone["setpoint_median_degc"]), setpoint_evidence=evidence,
                       switch_over_trm_degc=_real_or_none(zone["switch_over_trm_degc"]), lag=lag,
                       instant_structure=instant, carry=_carry(zone["carry"]) if "carry" in zone else None, _seal=_SEAL)


def _carry(raw: object) -> tuple[float, float]:
    carry = _mapping(raw)
    _keys(carry, CARRY_KEYS, "zone")
    k, tau = _bounded(carry["k"], 0.0, 1.0), _real(carry["tau_steps"])
    if tau <= 0.0:
        raise _Invalid("zone")
    return k, tau


def _controller(raw: object, structure: str) -> Mapping[str, float]:
    ctrl = _mapping(raw)
    if RESEARCH_FLAGS & ctrl.keys():
        raise _Invalid("research_flag")
    _keys(ctrl, _CONTROLLER_BASE | set(control.names(structure, "setpoint")), "controller")
    out = {k: _bounded(v, *control.BOUNDS[k]) for k, v in ctrl.items()}
    unfitted = "ki" if control.base(structure) == "p" else "u0"      # control.full writes 0.0
    if out[unfitted] != 0.0:
        raise _Invalid("controller")
    return _frozen(out)


def _lag(raw: object, raw_instant: object, structure: str, controller: Mapping[str, float]) -> tuple[ValveLag, str]:
    lag = _mapping(raw)
    _keys(lag, LAG_KEYS, "lag")
    instant = _str(raw_instant)
    if instant not in control.STRUCTURES:
        raise _Invalid("lag")
    _str(lag["rule"])
    variants = frozenset({instant, f"{instant}_lag"})
    for name in ("closed_loop_criterion", "valve_replay_rmse"):          # validated, not in the view
        scores = _mapping(lag[name])
        _keys(scores, variants, "lag")
        for value in scores.values():
            _real_or_none(value)
    selected = _bool(lag["selected"])
    alpha = _bounded(lag["alpha"], *control.BOUNDS["alpha"])
    tau = _real(lag["valve_time_constant_h"])
    if tau < 0.0:
        raise _Invalid("out_of_bounds")
    if selected:
        if structure != f"{instant}_lag" or controller["alpha"] != alpha \
                or tau != control.valve_time_constant_h(controller):
            raise _Invalid("lag")
    elif structure != instant:                           # 'alpha' absent: checked by the controller keys
        raise _Invalid("lag")
    return ValveLag(selected=selected, plausible=_bool(lag["plausible"]), alpha=alpha,
                    valve_time_constant_h=tau, _seal=_SEAL), instant


def _power(raw: object, protocol: str, known_zones: set) -> PowerModel:
    power = _mapping(raw)
    daily = None
    if "daily_energy" in power:
        raw_daily = _mapping(power["daily_energy"])
        _keys(raw_daily, DAILY_KEYS, "power")
        _diagnostic(raw_daily["runs"], float)
        if type(raw_daily["weights"]) is not list:
            raise _Invalid("bad_type")
        if len(raw_daily["weights"]) != DAILY_WEIGHTS:
            raise _Invalid("power")
        daily = tuple(_real(w) for w in raw_daily["weights"])
        if daily[0] < 0.0 or daily[1] < 0.0:                 # fitted with lower bound 0
            raise _Invalid("power")
    _keys(power, POWER_KEYS | {"daily_energy"} if daily is not None else POWER_KEYS, "power")
    zones_raw = power["zones"]
    if type(zones_raw) is not list:
        raise _Invalid("bad_type")
    if len(zones_raw) > MAX_ZONES:
        raise _Invalid("too_large")
    zones = tuple(_str(z) for z in zones_raw)
    if not zones or len(set(zones)) != len(zones) or any(z not in known_zones for z in zones):
        raise _Invalid("power")
    fits_raw = _mapping(power["fits"])
    _keys(fits_raw, frozenset(POWER_FITS[protocol]), "power")
    structure = _str(power["structure"])
    if structure not in fits_raw:
        raise _Invalid("power")
    _diagnostic(power["weather_linear"], list)
    _diagnostic(power["train_steps"], float)
    _diagnostic(power["selection"], dict)
    _diagnostic(power["validation"], dict)
    fits = {name: _power_fit(fit, name, len(zones)) for name, fit in fits_raw.items()}
    return PowerModel(structure=structure, zones=zones, fits=_frozen(fits), daily_weights=daily, _seal=_SEAL)


def _power_fit(raw: object, name: str, n_zones: int) -> PowerFit:
    fit = _mapping(raw)
    split = name in control.OFFSET_FREE
    _keys(fit, FIT_KEYS | {"C_labels"} if split else FIT_KEYS, "power")
    length = {"pooled": 1, "split": 2, "per_zone": n_zones}.get(name)
    coefficients = fit["C_kwh_per_k"]
    if length is None or type(coefficients) is not list:
        raise _Invalid("power" if length is None else "bad_type")
    if len(coefficients) != length:
        raise _Invalid("power")
    C = tuple(_bounded(c, 0.0, math.inf) for c in coefficients)          # lsq_linear lower bound 0
    p0 = _real(fit["p0_kw"])
    if split and p0 != 0.0:                              # offset-free: control.fit_power writes 0.0
        raise _Invalid("power")
    at_zero_raw = fit["at_zero"]
    if type(at_zero_raw) is not list:
        raise _Invalid("bad_type")
    if len(at_zero_raw) > len(C):
        raise _Invalid("power")
    at_zero = []
    for i in at_zero_raw:
        if type(i) is not int:
            raise _Invalid("bad_type")
        if not 0 <= i < len(C) or i in at_zero:
            raise _Invalid("power")
        at_zero.append(i)
    labels = None
    if split:
        raw_labels = fit["C_labels"]
        if type(raw_labels) is not list:
            raise _Invalid("bad_type")
        labels = tuple(_str(x) for x in raw_labels) if len(raw_labels) == len(SPLIT_LABELS) else None
        if labels != SPLIT_LABELS:
            raise _Invalid("power")
    return PowerFit(C_kwh_per_k=C, p0_kw=p0, at_zero=tuple(at_zero), C_labels=labels, _seal=_SEAL)

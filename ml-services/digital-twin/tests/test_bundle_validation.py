"""Bundle validation (milestone 3, stage 2a, M2a.3; research doc 13.13 part 9): pure synthetic tests.

Hand-built bundles in the formats the training code writes (training.py, control_training.py), wrapped in
VerifiedArtefact objects built in memory with synthetic manifest entries. No database, Docker, file,
real model id, real artefact or production hash. m2.2 appears only as derived synthetic bundles; it is
never enabled.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import hashlib
import json
import logging
import math
import os
import pickle
import subprocess
import sys
import uuid
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from bm_common.problems import ApiError
from twin import control, manifest, rc
from twin import bundle_validation as bv
from twin.bundle_validation import (ControlView, ControlZone, PowerFit, PowerModel, ThermalView, ThermalZone,
                                    ValveLag, validate_bundle)
from twin.manifest import ApprovedModel
from twin.verified_loader import DETAIL, VerifiedArtefact

LOGGER = "twin.bundle_validation"
BUILDING = "b-syn"
TV = "rc-20260101000000-0123abcd"                       # synthetic versions in the training formats
CV = "pi-20260101000000-4567cdef"
THERMAL_ID = "1111aaaa-2222-4333-8444-5555bbbbcccc"     # synthetic uuid
ZONES = ("z-a", "z-b")
VIEW_TYPES = (ThermalView, ThermalZone, ControlView, ControlZone, ValveLag, PowerModel, PowerFit)
IMMUTABLE_LEAVES = (str, float, int, bool, type(None))


# ---------------------------------------------------------------- synthetic bundles

def _params(structure: str, kind: str | None) -> dict:
    p = {"a": 0.02, "f": 0.1, "g": 0.03, "b": 0.4, "c": 0.15, "d": -0.01, "e": 0.01}
    if kind == "cooling":
        p["c"] = -0.15
    if kind != "mixed":
        p["d"] = 0.0
    if kind is None:
        p["c"] = 0.0
    return {n: p[n] for n in rc.NAMES[structure]}


def _thermal_zone(kind: str | None = "mixed", structure: str = "1r1c") -> dict:
    return {"kind": kind, "fits": {structure: {"params": _params(structure, kind), "at_bounds": []}},
            "arx": {"a": 0.02, "b": 0.4, "e": 0.01}, "direct": {"1h": [0.1] * 6}, "train_runs": 40,
            "structure": structure, "params": _params(structure, kind), "validation": {"1h": {"runs": 10}},
            "selection": {"criterion": "x", "values": {structure: 0.3}},
            "plausibility": {"stable": True, "time_constants_h": [12.0], "plausible": True},
            "envelope": {"air_temperature_degc": [18.0, 26.0]}}


def thermal_bundle(zones: dict | None = None) -> dict:
    zones = zones if zones is not None else {"z-a": _thermal_zone("mixed", "1r1c"),
                                             "z-b": _thermal_zone("mixed", "2r2c"),
                                             "z-c": _thermal_zone(None, "1r1c")}
    return {"kind": "thermal", "version": TV, "building_id": BUILDING, "timezone": "Europe/Zurich",
            "split": {"train": {"start": "2022-01-01T00:00:00Z", "end": "2022-03-02T00:00:00Z"}},
            "spec": {"building_id": BUILDING, "algorithm": "rc", "structures": ["1r1c", "2r2c"]},
            "zones": zones, "skipped": {"z-s": "only 3 complete 24-h training runs (need 20)"},
            "filtered_rows": [{"zone": "z-a", "rows": 2}], "hvac_sign_validation": {"agreement": 0.9}}


def _lag_record(instant: str, selected: bool, alpha: float = 0.3) -> dict:
    return {"rule": "valve lag selected if ...", "selected": selected, "plausible": True,
            "closed_loop_criterion": {instant: 0.5, f"{instant}_lag": 0.49},
            "valve_replay_rmse": {instant: 0.2, f"{instant}_lag": None},
            "alpha": alpha, "valve_time_constant_h": control.valve_time_constant_h({"alpha": alpha})}


def _controller(structure: str, alpha: float = 0.3) -> dict:
    c = {"kp": 0.5, "ki": 0.05, "u0": 0.0} if control.base(structure) == "pi" else {"kp": 0.5, "ki": 0.0, "u0": 0.2}
    if control.has_lag(structure):
        c["alpha"] = alpha
    return c


def _control_zone(protocol: str, instant: str = "pi", lag: str | None = None, kind: str = "mixed") -> dict:
    """lag: None (m2), 'selected' or 'unselected' (m2.1)."""
    structure = f"{instant}_lag" if lag == "selected" else instant
    zone = {"kind": kind, "thermal_structure": "1r1c", "structure": structure, "controller": _controller(structure),
            "constant_ref": {"kp": 0.4, "ki": 0.0, "u0": 0.1, "ref": 21.0}, "fits": {instant: {"params": {}}},
            "plausibility": {"gain_ok": True, "plausible": True}, "checks": {instant: {"plausible": True}},
            "selection": {"criterion": "x"}, "setpoint_median_degc": 21.5, "setpoint_evidence": "consistent",
            "validation": {"valve": {}}, "whatif": {"off": {}}, "train_runs": 30, "switch_over_trm_degc": 15.0}
    if protocol == "m2.1":
        zone.update({"lag": _lag_record(instant, lag == "selected"), "instant_structure": instant})
    return zone


def _power(protocol: str) -> dict:
    if protocol == "m2.1":
        fits = {"split": {"C_kwh_per_k": [1.2, 0.8], "p0_kw": 0.0, "at_zero": [], "C_labels": ["heating", "cooling"]},
                "pooled": {"C_kwh_per_k": [1.0], "p0_kw": 0.05, "at_zero": []}}
        structure = "split"
    else:
        fits = {"pooled": {"C_kwh_per_k": [1.0], "p0_kw": 0.05, "at_zero": []},
                "per_zone": {"C_kwh_per_k": [1.1, 0.0], "p0_kw": -0.02, "at_zero": [1]}}
        structure = "pooled"
    return {"zones": list(ZONES), "fits": fits, "weather_linear": [0.1, 0.2, 0.3], "train_steps": 4000.0,
            "structure": structure, "selection": {"criterion": "x", "protocol": protocol},
            "validation": {"rmse": 0.3}}


def control_bundle(protocol: str = "m2.1", *, legacy: bool = False, lag: str = "selected", power: bool = True) -> dict:
    """protocol 'm2' (legacy: no spec.protocol, as milestone 2 wrote it) or 'm2.1'."""
    spec = {"building_id": BUILDING, "algorithm": "pi", "structures": ["p", "pi"], "thermal_model_id": None}
    if not legacy:
        spec["protocol"] = protocol
    zl = lag if protocol == "m2.1" else None
    zones = {"z-a": _control_zone(protocol, "pi", zl), "z-b": _control_zone(protocol, "p", zl, kind="heating")}
    return {"kind": "control", "version": CV, "building_id": BUILDING, "thermal_model_id": THERMAL_ID,
            "thermal_version": TV, "split": {"train": {}}, "spec": spec, "zones": zones,
            "skipped": {"z-c": "no valve"}, "power": _power(protocol) if power else None,
            "result_types": {"measured": "sensor and meter data"}}


def entry(kind: str, protocol: str | None = None, **over) -> ApprovedModel:
    values = {"model_id": str(uuid.uuid4()), "module": "digital-twin", "kind": kind, "building_id": BUILDING,
              "version": TV if kind == "thermal" else CV, "protocol": protocol,
              "artefact_sha256": hashlib.sha256(b"synthetic artefact").hexdigest()}
    return ApprovedModel(**{**values, **over})


def art(bundle, kind: str = "thermal", protocol: str | None = None, **over) -> VerifiedArtefact:
    return VerifiedArtefact(model=entry(kind, protocol, **over), sha256="ab" * 32, size=1234, bundle=bundle)


def thermal_art(bundle=None, **over) -> VerifiedArtefact:
    return art(thermal_bundle() if bundle is None else bundle, "thermal", None, **over)


def control_art(bundle=None, protocol: str = "m2.1", **over) -> VerifiedArtefact:
    return art(control_bundle(protocol) if bundle is None else bundle, "control", protocol, **over)


def _secrets(a: VerifiedArtefact) -> list[str]:
    zones = list(a.bundle["zones"]) if type(a.bundle) is dict and type(a.bundle.get("zones")) is dict else []
    values = [a.model.model_id, a.model.artefact_sha256, a.sha256, TV, CV, BUILDING, THERMAL_ID, *ZONES, *zones,
              "z-s", "z-c", "only 3 complete", "no valve"]
    return [v for v in values if type(v) is str and len(v) >= 3]     # zone keys that are malformed on purpose


def refused(caplog, a: VerifiedArtefact, reason: str, *, snapshot: bool = True) -> ApiError:
    """validate_bundle refuses with the one generic MODEL_NOT_READY, logs exactly the fixed reason code,
    leaks nothing and leaves the bundle unchanged."""
    assert reason in bv.REASONS
    before = pickle.dumps(a.bundle) if snapshot else None
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=LOGGER), pytest.raises(ApiError) as exc:
        validate_bundle(a)
    err = exc.value
    assert err.code == "MODEL_NOT_READY" and err.status == 409 and err.detail == DETAIL == str(err)
    assert err.errors == [] and err.extra == {} and err.__cause__ is None and err.__context__ is None
    records = [r for r in caplog.records if r.name == LOGGER]
    assert len(records) == 1 and records[0].levelno == logging.WARNING and records[0].exc_info is None
    assert records[0].args == (reason,), records[0].args
    text = f"{err.detail} {err.args} {err.errors} {err.extra} {records[0].getMessage()}"
    for secret in _secrets(a) if snapshot else []:
        assert secret not in text, secret
    if snapshot:
        assert pickle.dumps(a.bundle) == before          # never modified, even on refusal
    return err


def accepted(a: VerifiedArtefact, caplog=None):
    before = pickle.dumps(a.bundle)
    view = validate_bundle(a)
    assert pickle.dumps(a.bundle) == before
    if caplog is not None:
        assert not [r for r in caplog.records if r.name == LOGGER]
    return view


def at(d: dict, *path):
    for p in path:
        d = d[p]
    return d


def setting(*path, value):
    def mutate(b):
        at(b, *path[:-1])[path[-1]] = value
    return mutate


def deleting(*path):
    def mutate(b):
        del at(b, *path[:-1])[path[-1]]
    return mutate


# ---------------------------------------------------------------- valid variants

@pytest.mark.parametrize("kind", [None, "mixed", "heating", "cooling"])
@pytest.mark.parametrize("structure", rc.STRUCTURES)
def test_thermal_variants_are_accepted(caplog, kind, structure):
    bundle = thermal_bundle({"z-a": _thermal_zone(kind, structure)})
    view = accepted(thermal_art(bundle), caplog)
    assert type(view) is ThermalView
    zone = view.zones["z-a"]
    assert (zone.kind, zone.structure, zone.plausible) == (kind, structure, True)
    assert dict(zone.params) == _params(structure, kind) and dict(view.skipped) == bundle["skipped"]


def test_thermal_view_identity_comes_from_the_manifest():
    a = thermal_art()
    view = validate_bundle(a)
    assert view.model is a.model and view.sha256 == a.sha256 and view.size == a.size
    assert {f.name for f in dataclasses.fields(ThermalView)} == {"model", "sha256", "size", "zones", "skipped", "_seal"}


@pytest.mark.parametrize("protocol,legacy", [("m2", True), ("m2", False), ("m2.1", False)],
                         ids=["m2_legacy", "m2", "m2.1"])
@pytest.mark.parametrize("power", [True, False], ids=["power", "no_power"])
def test_control_variants_are_accepted(caplog, protocol, legacy, power):
    bundle = control_bundle(protocol, legacy=legacy, power=power)
    view = accepted(control_art(bundle, protocol), caplog)
    assert type(view) is ControlView and view.protocol == protocol
    assert view.thermal_model_id == THERMAL_ID and view.thermal_version == TV
    assert set(view.zones) == set(ZONES) and dict(view.skipped) == {"z-c": "no valve"}
    for z, zone in view.zones.items():
        raw = bundle["zones"][z]
        assert dict(zone.controller) == raw["controller"] and zone.structure == raw["structure"]
        assert (zone.kind, zone.setpoint_median_degc, zone.setpoint_evidence) == (raw["kind"], 21.5, "consistent")
        assert (zone.lag is None) == (protocol == "m2") and (zone.instant_structure is None) == (protocol == "m2")
    if power:
        assert view.power.structure == bundle["power"]["structure"] and view.power.zones == ZONES
        assert set(view.power.fits) == set(bundle["power"]["fits"])
    else:
        assert view.power is None


@pytest.mark.parametrize("lag", ["selected", "unselected"])
@pytest.mark.parametrize("instant", control.STRUCTURES)
def test_m21_lag_variants_are_accepted(lag, instant):
    bundle = control_bundle("m2.1", lag=lag)
    bundle["zones"]["z-a"] = _control_zone("m2.1", instant, lag)
    zone = validate_bundle(control_art(bundle)).zones["z-a"]
    raw = bundle["zones"]["z-a"]["lag"]
    assert zone.instant_structure == instant and zone.lag.selected is (lag == "selected")
    assert zone.structure == (f"{instant}_lag" if lag == "selected" else instant)
    assert ("alpha" in zone.controller) is (lag == "selected")
    assert (zone.lag.alpha, zone.lag.valve_time_constant_h, zone.lag.plausible) == \
           (raw["alpha"], raw["valve_time_constant_h"], True)
    assert {f.name for f in dataclasses.fields(ValveLag)} == \
           {"selected", "plausible", "alpha", "valve_time_constant_h", "_seal"}


def test_m2_power_and_m21_power_views():
    m2 = validate_bundle(control_art(control_bundle("m2"), "m2")).power
    assert m2.fits["per_zone"].C_kwh_per_k == (1.1, 0.0) and m2.fits["per_zone"].at_zero == (1,)
    assert m2.fits["pooled"].C_labels is None
    m21 = validate_bundle(control_art()).power
    assert m21.fits["split"].C_labels == ("heating", "cooling") and m21.fits["split"].p0_kw == 0.0


@pytest.mark.parametrize("n_zones,n_skipped", [(64, 0), (60, 4), (1, 63)])
def test_64_zones_in_total_are_accepted(n_zones, n_skipped):
    zones = {f"z-{i}": _thermal_zone() for i in range(n_zones)}
    bundle = thermal_bundle(zones)
    bundle["skipped"] = {f"s-{i}": "no data" for i in range(n_skipped)}
    assert len(validate_bundle(thermal_art(bundle)).zones) == n_zones


def test_long_zone_keys_and_skipped_reasons_are_accepted():
    long_key, long_reason = "z" * 10_000, "r" * 10_000
    bundle = thermal_bundle({long_key: _thermal_zone()})
    bundle["skipped"] = {"z-s": long_reason}
    view = validate_bundle(thermal_art(bundle))
    assert list(view.zones) == [long_key] and view.skipped["z-s"] == long_reason


def test_extra_diagnostic_keys_inside_zone_records_are_accepted():
    t = thermal_bundle()
    t["zones"]["z-a"]["future_diagnostic"] = {"anything": [1, 2]}
    validate_bundle(thermal_art(t))
    c = control_bundle()
    c["zones"]["z-a"]["future_diagnostic"] = object()
    validate_bundle(control_art(c))


@pytest.mark.parametrize("structure,kind", [(s, k) for s in rc.STRUCTURES for k in (None, "mixed", "heating", "cooling")])
def test_thermal_parameters_on_their_bounds_are_accepted(structure, kind):
    names = rc.NAMES[structure]
    lo, hi = rc.bounds(names, kind)
    free = rc.free_names(structure, kind)
    for edge in (lo, hi):
        bundle = thermal_bundle({"z-a": _thermal_zone(kind, structure)})
        bundle["zones"]["z-a"]["params"] = {n: (float(edge[i]) if n in free else 0.0) for i, n in enumerate(names)}
        validate_bundle(thermal_art(bundle))


@pytest.mark.parametrize("structure", control.STRUCTURES + control.LAG_STRUCTURES)
def test_controller_parameters_on_their_bounds_are_accepted(structure):
    for side in (0, 1):
        bundle = control_bundle("m2.1", lag="selected" if control.has_lag(structure) else "unselected")
        zone = bundle["zones"]["z-a"] = _control_zone("m2.1", control.base(structure),
                                                       "selected" if control.has_lag(structure) else "unselected")
        ctrl = zone["controller"]
        for k in ctrl:
            ctrl[k] = float(control.BOUNDS[k][side])
        ctrl["ki" if control.base(structure) == "p" else "u0"] = 0.0
        if control.has_lag(structure):
            zone["lag"]["alpha"] = ctrl["alpha"]
            zone["lag"]["valve_time_constant_h"] = control.valve_time_constant_h(ctrl)
        validate_bundle(control_art(bundle))


def test_plausibility_value_never_decides_acceptance():
    t = thermal_bundle()
    for z in t["zones"].values():
        z["plausibility"]["plausible"] = False
    assert not any(z.plausible for z in validate_bundle(thermal_art(t)).zones.values())
    c = control_bundle()
    for z in c["zones"].values():
        z["plausibility"]["plausible"] = False
        z["lag"]["plausible"] = False
    view = validate_bundle(control_art(c))
    assert not any(z.plausible or z.lag.plausible for z in view.zones.values())


# ---------------------------------------------------------------- refusals: identity and protocol

THERMAL_REFUSALS = [
    ("not_a_dict", lambda b: None, "bad_type"),
    ("kind_mismatch", setting("kind", value="control"), "bundle_kind"),
    ("kind_missing", deleting("kind"), "bundle_kind"),
    ("kind_not_str", setting("kind", value=["thermal"]), "bundle_kind"),
    ("version_mismatch", setting("version", value="rc-20260101000000-ffffffff"), "bundle_identity"),
    ("building_mismatch", setting("building_id", value="b-other"), "bundle_identity"),
    ("spec_building_mismatch", setting("spec", "building_id", value="b-other"), "bundle_identity"),
    ("algorithm_mismatch", setting("spec", "algorithm", value="pi"), "bundle_identity"),
    ("structures_empty", setting("spec", "structures", value=[]), "bundle_identity"),
    ("structures_unknown", setting("spec", "structures", value=["3r3c"]), "bundle_identity"),
    ("structures_duplicate", setting("spec", "structures", value=["1r1c", "1r1c"]), "bundle_identity"),
    ("structures_too_many", setting("spec", "structures", value=["1r1c", "2r2c", "1r1c"]), "bundle_identity"),
    ("structures_not_list", setting("spec", "structures", value=("1r1c",)), "bad_type"),
    ("extra_top_key", setting("protocol", value="m2"), "bundle_keys"),
    ("missing_top_key", deleting("filtered_rows"), "bundle_keys"),
    ("m22_key", setting("confirmation", value={}), "research_flag"),
    ("extra_spec_key", setting("spec", "protocol", value="m2"), "bundle_keys"),
    ("missing_spec_key", deleting("spec", "structures"), "bundle_keys"),
    ("timezone_not_str", setting("timezone", value=None), "bad_type"),
    ("split_not_dict", setting("split", value=[]), "bad_type"),
    ("filtered_rows_not_list", setting("filtered_rows", value={}), "bad_type"),
    ("hvac_sign_not_dict", setting("hvac_sign_validation", value=[0.9]), "bad_type"),
]


@pytest.mark.parametrize("name,mutate,reason", THERMAL_REFUSALS, ids=[c[0] for c in THERMAL_REFUSALS])
def test_thermal_refusals(caplog, name, mutate, reason):
    bundle = thermal_bundle()
    mutate(bundle)
    refused(caplog, thermal_art(["not", "a", "dict"] if name == "not_a_dict" else bundle), reason)


def test_hvac_sign_validation_may_be_none():
    bundle = thermal_bundle()
    bundle["hvac_sign_validation"] = None
    validate_bundle(thermal_art(bundle))


def test_a_control_bundle_for_a_thermal_entry_and_back_is_refused(caplog):
    refused(caplog, art(control_bundle(), "thermal"), "bundle_kind")
    refused(caplog, art(thermal_bundle(), "control", "m2.1"), "bundle_kind")


CONTROL_REFUSALS = [
    ("version_mismatch", setting("version", value="pi-20260101000000-ffffffff"), "bundle_identity"),
    ("building_mismatch", setting("building_id", value="b-other"), "bundle_identity"),
    ("algorithm_mismatch", setting("spec", "algorithm", value="rc"), "bundle_identity"),
    ("structures_lag_in_spec", setting("spec", "structures", value=["pi_lag"]), "bundle_identity"),
    ("protocol_m22", setting("spec", "protocol", value="m2.2"), "bundle_protocol"),
    ("protocol_unknown", setting("spec", "protocol", value="m3"), "bundle_protocol"),
    ("protocol_not_str", setting("spec", "protocol", value=2.1), "bad_type"),
    ("protocol_other_approved", setting("spec", "protocol", value="m2"), "bundle_protocol"),
    ("m22_base_model_key", setting("base_control_model", value={"id": "x"}), "research_flag"),
    ("m22_meter_key", setting("meter", value={}), "research_flag"),
    ("m22_confirmation_key", setting("confirmation", value={}), "research_flag"),
    ("m22_spec_keys", setting("spec", "mode_source", value="meter"), "bundle_keys"),
    ("extra_top_key", setting("timezone", value="UTC"), "bundle_keys"),
    ("missing_top_key", deleting("result_types"), "bundle_keys"),
    ("thermal_model_id_not_uuid", setting("thermal_model_id", value="not-a-uuid"), "bundle_identity"),
    ("thermal_model_id_upper", setting("thermal_model_id", value=THERMAL_ID.upper()), "bundle_identity"),
    ("thermal_model_id_none", setting("thermal_model_id", value=None), "bad_type"),
    ("thermal_version_format", setting("thermal_version", value="rc-2026-0123abcd"), "bundle_identity"),
    ("thermal_version_control_format", setting("thermal_version", value=CV), "bundle_identity"),
    ("thermal_version_newline", setting("thermal_version", value=TV + "\n"), "bundle_identity"),
    ("thermal_version_long", setting("thermal_version", value=TV + "0"), "bundle_identity"),
    ("thermal_version_not_str", setting("thermal_version", value=None), "bad_type"),
    ("spec_thermal_model_id_type", setting("spec", "thermal_model_id", value=7), "bad_type"),
    ("result_types_not_dict", setting("result_types", value=[]), "bad_type"),
]


@pytest.mark.parametrize("name,mutate,reason", CONTROL_REFUSALS, ids=[c[0] for c in CONTROL_REFUSALS])
def test_control_refusals(caplog, name, mutate, reason):
    bundle = control_bundle("m2.1")
    mutate(bundle)
    refused(caplog, control_art(bundle, "m2.1"), reason)


# spec.thermal_model_id (control_training.spec): the request's config.thermal_model_id exactly as given, or
# None when training used the building's ACTIVE thermal model; the same for m2 and m2.1. The bundle-level
# thermal_model_id is the resolved row's canonical id (control_training.train).
CONTROL_FORMATS = [("m2", True), ("m2", False), ("m2.1", False)]
FORMAT_IDS = ["m2_legacy", "m2", "m2.1"]
OTHER_THERMAL_ID = "9999eeee-8888-4777-a666-5555dddd4444"         # synthetic uuid, not THERMAL_ID


class _IdStr(str):
    """A str subclass (module level, so the bundle can be pickled for the unchanged-bundle check)."""


@pytest.mark.parametrize("protocol,legacy", CONTROL_FORMATS, ids=FORMAT_IDS)
@pytest.mark.parametrize("requested", [
    None,                                                  # training used the building's ACTIVE thermal model
    THERMAL_ID,                                            # canonical, as the test fixtures and CLI pass it
    THERMAL_ID.upper(),                                    # other spellings registry.get resolves to the same row
    "{" + THERMAL_ID + "}",
    THERMAL_ID.replace("-", ""),
], ids=["none", "canonical", "upper", "braces", "no_hyphens"])
def test_spec_thermal_model_id_naming_the_bundle_thermal_model_is_accepted(caplog, protocol, legacy, requested):
    bundle = control_bundle(protocol, legacy=legacy)
    bundle["spec"]["thermal_model_id"] = requested
    view = accepted(control_art(bundle, protocol), caplog)
    assert view.thermal_model_id == THERMAL_ID            # the bundle-level id; the spec value is never exposed
    assert {f.name for f in dataclasses.fields(ControlView)} == {
        "model", "sha256", "size", "protocol", "thermal_model_id", "thermal_version", "zones", "skipped", "power",
        "_seal"}


@pytest.mark.parametrize("protocol,legacy", CONTROL_FORMATS, ids=FORMAT_IDS)
@pytest.mark.parametrize("requested", [
    OTHER_THERMAL_ID,                                      # another thermal model
    OTHER_THERMAL_ID.upper(),
    THERMAL_ID[:-1] + ("d" if THERMAL_ID[-1] != "d" else "e"),   # one hex digit off
    "",                                                    # control_training.spec refuses an empty id
    "not-a-uuid",
    THERMAL_ID + "0",                                      # too long
    THERMAL_ID[:-1],                                       # too short
], ids=["other", "other_upper", "one_digit_off", "empty", "not_uuid", "too_long", "too_short"])
def test_spec_thermal_model_id_naming_another_model_is_refused(caplog, protocol, legacy, requested):
    bundle = control_bundle(protocol, legacy=legacy)
    bundle["spec"]["thermal_model_id"] = requested
    err = refused(caplog, control_art(bundle, protocol), "bundle_identity")
    text = f"{err.detail} {err.args} {caplog.text}"
    assert not requested or requested not in text and requested.lower() not in text


@pytest.mark.parametrize("protocol,legacy", CONTROL_FORMATS, ids=FORMAT_IDS)
def test_spec_thermal_model_id_mismatch_is_refused_even_with_a_matching_manifest(caplog, protocol, legacy):
    """The bundle-level id names THERMAL_ID, the request named another model: no field the manifest
    controls can make that consistent."""
    bundle = control_bundle(protocol, legacy=legacy)
    bundle["spec"]["thermal_model_id"] = OTHER_THERMAL_ID
    for over in ({}, {"model_id": THERMAL_ID}, {"model_id": OTHER_THERMAL_ID}):
        refused(caplog, control_art(bundle, protocol, **over), "bundle_identity")


@pytest.mark.parametrize("protocol,legacy", CONTROL_FORMATS, ids=FORMAT_IDS)
@pytest.mark.parametrize("requested", [7, 1.0, True, b"x", [THERMAL_ID], uuid.UUID(THERMAL_ID),
                                       _IdStr(THERMAL_ID)],
                         ids=["int", "float", "bool", "bytes", "list", "uuid_object", "str_subclass"])
def test_spec_thermal_model_id_must_be_an_exact_str_or_none(caplog, protocol, legacy, requested):
    bundle = control_bundle(protocol, legacy=legacy)
    bundle["spec"]["thermal_model_id"] = requested
    refused(caplog, control_art(bundle, protocol), "bad_type")


@pytest.mark.parametrize("protocol,legacy", CONTROL_FORMATS, ids=FORMAT_IDS)
def test_spec_thermal_model_id_key_is_required(caplog, protocol, legacy):
    """Every producer writes the key (None when not given); a missing key is a schema error."""
    bundle = control_bundle(protocol, legacy=legacy)
    del bundle["spec"]["thermal_model_id"]
    refused(caplog, control_art(bundle, protocol), "bundle_keys")


def test_spec_thermal_model_id_is_checked_after_the_bundle_level_id(caplog):
    """A malformed bundle-level id is refused as such, whatever the spec says."""
    bundle = control_bundle("m2.1")
    bundle["spec"]["thermal_model_id"] = THERMAL_ID
    bundle["thermal_model_id"] = THERMAL_ID.upper()
    refused(caplog, control_art(bundle, "m2.1"), "bundle_identity")
    bundle["thermal_model_id"] = None
    refused(caplog, control_art(bundle, "m2.1"), "bad_type")


def test_legacy_m2_bundle_is_refused_for_an_m21_entry(caplog):
    refused(caplog, control_art(control_bundle("m2", legacy=True), "m2.1"), "bundle_protocol")


def test_m21_bundle_is_refused_for_an_m2_entry(caplog):
    refused(caplog, control_art(control_bundle("m2.1"), "m2"), "bundle_protocol")


def test_derived_m22_bundle_is_refused(caplog):
    """Synthetic only, derived from an m2.1 bundle as control_training.train_m22 would extend it; m2.2 is
    never enabled. Refused against every approved protocol."""
    bundle = control_bundle("m2.1")
    bundle["spec"].update({"protocol": "m2.2", "base_control_model_id": str(uuid.uuid4()), "mode_source": "meter"})
    bundle.update({"base_control_model": {"id": str(uuid.uuid4()), "version": CV, "sha256": "0" * 64},
                   "meter": {"source": "x"}, "confirmation": {"passed": True}})
    for protocol in manifest.SCENARIO_CONTROL_PROTOCOLS:
        refused(caplog, control_art(bundle, protocol), "research_flag")
    del bundle["base_control_model"], bundle["meter"], bundle["confirmation"]
    for protocol in manifest.SCENARIO_CONTROL_PROTOCOLS:
        refused(caplog, control_art(bundle, protocol), "bundle_protocol")


def test_m2_with_m21_only_features_is_refused(caplog):
    for mutate, reason in [
            (lambda b: b["zones"]["z-a"].update({"structure": "pi_lag", "controller": _controller("pi_lag")}), "zone"),
            (lambda b: b["zones"]["z-a"].update({"lag": _lag_record("pi", False)}), "lag"),
            (lambda b: b["zones"]["z-a"].update({"instant_structure": "pi"}), "lag"),
            (lambda b: b.update({"power": _power("m2.1")}), "power")]:
        for legacy in (True, False):
            bundle = control_bundle("m2", legacy=legacy)
            mutate(bundle)
            refused(caplog, control_art(bundle, "m2"), reason)


@pytest.mark.parametrize("where", ["controller", "zone"])
@pytest.mark.parametrize("flag", sorted(bv.RESEARCH_FLAGS))
@pytest.mark.parametrize("protocol", ["m2", "m2.1"])
def test_research_flags_are_refused(caplog, where, flag, protocol):
    bundle = control_bundle(protocol)
    zone = bundle["zones"]["z-a"]
    (zone["controller"] if where == "controller" else zone)[flag] = 1.0
    refused(caplog, control_art(bundle, protocol), "research_flag")


# ---------------------------------------------------------------- refusals: zones and records

ZONE_REFUSALS = [
    ("zones_empty", setting("zones", value={}), "zones"),
    ("zones_not_dict", setting("zones", value=[]), "bad_type"),
    ("zone_key_not_str", lambda b: b["zones"].update({7: b["zones"].pop("z-a")}), "bad_type"),
    ("zone_key_pattern", lambda b: b["zones"].update({"Z-A": b["zones"].pop("z-a")}), "zones"),
    ("zone_key_newline", lambda b: b["zones"].update({"z-a\n": b["zones"].pop("z-a")}), "zones"),
    ("zone_key_empty", lambda b: b["zones"].update({"": b["zones"].pop("z-a")}), "zones"),
    ("zone_key_leading_dash", lambda b: b["zones"].update({"-a": b["zones"].pop("z-a")}), "zones"),
    ("skipped_key_pattern", setting("skipped", value={"z s": "x"}), "zones"),
    ("skipped_value_not_str", setting("skipped", value={"z-s": None}), "bad_type"),
    ("skipped_not_dict", setting("skipped", value=[]), "bad_type"),
    ("zones_skipped_overlap", setting("skipped", value={"z-a": "no data"}), "zones"),
    ("record_not_dict", setting("zones", "z-a", value=[]), "bad_type"),
    ("record_missing_params", deleting("zones", "z-a", "params"), "zone"),
    ("record_missing_kind", deleting("zones", "z-a", "kind"), "zone"),
    ("record_missing_plausibility", deleting("zones", "z-a", "plausibility"), "zone"),
    ("kind_unknown", setting("zones", "z-a", "kind", value="radiant"), "zone"),
    ("kind_not_str", setting("zones", "z-a", "kind", value=1), "zone"),
    ("structure_unknown", setting("zones", "z-a", "structure", value="3r3c"), "zone"),
    ("structure_not_str", setting("zones", "z-a", "structure", value=None), "bad_type"),
    ("plausibility_not_dict", setting("zones", "z-a", "plausibility", value=True), "bad_type"),
    ("plausible_missing", deleting("zones", "z-a", "plausibility", "plausible"), "zone"),
    ("plausible_int", setting("zones", "z-a", "plausibility", "plausible", value=1), "bad_type"),
    ("plausible_numpy", setting("zones", "z-a", "plausibility", "plausible", value=np.bool_(True)), "bad_type"),
    ("params_not_dict", setting("zones", "z-a", "params", value=[0.1]), "bad_type"),
    ("params_missing_name", deleting("zones", "z-a", "params", "e"), "params"),
    ("params_extra_name", setting("zones", "z-a", "params", "f", value=0.1), "params"),
    ("params_unfitted_d", setting("zones", "z-c", "params", "d", value=-0.01), "params"),
    ("params_unfitted_c", setting("zones", "z-c", "params", "c", value=0.1), "params"),
]


@pytest.mark.parametrize("name,mutate,reason", ZONE_REFUSALS, ids=[c[0] for c in ZONE_REFUSALS])
def test_zone_refusals(caplog, name, mutate, reason):
    bundle = thermal_bundle()
    mutate(bundle)
    refused(caplog, thermal_art(bundle), reason)


def test_structure_not_in_spec_is_refused(caplog):
    bundle = thermal_bundle()
    bundle["spec"]["structures"] = ["1r1c"]                 # z-b is 2r2c
    refused(caplog, thermal_art(bundle), "zone")


def test_heating_or_cooling_with_a_nonzero_d_is_refused(caplog):
    for kind in ("heating", "cooling"):
        bundle = thermal_bundle({"z-a": _thermal_zone(kind)})
        bundle["zones"]["z-a"]["params"]["d"] = -0.01
        refused(caplog, thermal_art(bundle), "params")


@pytest.mark.parametrize("n_zones,n_skipped", [(65, 0), (60, 5), (1, 64)])
def test_more_than_64_zones_in_total_is_refused(caplog, n_zones, n_skipped):
    bundle = thermal_bundle({f"z-{i}": _thermal_zone() for i in range(n_zones)})
    bundle["skipped"] = {f"s-{i}": "no data" for i in range(n_skipped)}
    refused(caplog, thermal_art(bundle), "too_large")


CONTROL_ZONE_REFUSALS = [
    ("kind_none", setting("zones", "z-a", "kind", value=None), "bad_type"),
    ("kind_unknown", setting("zones", "z-a", "kind", value="radiant"), "zone"),
    ("thermal_structure_unknown", setting("zones", "z-a", "thermal_structure", value="3r3c"), "zone"),
    ("structure_unknown", setting("zones", "z-a", "structure", value="pid"), "zone"),
    ("evidence_unknown", setting("zones", "z-a", "setpoint_evidence", value="maybe"), "zone"),
    ("missing_setpoint_median", deleting("zones", "z-a", "setpoint_median_degc"), "zone"),
    ("missing_switch_over", deleting("zones", "z-a", "switch_over_trm_degc"), "zone"),
    ("missing_controller", deleting("zones", "z-a", "controller"), "zone"),
    ("controller_not_dict", setting("zones", "z-a", "controller", value=[0.5]), "bad_type"),
    ("controller_missing_key", deleting("zones", "z-a", "controller", "kp"), "controller"),
    ("controller_extra_key", setting("zones", "z-a", "controller", "ref", value=21.0), "controller"),
    ("controller_alpha_on_instant", setting("zones", "z-b", "controller", "alpha", value=0.3), "controller"),
    ("controller_unfitted_u0_pi", setting("zones", "z-b", "controller", "u0", value=0.1), "controller"),
    ("missing_lag_m21", deleting("zones", "z-a", "lag"), "lag"),
    ("missing_instant_m21", deleting("zones", "z-a", "instant_structure"), "lag"),
]


@pytest.mark.parametrize("name,mutate,reason", CONTROL_ZONE_REFUSALS, ids=[c[0] for c in CONTROL_ZONE_REFUSALS])
def test_control_zone_refusals(caplog, name, mutate, reason):
    bundle = control_bundle("m2.1", lag="unselected")      # z-a 'pi' unselected, z-b 'p' unselected
    if name == "controller_unfitted_u0_pi":
        bundle["zones"]["z-b"] = _control_zone("m2.1", "pi", "unselected")
    mutate(bundle)
    refused(caplog, control_art(bundle), reason)


def test_p_controller_with_a_nonzero_ki_is_refused(caplog):
    bundle = control_bundle("m2")
    bundle["zones"]["z-b"]["controller"]["ki"] = 0.05     # z-b is a 'p' controller
    refused(caplog, control_art(bundle, "m2"), "controller")


def test_controller_structure_not_in_spec_is_refused(caplog):
    bundle = control_bundle("m2")
    bundle["spec"]["structures"] = ["pi"]                 # z-b is 'p'
    refused(caplog, control_art(bundle, "m2"), "zone")


LAG_REFUSALS = [
    ("lag_not_dict", setting("zones", "z-a", "lag", value=None), "bad_type"),
    ("lag_missing_key", deleting("zones", "z-a", "lag", "rule"), "lag"),
    ("lag_extra_key", setting("zones", "z-a", "lag", "note", value="x"), "lag"),
    ("rule_not_str", setting("zones", "z-a", "lag", "rule", value=None), "bad_type"),
    ("selected_not_bool", setting("zones", "z-a", "lag", "selected", value=1), "bad_type"),
    ("plausible_not_bool", setting("zones", "z-a", "lag", "plausible", value=None), "bad_type"),
    ("instant_unknown", setting("zones", "z-a", "instant_structure", value="pid"), "lag"),
    ("instant_is_lag", setting("zones", "z-a", "instant_structure", value="pi_lag"), "lag"),
    ("instant_not_str", setting("zones", "z-a", "instant_structure", value=None), "bad_type"),
    ("selected_but_instant_structure", setting("zones", "z-a", "structure", value="pi"), "controller"),
    ("selected_alpha_mismatch", setting("zones", "z-a", "lag", "alpha", value=0.31), "lag"),
    ("selected_tau_mismatch", setting("zones", "z-a", "lag", "valve_time_constant_h", value=1.0), "lag"),
    ("selected_wrong_instant", setting("zones", "z-a", "instant_structure", value="p"), "lag"),
    ("alpha_out_of_bounds", setting("zones", "z-a", "lag", "alpha", value=1.5), "out_of_bounds"),
    ("tau_negative", setting("zones", "z-a", "lag", "valve_time_constant_h", value=-0.1), "out_of_bounds"),
    ("criterion_not_dict", setting("zones", "z-a", "lag", "closed_loop_criterion", value=[0.5]), "bad_type"),
    ("criterion_wrong_keys", setting("zones", "z-a", "lag", "closed_loop_criterion", value={"pi": 0.5}), "lag"),
    ("criterion_nan", setting("zones", "z-a", "lag", "closed_loop_criterion", "pi", value=math.nan), "not_finite"),
    ("criterion_bool", setting("zones", "z-a", "lag", "closed_loop_criterion", "pi", value=True), "bad_type"),
    ("criterion_int", setting("zones", "z-a", "lag", "closed_loop_criterion", "pi", value=1), "bad_type"),
    ("rmse_inf", setting("zones", "z-a", "lag", "valve_replay_rmse", "pi", value=math.inf), "not_finite"),
    ("rmse_wrong_keys", setting("zones", "z-a", "lag", "valve_replay_rmse", value={"pi": 0.2, "p": 0.1}), "lag"),
    ("rmse_str", setting("zones", "z-a", "lag", "valve_replay_rmse", "pi_lag", value="0.2"), "bad_type"),
]


@pytest.mark.parametrize("name,mutate,reason", LAG_REFUSALS, ids=[c[0] for c in LAG_REFUSALS])
def test_lag_refusals(caplog, name, mutate, reason):
    bundle = control_bundle("m2.1", lag="selected")        # z-a: 'pi_lag' selected
    mutate(bundle)
    refused(caplog, control_art(bundle), reason)


LAG_DIAGNOSTICS = ("closed_loop_criterion", "valve_replay_rmse")


class _FloatSubclass(float):
    pass


class _DictSubclass(dict):
    pass


BAD_DIAGNOSTIC_VALUES = [
    ("nan", math.nan, "not_finite"), ("+inf", math.inf, "not_finite"), ("-inf", -math.inf, "not_finite"),
    ("true", True, "bad_type"), ("false", False, "bad_type"), ("int", 1, "bad_type"), ("int_zero", 0, "bad_type"),
    ("str", "0.5", "bad_type"), ("str_nan", "nan", "bad_type"), ("np_float64", np.float64(0.5), "bad_type"),
    ("np_float64_nan", np.float64("nan"), "bad_type"), ("np_float32", np.float32(0.5), "bad_type"),
    ("np_int64", np.int64(1), "bad_type"), ("np_bool", np.bool_(True), "bad_type"),
    ("float_subclass", _FloatSubclass(0.5), "bad_type")]
# (A MappingProxyType cannot be pickled, so it cannot come out of a joblib artefact.)
NON_DICT_DIAGNOSTICS = [("none", None), ("list", [0.5, 0.49]), ("tuple", (("pi", 0.5), ("pi_lag", 0.49))),
                        ("str", "pi"), ("float", 0.5)]


@pytest.mark.parametrize("lag", ["selected", "unselected"])
@pytest.mark.parametrize("slot", ["instant", "lagged"])
@pytest.mark.parametrize("label,value,reason", BAD_DIAGNOSTIC_VALUES, ids=[c[0] for c in BAD_DIAGNOSTIC_VALUES])
@pytest.mark.parametrize("diagnostic", LAG_DIAGNOSTICS)
def test_lag_diagnostic_values_must_be_finite_floats_or_none(caplog, diagnostic, label, value, reason, slot, lag):
    """Both diagnostic dicts, both of their keys, both lag decisions: one shared validation path."""
    bundle = control_bundle("m2.1", lag=lag)              # z-a: instant structure 'pi'
    key = "pi" if slot == "instant" else "pi_lag"
    bundle["zones"]["z-a"]["lag"][diagnostic][key] = value
    refused(caplog, control_art(bundle), reason)


@pytest.mark.parametrize("lag", ["selected", "unselected"])
@pytest.mark.parametrize("label,value", NON_DICT_DIAGNOSTICS, ids=[c[0] for c in NON_DICT_DIAGNOSTICS])
@pytest.mark.parametrize("diagnostic", LAG_DIAGNOSTICS)
def test_lag_diagnostics_must_be_exact_dicts(caplog, diagnostic, label, value, lag):
    bundle = control_bundle("m2.1", lag=lag)
    bundle["zones"]["z-a"]["lag"][diagnostic] = value
    refused(caplog, control_art(bundle), "bad_type")


@pytest.mark.parametrize("diagnostic", LAG_DIAGNOSTICS)
def test_lag_diagnostic_dict_subclass_and_key_types_are_refused(caplog, diagnostic):
    bundle = control_bundle("m2.1")
    lag = bundle["zones"]["z-a"]["lag"]
    lag[diagnostic] = _DictSubclass(lag[diagnostic])
    refused(caplog, control_art(bundle), "bad_type")
    bundle = control_bundle("m2.1")
    bundle["zones"]["z-a"]["lag"][diagnostic][1] = 0.5    # a non-str key, checked before the key set
    refused(caplog, control_art(bundle), "bad_type")


@pytest.mark.parametrize("keys", [(), ("pi",), ("pi_lag",), ("pi", "pi_lag", "p"), ("p", "p_lag"), ("pi", "p_lag")],
                         ids=["empty", "instant_only", "lagged_only", "third_key", "other_structure", "mixed"])
@pytest.mark.parametrize("diagnostic", LAG_DIAGNOSTICS)
def test_lag_diagnostics_need_exactly_the_two_structure_keys(caplog, diagnostic, keys):
    bundle = control_bundle("m2.1")
    bundle["zones"]["z-a"]["lag"][diagnostic] = {k: 0.5 for k in keys}
    refused(caplog, control_art(bundle), "lag")


@pytest.mark.parametrize("lag", ["selected", "unselected"])
@pytest.mark.parametrize("values", [(0.5, 0.49), (None, 0.49), (0.5, None), (None, None), (0.0, -1.5)],
                         ids=["floats", "instant_none", "lagged_none", "both_none", "zero_and_negative"])
@pytest.mark.parametrize("diagnostic", LAG_DIAGNOSTICS)
def test_lag_diagnostics_accept_finite_floats_and_none(diagnostic, values, lag):
    bundle = control_bundle("m2.1", lag=lag)
    bundle["zones"]["z-a"]["lag"][diagnostic] = dict(zip(("pi", "pi_lag"), values))
    zone = validate_bundle(control_art(bundle)).zones["z-a"]
    assert zone.lag.selected is (lag == "selected")


def test_unselected_lag_with_the_lag_structure_is_refused(caplog):
    bundle = control_bundle("m2.1", lag="unselected")
    zone = bundle["zones"]["z-a"]
    zone.update({"structure": "pi_lag", "controller": _controller("pi_lag")})
    refused(caplog, control_art(bundle), "lag")


POWER_REFUSALS = [
    ("power_not_dict", setting("power", value=[]), "bad_type"),
    ("power_missing_key", deleting("power", "weather_linear"), "power"),
    ("power_extra_key", setting("power", "note", value="x"), "power"),
    ("zones_not_list", setting("power", "zones", value=("z-a",)), "bad_type"),
    ("zones_empty", setting("power", "zones", value=[]), "power"),
    ("zones_duplicate", setting("power", "zones", value=["z-a", "z-a"]), "power"),
    ("zones_unknown", setting("power", "zones", value=["z-a", "z-x"]), "power"),
    ("zones_too_many", setting("power", "zones", value=["z-a"] * 65), "too_large"),
    ("fits_missing", deleting("power", "fits", "pooled"), "power"),
    ("fits_m2_structure", setting("power", "fits", "per_zone", value={}), "power"),
    ("structure_not_fitted", setting("power", "structure", value="per_zone"), "power"),
    ("structure_not_str", setting("power", "structure", value=None), "bad_type"),
    ("fit_missing_key", deleting("power", "fits", "pooled", "at_zero"), "power"),
    ("fit_extra_key", setting("power", "fits", "pooled", "C_labels", value=["x"]), "power"),
    ("split_without_labels", deleting("power", "fits", "split", "C_labels"), "power"),
    ("split_wrong_labels", setting("power", "fits", "split", "C_labels", value=["cooling", "heating"]), "power"),
    ("split_labels_not_list", setting("power", "fits", "split", "C_labels", value=("heating", "cooling")), "bad_type"),
    ("split_offset", setting("power", "fits", "split", "p0_kw", value=0.1), "power"),
    ("split_wrong_length", setting("power", "fits", "split", "C_kwh_per_k", value=[1.0]), "power"),
    ("pooled_wrong_length", setting("power", "fits", "pooled", "C_kwh_per_k", value=[1.0, 2.0]), "power"),
    ("C_not_list", setting("power", "fits", "pooled", "C_kwh_per_k", value=(1.0,)), "bad_type"),
    ("C_negative", setting("power", "fits", "pooled", "C_kwh_per_k", value=[-0.1]), "out_of_bounds"),
    ("C_nan", setting("power", "fits", "pooled", "C_kwh_per_k", value=[math.nan]), "not_finite"),
    ("C_int", setting("power", "fits", "pooled", "C_kwh_per_k", value=[1]), "bad_type"),
    ("p0_inf", setting("power", "fits", "pooled", "p0_kw", value=-math.inf), "not_finite"),
    ("at_zero_not_list", setting("power", "fits", "pooled", "at_zero", value=(0,)), "bad_type"),
    ("at_zero_out_of_range", setting("power", "fits", "pooled", "at_zero", value=[1]), "power"),
    ("at_zero_negative", setting("power", "fits", "pooled", "at_zero", value=[-1]), "power"),
    ("at_zero_float", setting("power", "fits", "pooled", "at_zero", value=[0.0]), "bad_type"),
    ("at_zero_bool", setting("power", "fits", "pooled", "at_zero", value=[False]), "bad_type"),
    ("at_zero_too_long", setting("power", "fits", "pooled", "at_zero", value=[0, 0]), "power"),
    ("weather_linear_not_list", setting("power", "weather_linear", value=None), "bad_type"),
    ("train_steps_int", setting("power", "train_steps", value=4000), "bad_type"),
    ("selection_not_dict", setting("power", "selection", value=None), "bad_type"),
    ("validation_not_dict", setting("power", "validation", value=None), "bad_type"),
]


@pytest.mark.parametrize("name,mutate,reason", POWER_REFUSALS, ids=[c[0] for c in POWER_REFUSALS])
def test_power_refusals(caplog, name, mutate, reason):
    bundle = control_bundle("m2.1")                       # split + pooled
    mutate(bundle)
    refused(caplog, control_art(bundle), reason)


def test_m2_per_zone_power_needs_one_coefficient_per_zone(caplog):
    bundle = control_bundle("m2")
    bundle["power"]["fits"]["per_zone"]["C_kwh_per_k"] = [1.0]
    refused(caplog, control_art(bundle, "m2"), "power")


def test_power_zone_may_be_a_skipped_controller_zone():
    bundle = control_bundle("m2")
    bundle["power"]["zones"] = ["z-a", "z-c"]             # z-c is skipped by the controller (no setpoint etc.)
    assert validate_bundle(control_art(bundle, "m2")).power.zones == ("z-a", "z-c")


# ---------------------------------------------------------------- numbers and bounds

BAD_NUMBERS = [(True, "bad_type"), (1, "bad_type"), (np.float64(0.1), "bad_type"), ("0.1", "bad_type"),
               (None, "bad_type"), (math.nan, "not_finite"), (math.inf, "not_finite"), (-math.inf, "not_finite")]
NUMERIC_FIELDS = [
    ("thermal_param", lambda b, v: b["zones"]["z-a"]["params"].__setitem__("a", v)),
    ("controller_kp", lambda b, v: b["zones"]["z-a"]["controller"].__setitem__("kp", v)),
    ("controller_alpha", lambda b, v: b["zones"]["z-a"]["controller"].__setitem__("alpha", v)),
    ("setpoint_median", lambda b, v: b["zones"]["z-a"].__setitem__("setpoint_median_degc", v)),
    ("lag_alpha", lambda b, v: b["zones"]["z-a"]["lag"].__setitem__("alpha", v)),
    ("lag_tau", lambda b, v: b["zones"]["z-a"]["lag"].__setitem__("valve_time_constant_h", v)),
    ("power_C", lambda b, v: b["power"]["fits"]["pooled"].__setitem__("C_kwh_per_k", [v])),
    ("power_p0", lambda b, v: b["power"]["fits"]["pooled"].__setitem__("p0_kw", v)),
]


@pytest.mark.parametrize("value,reason", BAD_NUMBERS, ids=[repr(v) for v, _ in BAD_NUMBERS])
@pytest.mark.parametrize("field,put", NUMERIC_FIELDS, ids=[f for f, _ in NUMERIC_FIELDS])
def test_bad_numbers_are_refused(caplog, field, put, value, reason):
    bundle = thermal_bundle() if field == "thermal_param" else control_bundle("m2.1", lag="selected")
    put(bundle, value)
    a = thermal_art(bundle) if field == "thermal_param" else control_art(bundle)
    refused(caplog, a, reason)


@pytest.mark.parametrize("value,reason", [(None, None), (True, "bad_type"), (15, "bad_type"),
                                          (math.nan, "not_finite"), (np.float64(15.0), "bad_type")])
def test_switch_over_is_a_finite_float_or_none(caplog, value, reason):
    bundle = control_bundle("m2.1")
    bundle["zones"]["z-a"]["switch_over_trm_degc"] = value
    if reason is None:
        assert validate_bundle(control_art(bundle)).zones["z-a"].switch_over_trm_degc is None
    else:
        refused(caplog, control_art(bundle), reason)


@pytest.mark.parametrize("structure,kind", [(s, k) for s in rc.STRUCTURES for k in (None, "mixed", "heating", "cooling")])
def test_thermal_parameters_just_past_their_bounds_are_refused(caplog, structure, kind):
    names = rc.NAMES[structure]
    lo, hi = rc.bounds(names, kind)
    for i, n in enumerate(names):
        if n not in rc.free_names(structure, kind):
            continue
        for edge, direction in ((lo[i], -math.inf), (hi[i], math.inf)):
            bundle = thermal_bundle({"z-a": _thermal_zone(kind, structure)})
            bundle["zones"]["z-a"]["params"][n] = float(np.nextafter(float(edge), direction))
            refused(caplog, thermal_art(bundle), "out_of_bounds")


@pytest.mark.parametrize("key", ["kp", "ki", "u0", "alpha"])
def test_controller_parameters_just_past_their_bounds_are_refused(caplog, key):
    lo, hi = control.BOUNDS[key]
    for value in (float(np.nextafter(lo, -math.inf)), float(np.nextafter(hi, math.inf))):
        bundle = control_bundle("m2.1", lag="selected")    # z-a: pi_lag (kp, ki, alpha); u0 checked on z-b ('p')
        target = bundle["zones"]["z-b" if key == "u0" else "z-a"]["controller"]
        target[key] = value
        refused(caplog, control_art(bundle), "out_of_bounds")


# ---------------------------------------------------------------- hostile objects

ARMED: list[str] = []
CALLS: list[str] = []


def _trap(name):
    def method(self, *a, **k):
        if ARMED:
            CALLS.append(name)
            raise AssertionError(f"{name} called")
        return getattr(super(type(self), self), name)(*a, **k)
    return method


class EvilDict(dict):
    __getitem__ = _trap("__getitem__")
    __contains__ = _trap("__contains__")
    __iter__ = _trap("__iter__")
    keys = _trap("keys")
    items = _trap("items")
    get = _trap("get")
    __eq__ = _trap("__eq__")
    __hash__ = None


class EvilStr(str):
    __eq__ = _trap("__eq__")
    __hash__ = _trap("__hash__")
    __str__ = _trap("__str__")
    __repr__ = _trap("__repr__")
    __format__ = _trap("__format__")


class EvilFloat(float):
    __eq__ = _trap("__eq__")
    __float__ = _trap("__float__")
    __le__ = _trap("__le__")
    __ge__ = _trap("__ge__")
    __repr__ = _trap("__repr__")
    __hash__ = _trap("__hash__")


class EvilList(list):
    __iter__ = _trap("__iter__")
    __len__ = _trap("__len__")
    __getitem__ = _trap("__getitem__")


def _evil_cases():
    def thermal(mutate):
        b = thermal_bundle()
        mutate(b)
        return thermal_art(b)

    def ctrl(mutate):
        b = control_bundle("m2.1")
        mutate(b)
        return control_art(b)

    return [
        ("bundle_dict", lambda: thermal_art(EvilDict(thermal_bundle()))),
        ("zones_dict", lambda: thermal(lambda b: b.update(zones=EvilDict(b["zones"])))),
        ("zone_record", lambda: thermal(lambda b: b["zones"].update({"z-a": EvilDict(b["zones"]["z-a"])}))),
        ("params_dict", lambda: thermal(lambda b: b["zones"]["z-a"].update(params=EvilDict(b["zones"]["z-a"]["params"])))),
        ("version_str", lambda: thermal(lambda b: b.update(version=EvilStr(TV)))),
        ("kind_str", lambda: thermal(lambda b: b.update(kind=EvilStr("thermal")))),
        ("param_float", lambda: thermal(lambda b: b["zones"]["z-a"]["params"].update(a=EvilFloat(0.02)))),
        ("structures_list", lambda: thermal(lambda b: b["spec"].update(structures=EvilList(["1r1c", "2r2c"])))),
        ("controller_dict", lambda: ctrl(lambda b: b["zones"]["z-a"].update(controller=EvilDict(b["zones"]["z-a"]["controller"])))),
        ("lag_dict", lambda: ctrl(lambda b: b["zones"]["z-a"].update(lag=EvilDict(b["zones"]["z-a"]["lag"])))),
        ("power_zones", lambda: ctrl(lambda b: b["power"].update(zones=EvilList(["z-a", "z-b"])))),
        ("power_C", lambda: ctrl(lambda b: b["power"]["fits"]["pooled"].update(C_kwh_per_k=[EvilFloat(1.0)]))),
        ("protocol_str", lambda: ctrl(lambda b: b["spec"].update(protocol=EvilStr("m2.1")))),
    ]


@pytest.mark.parametrize("name,make", _evil_cases(), ids=[c[0] for c in _evil_cases()])
def test_hostile_subclasses_are_refused_without_calling_them(caplog, name, make):
    a = make()
    CALLS.clear()
    ARMED.append(1)
    try:
        refused(caplog, a, "bundle_kind" if name == "kind_str" else "bad_type", snapshot=False)
    finally:
        ARMED.clear()
    assert CALLS == []


def test_hostile_zone_key_is_refused_without_calling_it(caplog):
    bundle = thermal_bundle()
    bundle["zones"] = {EvilStr("z-a"): _thermal_zone()}
    CALLS.clear()
    ARMED.append(1)
    try:
        refused(caplog, thermal_art(bundle), "bad_type", snapshot=False)
    finally:
        ARMED.clear()
    assert CALLS == []


# ---------------------------------------------------------------- immutable view

def _view_reachable(view) -> list:
    out, seen, stack = [], set(), [view]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        out.append(obj)
        if type(obj) in VIEW_TYPES or type(obj) is ApprovedModel:
            stack.extend(getattr(obj, s) for s in type(obj).__slots__)
        elif type(obj) is MappingProxyType:
            for k, v in obj.items():
                stack += [k, v]
            stack.extend(gc.get_referents(obj))            # the dict behind the proxy, too
        elif type(obj) is tuple:
            stack.extend(obj)
    return out


def _bundle_reachable(bundle) -> list:
    out, seen, stack = [], set(), [bundle]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        out.append(obj)
        if type(obj) is dict:
            for k, v in obj.items():
                stack += [k, v]
        elif type(obj) in (list, tuple):
            stack.extend(obj)
    return out


def _views():
    t_bundle, c2, c21s, c21u = (thermal_bundle(), control_bundle("m2"), control_bundle("m2.1", lag="selected"),
                                control_bundle("m2.1", lag="unselected"))
    return [(t_bundle, validate_bundle(thermal_art(t_bundle))),
            (c2, validate_bundle(control_art(c2, "m2"))),
            (c21s, validate_bundle(control_art(c21s))),
            (c21u, validate_bundle(control_art(c21u)))]


@pytest.mark.parametrize("index", range(4), ids=["thermal", "m2", "m2.1_selected", "m2.1_unselected"])
def test_no_mutable_object_is_shared_with_the_bundle(index):
    bundle, view = _views()[index]
    reachable = _view_reachable(view)
    allowed = (*VIEW_TYPES, ApprovedModel, MappingProxyType, tuple, *IMMUTABLE_LEAVES)
    proxied = []
    for obj in reachable:
        if obj is bv._SEAL:
            continue
        if type(obj) is dict:                          # only the private dicts behind the view's proxies
            proxied.append(obj)
            continue
        assert type(obj) in allowed, type(obj)
    assert proxied, "the walk must reach the dicts behind the proxies"
    bundle_ids = {id(o) for o in _bundle_reachable(bundle) if type(o) not in IMMUTABLE_LEAVES}
    shared = [o for o in reachable if id(o) in bundle_ids]
    assert shared == []


def test_lag_diagnostics_are_not_in_the_view():
    bundle, view = _views()[2]
    reachable = _view_reachable(view)
    for zone in bundle["zones"].values():
        for name in ("closed_loop_criterion", "valve_replay_rmse"):
            assert all(o is not zone["lag"][name] and o != zone["lag"][name] for o in reachable
                       if type(o) in (dict, MappingProxyType))
        assert zone["lag"]["rule"] not in [o for o in reachable if type(o) is str]
    assert ValveLag.__slots__ == ("selected", "plausible", "alpha", "valve_time_constant_h", "_seal")


def test_the_view_cannot_be_mutated_through_nested_objects():
    _, view = _views()[2]
    zone = view.zones["z-a"]
    mappings = [view.zones, view.skipped, zone.controller, view.power.fits]
    t_view = validate_bundle(thermal_art())
    mappings.append(t_view.zones["z-a"].params)
    for m in mappings:
        key = next(iter(m))
        with pytest.raises(TypeError):
            m[key] = 0.0
        with pytest.raises(TypeError):
            del m[key]
        for method in ("pop", "clear", "update", "setdefault", "popitem"):
            assert not hasattr(m, method)
        copied = m.copy()                              # a new dict: changing it changes nothing
        copied.clear()
        assert len(m) > 0
    for record, attr in [(view, "zones"), (view, "model"), (zone, "controller"), (zone.lag, "alpha"),
                         (view.power, "structure"), (view.power.fits["split"], "C_kwh_per_k"),
                         (t_view.zones["z-a"], "params"), (view.model, "version")]:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(record, attr, None)
    with pytest.raises(TypeError):
        view.power.fits["split"].C_kwh_per_k[0] = 0.0   # tuples
    with pytest.raises(TypeError):
        view.power.zones[0] = "z-x"


def _snapshot(view) -> str:
    def plain(obj):
        if type(obj) in VIEW_TYPES:
            return {s: plain(getattr(obj, s)) for s in type(obj).__slots__ if s != "_seal"}
        if type(obj) is MappingProxyType:
            return {k: plain(v) for k, v in obj.items()}
        if type(obj) is tuple:
            return [plain(v) for v in obj]
        if type(obj) is ApprovedModel:
            return dataclasses.asdict(obj)
        return obj
    return json.dumps(plain(view), sort_keys=True)


@pytest.mark.parametrize("index", range(4), ids=["thermal", "m2", "m2.1_selected", "m2.1_unselected"])
def test_changing_the_bundle_afterwards_does_not_change_the_view(index):
    bundle, view = _views()[index]
    before = _snapshot(view)
    for zone in bundle["zones"].values():
        for name in ("params", "controller"):
            if name in zone:
                for k in zone[name]:
                    zone[name][k] = 99.0
                zone[name]["extra"] = 1.0
        if "lag" in zone:
            zone["lag"]["alpha"] = 0.9
            zone["lag"]["selected"] = not zone["lag"]["selected"]
            zone["lag"]["closed_loop_criterion"].clear()
            zone["lag"]["valve_replay_rmse"]["x"] = 1.0
        zone["plausibility"]["plausible"] = False
        zone["kind"] = "changed"
    if bundle.get("power"):
        for fit in bundle["power"]["fits"].values():
            fit["C_kwh_per_k"].append(5.0)
            fit["at_zero"].append(9)
        bundle["power"]["zones"].clear()
        bundle["power"]["structure"] = "changed"
    bundle["zones"]["z-new"] = {}
    del bundle["zones"][next(iter(view.zones))]
    bundle["skipped"].clear()
    assert _snapshot(view) == before


def test_views_are_sealed():
    for cls in VIEW_TYPES:
        kwargs = {f.name: None for f in dataclasses.fields(cls) if f.name != "_seal"}
        with pytest.raises(TypeError):
            cls(**kwargs)


# ---------------------------------------------------------------- interface, side effects, isolation

def test_wrong_argument_types_are_caller_errors():
    good = thermal_art()
    for bad in (None, good.bundle, dataclasses.replace(good, model=None),
                dataclasses.replace(good, sha256=None), dataclasses.replace(good, size="1234")):
        with pytest.raises(TypeError):
            validate_bundle(bad)


def test_unknown_manifest_kind_is_refused(caplog):
    a = thermal_art()
    odd = VerifiedArtefact(model=dataclasses.replace(a.model, kind="weather"), sha256=a.sha256, size=a.size,
                           bundle=a.bundle)
    refused(caplog, odd, "bundle_kind")


def test_an_unlisted_reason_is_logged_as_unknown(monkeypatch, caplog):
    def odd(_a):
        raise bv._Invalid("/very/secret/value")
    monkeypatch.setattr(bv, "_thermal", odd)
    with caplog.at_level(logging.WARNING, logger=LOGGER), pytest.raises(ApiError) as exc:
        validate_bundle(thermal_art())
    assert exc.value.detail == DETAIL and "secret" not in str(exc.value)
    assert [r.args for r in caplog.records if r.name == LOGGER] == [("unknown",)]


def test_reason_codes_are_a_fixed_set():
    assert bv.REASONS == frozenset({
        "bad_type", "not_finite", "out_of_bounds", "too_large", "bundle_kind", "bundle_identity",
        "bundle_protocol", "bundle_keys", "research_flag", "zones", "zone", "params", "controller", "lag",
        "power"})


def test_no_file_registry_or_deserialization_access(monkeypatch):
    from bm_common import registry
    import builtins
    import io
    import joblib

    def forbidden(*_a, **_k):
        raise AssertionError("validation must not touch files, the registry or joblib")

    for target, name in [(os, "open"), (builtins, "open"), (io, "open"), (joblib, "load"), (registry, "load"),
                         (registry, "_load"), (registry, "get")]:
        monkeypatch.setattr(target, name, forbidden)
    validate_bundle(thermal_art())
    validate_bundle(control_art())
    validate_bundle(control_art(control_bundle("m2", legacy=True), "m2"))


def test_vocabularies_are_the_producers_constants():
    assert bv.POWER_FITS == {"m2": control.POWER_STRUCTURES, "m2.1": control.POWER_STRUCTURES_M21}
    assert set(bv.POWER_FITS) == set(manifest.SCENARIO_CONTROL_PROTOCOLS)
    assert bv.LAG_PROTOCOLS == ("m2.1",) and "m2.2" not in manifest.SCENARIO_CONTROL_PROTOCOLS
    assert manifest._VERSION["thermal"].pattern == r"rc-[0-9]{14}(-[0-9a-f]{8})?"
    assert bv.MAX_ZONES == 64


def test_production_manifest_is_untouched():
    from tests.test_manifest import PRODUCTION, assert_production_unchanged
    assert manifest.APPROVED_SCENARIO_MODELS is PRODUCTION and type(PRODUCTION) is MappingProxyType
    assert_production_unchanged()


NOT_LOADED = ("bm_common.db", "bm_common.registry", "psycopg", "twin.data", "twin.pairing", "twin.training",
              "twin.control_training", "twin.evaluation", "twin.experiments", "twin.main", "twin.worker")


def test_import_isolation():
    script = ("import json, sys, twin.bundle_validation; "
              "print(json.dumps({'file': twin.bundle_validation.__file__, 'modules': sorted(sys.modules)}))")
    run = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert Path(out["file"]).resolve() == Path(bv.__file__).resolve()
    loaded = set(out["modules"])
    assert not loaded & set(NOT_LOADED), sorted(loaded & set(NOT_LOADED))
    assert {m for m in loaded if m.startswith("twin.")} == {
        "twin.bundle_validation", "twin.control", "twin.manifest", "twin.rc", "twin.verified_loader"}


def test_validation_is_repeatable_and_returns_fresh_views():
    a = control_art()
    first, second = validate_bundle(a), validate_bundle(a)
    assert first == second and first is not second and first.zones is not second.zones
    assert copy.deepcopy(a.bundle) == a.bundle

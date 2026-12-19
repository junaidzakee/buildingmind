"""Execution guard, M2a.4a (milestone 3, stage 2a; research doc 13.13): pure cross-bundle compatibility.

Every view here comes out of validate_bundle (M2a.3), run on synthetic bundles in the training formats
(the builders of tests/test_bundle_validation.py) wrapped in VerifiedArtefact objects built in memory with
synthetic manifest entries. No database, Docker, file, real model id, real artefact or production hash.
m2.2 appears only as a refused pairing protocol; it is never enabled.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import subprocess
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import pytest

from twin import control, manifest
from twin import execution_guard as eg
from twin.bundle_validation import ControlView, ThermalView, validate_bundle
from twin.execution_guard import CompatiblePairing, GuardRefused, PairingSnapshot, _compatible
from tests.test_bundle_validation import (BUILDING, CV, THERMAL_ID, TV, _params, _thermal_zone, art,
                                          control_bundle, thermal_bundle)

CONTROL_ID = "2222bbbb-3333-4444-8555-6666ccccdddd"      # synthetic uuids
PAIRING_ID = "3333cccc-4444-4555-9666-7777ddddeeee"
OTHER_ID = "9999eeee-8888-4777-a666-5555dddd4444"
PROTOCOLS = [("m2", True), ("m2", False), ("m2.1", False)]
PROTOCOL_IDS = ["m2_legacy", "m2", "m2.1"]


# ---------------------------------------------------------------- a coherent synthetic pairing

def thermal_raw() -> dict:
    """z-a mixed (controlled), z-b heating (controlled), z-c no valve (skipped by the controller); z-s
    skipped by the thermal model itself."""
    return thermal_bundle({"z-a": _thermal_zone("mixed", "1r1c"), "z-b": _thermal_zone("heating", "2r2c"),
                           "z-c": _thermal_zone(None, "1r1c")})


def control_raw(protocol: str = "m2.1", legacy: bool = False, power: bool = True) -> dict:
    """A control bundle as control_training.train would write it for thermal_raw(): kind and
    thermal_structure copied from the thermal zone, switch-over from control.switch_over."""
    bundle = control_bundle(protocol, legacy=legacy, power=power)
    for z, structure, kind in (("z-a", "1r1c", "mixed"), ("z-b", "2r2c", "heating")):
        zone = bundle["zones"][z]
        zone["kind"], zone["thermal_structure"] = kind, structure
        zone["switch_over_trm_degc"] = control.switch_over(kind, _params(structure, kind))
    return bundle


def thermal_view(raw: dict | None = None, protocol: str | None = None, **over) -> ThermalView:
    return validate_bundle(art(thermal_raw() if raw is None else raw, "thermal", protocol,
                               **{"model_id": THERMAL_ID, **over}))


def control_view(protocol: str = "m2.1", raw: dict | None = None, *, legacy: bool = False, **over) -> ControlView:
    bundle = control_raw(protocol, legacy) if raw is None else raw
    return validate_bundle(art(bundle, "control", protocol, **{"model_id": CONTROL_ID, **over}))


def snapshot(protocol: str = "m2.1", **over) -> PairingSnapshot:
    values = {"pairing_id": PAIRING_ID, "building_id": BUILDING, "thermal_model_id": THERMAL_ID,
              "control_model_id": CONTROL_ID, "protocol": protocol}
    return PairingSnapshot(**{**values, **over})


def tree(x):
    """A plain, comparable copy of a snapshot, view or nested value (frozen dataclasses with slots)."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return (type(x).__name__, {f.name: tree(getattr(x, f.name)) for f in dataclasses.fields(x)
                                   if f.name != "_seal"})
    if isinstance(x, Mapping):
        return {k: tree(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(tree(v) for v in x)
    return x


SECRETS = (THERMAL_ID, CONTROL_ID, PAIRING_ID, OTHER_ID, BUILDING, TV, CV, "z-a", "z-b", "z-c", "z-s",
           "b-other", "rc-2026", "pi-2026")


def refused(snap: PairingSnapshot, tv: ThermalView, cv: ControlView, reason: str) -> GuardRefused:
    """_compatible refuses with GuardRefused carrying exactly the reason code, nothing sensitive, no
    chained exception, and leaves every input unchanged."""
    assert reason in eg.REASONS
    before = (tree(snap), tree(tv), tree(cv))
    with pytest.raises(GuardRefused) as exc:
        _compatible(snap, tv, cv)
    err = exc.value
    assert type(err) is GuardRefused and err.reason == reason and err.args == (reason,) and str(err) == reason
    assert err.__cause__ is None and err.__context__ is None and not err.__suppress_context__
    text = f"{err!r} {err} {err.args} {vars(err) if hasattr(err, '__dict__') else ''}"
    for secret in SECRETS:
        assert secret not in text, secret
    assert (tree(snap), tree(tv), tree(cv)) == before
    return err


def accepted(snap: PairingSnapshot, tv: ThermalView, cv: ControlView) -> CompatiblePairing:
    before = (tree(snap), tree(tv), tree(cv))
    result = _compatible(snap, tv, cv)
    assert type(result) is CompatiblePairing
    assert result.snapshot is snap and result.thermal is tv and result.control is cv
    assert (tree(snap), tree(tv), tree(cv)) == before
    return result


# ---------------------------------------------------------------- valid pairings

@pytest.mark.parametrize("protocol,legacy", PROTOCOLS, ids=PROTOCOL_IDS)
@pytest.mark.parametrize("power", [True, False], ids=["power", "no_power"])
def test_compatible_m2_and_m21_pairings_are_accepted(protocol, legacy, power):
    tv = thermal_view()
    cv = control_view(protocol, control_raw(protocol, legacy, power), legacy=legacy)
    result = accepted(snapshot(protocol), tv, cv)
    assert result.control.protocol == protocol and (cv.power is None) == (not power)


def test_the_fixture_pairing_follows_the_training_rules():
    """Guards the fixture itself: z-a mixed with a switch-over, z-b heating without, z-c without a valve."""
    tv, cv = thermal_view(), control_view()
    assert tv.zones["z-a"].kind == "mixed" and cv.zones["z-a"].switch_over_trm_degc is not None
    assert tv.zones["z-b"].kind == "heating" and cv.zones["z-b"].switch_over_trm_degc is None
    assert tv.zones["z-c"].kind is None and dict(cv.skipped) == {"z-c": "no valve"}
    assert dict(tv.skipped) == {"z-s": "only 3 complete 24-h training runs (need 20)"}
    assert cv.power is not None and cv.power.zones == ("z-a", "z-b")


def test_a_thermal_zone_skipped_by_the_thermal_model_is_not_part_of_the_pairing():
    """Training iterates the thermal model's zones only, so its own skipped zones never reach the control
    model: z-s stays out of both control maps."""
    cv = control_view()
    assert "z-s" not in cv.zones and "z-s" not in cv.skipped
    accepted(snapshot(), thermal_view(), cv)


def test_an_implausible_thermal_zone_skipped_by_the_controller_is_accepted():
    raw = thermal_raw()
    raw["zones"]["z-d"] = _thermal_zone("mixed", "1r1c")
    raw["zones"]["z-d"]["plausibility"]["plausible"] = False
    craw = control_raw()
    craw["skipped"]["z-d"] = "frozen thermal model is physically implausible"
    accepted(snapshot(), thermal_view(raw), control_view(raw=craw))


@pytest.mark.parametrize("protocol,legacy", PROTOCOLS, ids=PROTOCOL_IDS)
def test_requested_thermal_id_spellings_validated_by_m2a3_still_pair(protocol, legacy):
    """The L2 check (M2a.3) ties spec.thermal_model_id to the bundle-level id; the pairing uses the latter."""
    raw = control_raw(protocol, legacy)
    raw["spec"]["thermal_model_id"] = THERMAL_ID.upper()
    accepted(snapshot(protocol), thermal_view(), control_view(protocol, raw, legacy=legacy))


# ---------------------------------------------------------------- C1: pairing and model identity

def test_pairing_thermal_model_id_mismatch_is_refused():
    refused(snapshot(thermal_model_id=OTHER_ID), thermal_view(), control_view(), "model_identity")


def test_pairing_control_model_id_mismatch_is_refused():
    refused(snapshot(control_model_id=OTHER_ID), thermal_view(), control_view(), "model_identity")


def test_pairing_with_its_model_ids_swapped_is_refused():
    refused(snapshot(thermal_model_id=CONTROL_ID, control_model_id=THERMAL_ID), thermal_view(), control_view(),
            "model_identity")


def test_one_model_id_for_both_models_is_refused():
    cv = control_view(model_id=THERMAL_ID)
    refused(snapshot(control_model_id=THERMAL_ID), thermal_view(), cv, "model_identity")


@pytest.mark.parametrize("field,value", [
    ("module", "forecasting"),
    ("artefact_sha256", "A" * 64),
    ("artefact_sha256", "0" * 63),
    ("model_id", THERMAL_ID.upper()),
], ids=["module", "sha_upper", "sha_short", "id_upper"])
@pytest.mark.parametrize("which", ["thermal", "control"])
def test_a_malformed_manifest_entry_in_a_view_is_refused(field, value, which):
    """validate_bundle checks the entry's kind, building, version and protocol against the bundle; the
    guard re-checks the whole entry's format (manifest.validate_entry)."""
    tv = thermal_view(**({field: value} if which == "thermal" else {}))
    cv = control_view(**({field: value} if which == "control" else {}))
    snap = snapshot(thermal_model_id=tv.model.model_id if field != "model_id" else THERMAL_ID,
                    control_model_id=cv.model.model_id if field != "model_id" else CONTROL_ID)
    refused(snap, tv, cv, "model_identity")


# ---------------------------------------------------------------- C2, C3: thermal identity and version

def test_control_fitted_on_another_thermal_model_is_refused():
    raw = control_raw()
    raw["thermal_model_id"] = OTHER_ID
    refused(snapshot(), thermal_view(), control_view(raw=raw), "thermal_identity")


def test_control_fitted_on_another_thermal_model_named_by_the_pairing_is_refused():
    """The pairing and the control bundle agree on a thermal model, but it is not the thermal view's."""
    raw = control_raw()
    raw["thermal_model_id"] = OTHER_ID
    refused(snapshot(thermal_model_id=OTHER_ID), thermal_view(), control_view(raw=raw), "model_identity")


@pytest.mark.parametrize("version", ["rc-20260101000000-0123abce", "rc-20260101000001-0123abcd"])
def test_thermal_version_mismatch_is_refused(version):
    raw = control_raw()
    raw["thermal_version"] = version
    refused(snapshot(), thermal_view(), control_view(raw=raw), "thermal_version")


def test_thermal_view_of_another_version_is_refused():
    raw = thermal_raw()
    raw["version"] = "rc-20260202000000-89abcdef"
    tv = thermal_view(raw, version="rc-20260202000000-89abcdef")
    refused(snapshot(), tv, control_view(), "thermal_version")


# ---------------------------------------------------------------- C4: building

def test_pairing_building_mismatch_is_refused():
    refused(snapshot(building_id="b-other"), thermal_view(), control_view(), "building")


def test_control_model_of_another_building_is_refused():
    raw = control_raw()
    raw["building_id"] = raw["spec"]["building_id"] = "b-other"
    refused(snapshot(), thermal_view(), control_view(raw=raw, building_id="b-other"), "building")


def test_thermal_model_of_another_building_is_refused():
    raw = thermal_raw()
    raw["building_id"] = raw["spec"]["building_id"] = "b-other"
    refused(snapshot(), thermal_view(raw, building_id="b-other"), control_view(), "building")


def test_excluded_building_is_refused():
    """b-robod cannot carry a valid manifest entry, so the entry check refuses it first."""
    assert "b-robod" in manifest.SCENARIO_EXCLUDED_BUILDINGS
    t, c = thermal_raw(), control_raw()
    for raw in (t, c):
        raw["building_id"] = raw["spec"]["building_id"] = "b-robod"
    refused(snapshot(building_id="b-robod"), thermal_view(t, building_id="b-robod"),
            control_view(raw=c, building_id="b-robod"), "model_identity")


# ---------------------------------------------------------------- C5: protocol

def test_m22_pairing_protocol_is_refused():
    assert "m2.2" not in manifest.SCENARIO_CONTROL_PROTOCOLS
    for protocol in manifest.SCENARIO_CONTROL_PROTOCOLS:
        refused(snapshot("m2.2"), thermal_view(), control_view(protocol), "protocol")


@pytest.mark.parametrize("pairing,view", [("m2", "m2.1"), ("m2.1", "m2")])
def test_pairing_protocol_mismatch_is_refused(pairing, view):
    refused(snapshot(pairing), thermal_view(), control_view(view), "protocol")


@pytest.mark.parametrize("protocol", ["m3", "M2.1", "m2.1 ", "m2.10", "m2,m2.1"])
def test_unsupported_pairing_protocol_is_refused(protocol):
    refused(snapshot(protocol), thermal_view(), control_view(), "protocol")


@pytest.mark.parametrize("protocol", ["", None])
def test_missing_pairing_protocol_is_refused(protocol):
    refused(snapshot(protocol), thermal_view(), control_view(), "bad_snapshot")


def test_thermal_entry_with_a_protocol_is_refused():
    """A thermal entry with a protocol is malformed (manifest.validate_entry)."""
    refused(snapshot(), thermal_view(protocol="m2.1"), control_view(), "model_identity")


def test_the_allowlist_is_the_independent_manifest_constant():
    from twin import pairing                                         # comparison only; the guard never imports it
    assert manifest.SCENARIO_CONTROL_PROTOCOLS == ("m2", "m2.1") == pairing.APPROVED_CONTROL_PROTOCOLS


# ---------------------------------------------------------------- C6: zone sets

def test_control_zone_missing_from_the_thermal_model_is_refused():
    raw = thermal_raw()
    del raw["zones"]["z-b"]
    refused(snapshot(), thermal_view(raw), control_view(), "zones")


def test_thermal_zone_missing_from_the_control_model_is_refused():
    raw = thermal_raw()
    raw["zones"]["z-d"] = _thermal_zone("heating", "1r1c")
    refused(snapshot(), thermal_view(raw), control_view(), "zones")


def test_extra_control_zone_is_refused():
    raw = control_raw()
    raw["zones"]["z-x"] = copy.deepcopy(raw["zones"]["z-a"])
    refused(snapshot(), thermal_view(), control_view(raw=raw), "zones")


def test_missing_skipped_zone_is_refused():
    raw = control_raw()
    del raw["skipped"]["z-c"]
    refused(snapshot(), thermal_view(), control_view(raw=raw), "zones")


@pytest.mark.parametrize("zone", ["z-s", "z-q"], ids=["thermal_skipped", "unknown"])
def test_extra_skipped_zone_is_refused(zone):
    raw = control_raw()
    raw["skipped"][zone] = "no data"
    refused(snapshot(), thermal_view(), control_view(raw=raw), "zones")


# ---------------------------------------------------------------- C7: per-zone structure

def test_zone_kind_mismatch_is_refused():
    raw = thermal_raw()
    raw["zones"]["z-b"] = _thermal_zone("cooling", "2r2c")
    refused(snapshot(), thermal_view(raw), control_view(), "zone_kind")


def test_control_zone_for_a_thermal_zone_without_a_valve_is_refused():
    raw = control_raw()
    raw["zones"]["z-c"] = copy.deepcopy(raw["zones"]["z-a"])
    raw["zones"]["z-c"]["thermal_structure"] = "1r1c"
    del raw["skipped"]["z-c"]
    refused(snapshot(), thermal_view(), control_view(raw=raw), "zone_kind")


def test_thermal_structure_mismatch_is_refused():
    raw = control_raw()
    raw["zones"]["z-b"]["thermal_structure"] = "1r1c"
    refused(snapshot(), thermal_view(), control_view(raw=raw), "thermal_structure")


def test_controller_on_an_implausible_thermal_zone_is_refused():
    raw = thermal_raw()
    raw["zones"]["z-a"]["plausibility"]["plausible"] = False
    refused(snapshot(), thermal_view(raw), control_view(), "plausibility")


def test_an_implausible_controller_is_not_a_compatibility_failure():
    """The controller's own plausibility decides scenario scope (pairing.compose_scope), not pairing."""
    raw = control_raw()
    raw["zones"]["z-a"]["plausibility"]["plausible"] = False
    accepted(snapshot(), thermal_view(), control_view(raw=raw))


# ---------------------------------------------------------------- C8: switch-over and power zones

@pytest.mark.parametrize("zone,value", [
    ("z-a", None),                                   # mixed thermal zone with d < 0 has a switch-over
    ("z-a", 16.0),
    ("z-a", "next"),                                 # the next float above the expected value
    ("z-b", 15.0),                                   # heating zones have none
], ids=["missing", "different", "one_ulp", "unexpected"])
def test_switch_over_mismatch_is_refused(zone, value):
    raw = control_raw()
    if value == "next":
        import math
        value = math.nextafter(raw["zones"][zone]["switch_over_trm_degc"], math.inf)
    raw["zones"][zone]["switch_over_trm_degc"] = value
    refused(snapshot(), thermal_view(), control_view(raw=raw), "switch_over")


def test_mixed_zone_without_a_negative_d_has_no_switch_over():
    """control.switch_over is None unless kind is mixed and d < 0: a mixed zone with d == 0 pairs with None."""
    raw = thermal_raw()
    raw["zones"]["z-a"]["params"]["d"] = 0.0
    craw = control_raw()
    craw["zones"]["z-a"]["switch_over_trm_degc"] = None
    accepted(snapshot(), thermal_view(raw), control_view(raw=craw))
    craw["zones"]["z-a"]["switch_over_trm_degc"] = 15.0
    refused(snapshot(), thermal_view(raw), control_view(raw=craw), "switch_over")


@pytest.mark.parametrize("protocol", ["m2", "m2.1"])
def test_power_zone_without_a_valve_is_refused(protocol):
    raw = control_raw(protocol)
    raw["power"]["zones"] = ["z-a", "z-c"]                 # z-c: a thermal zone without a valve (skipped)
    refused(snapshot(protocol), thermal_view(), control_view(protocol, raw), "power")


def test_power_zone_absent_from_the_thermal_model_is_refused():
    """M2a.3 already keeps power zones inside the control model's zones and skipped zones, so a power zone
    outside the thermal model needs an extra skipped zone, which the zone-set check refuses first."""
    raw = control_raw()
    raw["skipped"]["z-q"] = "no data"
    raw["power"]["zones"] = ["z-a", "z-q"]
    refused(snapshot(), thermal_view(), control_view(raw=raw), "zones")


def test_power_zone_on_a_valve_zone_skipped_by_the_controller_is_accepted():
    """fit_power uses every thermal zone with a valve and data, also zones without a controller."""
    raw = thermal_raw()
    raw["zones"]["z-d"] = _thermal_zone("heating", "1r1c")
    craw = control_raw("m2.1")
    craw["skipped"]["z-d"] = "no setpoint"
    craw["power"]["zones"] = ["z-a", "z-d"]
    accepted(snapshot(), thermal_view(raw), control_view(raw=craw))


# ---------------------------------------------------------------- malformed snapshots and arguments

class _IdStr(str):
    """A str subclass: refused by exact type, before any comparison could call it."""


@pytest.mark.parametrize("field", ["pairing_id", "building_id", "thermal_model_id", "control_model_id", "protocol"])
@pytest.mark.parametrize("value", [None, 7, b"x", "id_str"], ids=["none", "int", "bytes", "str_subclass"])
def test_snapshot_fields_must_be_exact_str(field, value):
    if value == "id_str":
        value = _IdStr(getattr(snapshot(), field))
    refused(snapshot(**{field: value}), thermal_view(), control_view(), "bad_snapshot")


@pytest.mark.parametrize("field", ["pairing_id", "thermal_model_id", "control_model_id"])
@pytest.mark.parametrize("value", ["", "not-a-uuid", "upper", "braces", "no_hyphens"])
def test_snapshot_ids_must_be_canonical_uuids(field, value):
    good = getattr(snapshot(), field)
    value = {"upper": good.upper(), "braces": "{" + good + "}", "no_hyphens": good.replace("-", "")}.get(value, value)
    refused(snapshot(**{field: value}), thermal_view(), control_view(), "bad_snapshot")


def test_empty_snapshot_building_is_refused():
    refused(snapshot(building_id=""), thermal_view(), control_view(), "bad_snapshot")


def test_wrong_argument_types_are_caller_errors():
    tv, cv, snap = thermal_view(), control_view(), snapshot()
    for args in [(dataclasses.asdict(snap), tv, cv), (snap, cv, tv), (snap, tv, tv), (snap, cv, cv),
                 (snap, None, cv), (snap, tv, {"zones": {}})]:
        with pytest.raises(TypeError):
            _compatible(*args)


def test_compatible_pairing_is_sealed():
    tv, cv, snap = thermal_view(), control_view(), snapshot()
    with pytest.raises(TypeError):
        CompatiblePairing(snapshot=snap, thermal=tv, control=cv)
    with pytest.raises(TypeError):
        CompatiblePairing(snap, tv, cv, object())
    result = accepted(snap, tv, cv)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.thermal = tv                                             # type: ignore[misc]


def test_snapshot_is_frozen():
    snap = snapshot()
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.protocol = "m2"                                            # type: ignore[misc]


# ---------------------------------------------------------------- purity, determinism, no leaks

def test_inputs_are_unchanged_and_shared_after_success_and_failure():
    tv, cv, snap = thermal_view(), control_view(), snapshot()
    ids = (id(tv.zones), id(cv.zones), id(cv.skipped), id(cv.power))
    accepted(snap, tv, cv)
    refused(snapshot("m2"), tv, cv, "protocol")
    refused(snapshot(building_id="b-other"), tv, cv, "building")
    assert (id(tv.zones), id(cv.zones), id(cv.skipped), id(cv.power)) == ids
    assert type(tv.zones) is MappingProxyType and type(cv.zones) is MappingProxyType


def test_identical_inputs_give_identical_outcomes():
    tv, cv, snap = thermal_view(), control_view(), snapshot()
    first, second = _compatible(snap, tv, cv), _compatible(snap, tv, cv)
    assert first == second and tree(first) == tree(second)
    again = _compatible(snapshot(), thermal_view(), control_view())     # equal, freshly built inputs
    assert tree(again) == tree(first)
    reasons = set()
    for _ in range(3):
        with pytest.raises(GuardRefused) as exc:
            _compatible(snapshot("m2"), tv, cv)
        reasons.add(exc.value.reason)
    assert reasons == {"protocol"}


def test_no_database_file_network_manifest_or_loader_access(monkeypatch, caplog):
    import builtins
    import io
    import os
    import socket
    from bm_common import db, registry
    from twin import bundle_validation, verified_loader

    tv, cv, snap = thermal_view(), control_view(), snapshot()             # built before the traps

    def forbidden(*_a, **_k):
        raise AssertionError("the compatibility check must touch nothing outside its arguments")

    for target, name in [(os, "open"), (builtins, "open"), (io, "open"), (socket, "socket"), (db, "connect"),
                         (registry, "get"), (registry, "load"), (registry, "_load"), (manifest, "approved"),
                         (verified_loader, "load_verified"), (bundle_validation, "validate_bundle"),
                         (eg.manifest, "approved")]:
        monkeypatch.setattr(target, name, forbidden)
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", None)      # never read
    caplog.clear()
    accepted(snap, tv, cv)
    refused(snapshot("m2"), tv, cv, "protocol")
    assert not caplog.records                                          # logging is M2a.4b's job


def test_reason_codes_are_a_fixed_set():
    assert eg.REASONS == frozenset({"bad_snapshot", "model_identity", "thermal_identity", "thermal_version",
                                    "building", "protocol", "zones", "zone_kind", "thermal_structure",
                                    "plausibility", "switch_over", "power"})


def test_guard_refused_is_not_an_api_error():
    from bm_common.problems import ApiError
    assert not issubclass(GuardRefused, ApiError)
    assert not hasattr(eg, "run_guarded")                              # M2a.4b, not implemented


def test_production_manifest_is_still_empty():
    assert len(manifest.APPROVED_SCENARIO_MODELS) == 0 and type(manifest.APPROVED_SCENARIO_MODELS) is MappingProxyType


NOT_LOADED = ("bm_common.db", "bm_common.registry", "psycopg", "twin.data", "twin.pairing", "twin.training",
              "twin.control_training", "twin.evaluation", "twin.experiments", "twin.main", "twin.worker")


def test_import_isolation():
    script = ("import json, sys, twin.execution_guard; "
              "print(json.dumps({'file': twin.execution_guard.__file__, 'modules': sorted(sys.modules)}))")
    run = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert Path(out["file"]).resolve() == Path(eg.__file__).resolve()
    loaded = set(out["modules"])
    assert not loaded & set(NOT_LOADED), sorted(loaded & set(NOT_LOADED))
    assert {m for m in loaded if m.startswith("twin.")} == {
        "twin.bundle_validation", "twin.control", "twin.execution_guard", "twin.manifest", "twin.rc",
        "twin.verified_loader"}


def test_uuid_fixtures_are_synthetic_and_distinct():
    ids = {THERMAL_ID, CONTROL_ID, PAIRING_ID, OTHER_ID}
    assert len(ids) == 4 and all(str(uuid.UUID(i)) == i for i in ids)

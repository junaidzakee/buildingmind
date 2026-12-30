"""Execution guard (milestone 3, stage 2a; research doc 13.13): M2a.4a pure cross-bundle compatibility, and
M2a.4b run_guarded against an in-memory fake connection (its real-database behaviour, locks included, is
tested in tests/test_execution_guard_db.py).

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
    assert callable(eg.run_guarded)                                    # M2a.4b: GuardRefused never leaves it


def test_production_manifest_is_untouched():
    from tests.test_manifest import PRODUCTION, assert_production_unchanged
    assert manifest.APPROVED_SCENARIO_MODELS is PRODUCTION and type(PRODUCTION) is MappingProxyType
    assert_production_unchanged()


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


# ================================================================ M2a.4b: run_guarded (fake connection)
#
# The database is replaced by FakeDb: db.connect yields a FakeConn that answers the guard's four SELECTs from
# synthetic rows and records every statement, rollback, commit and close. load_verified is replaced by an
# in-memory loader over the synthetic bundles (test-only VerifiedArtefact objects; the production path uses
# the real loader, exercised in test_execution_guard_db.py). Nothing here touches a file or a database.

import builtins                                                           # noqa: E402
import io                                                                 # noqa: E402
import logging                                                            # noqa: E402
import os                                                                 # noqa: E402
from contextlib import contextmanager                                     # noqa: E402
from datetime import datetime, timezone                                   # noqa: E402

import psycopg                                                            # noqa: E402

from bm_common import db, registry                                        # noqa: E402
from bm_common.problems import ApiError                                   # noqa: E402
from twin import verified_loader                                          # noqa: E402
from twin.execution_guard import run_guarded                              # noqa: E402
from twin.manifest import ApprovedModel                                   # noqa: E402
from twin.verified_loader import VerifiedArtefact                         # noqa: E402

T_SHA, C_SHA = "a" * 64, "b" * 64                                        # synthetic digests
SCORED = "2026-01-02T03:04:05+00:00"
ACTIVATED = datetime(2026, 1, 3, tzinfo=timezone.utc)
GUARD_SECRETS = (*SECRETS, T_SHA, C_SHA, SCORED, "model.joblib", "twin.model_pairing", "ml.model", "SELECT")
ROW_SECRETS = ("twin.twin_model", "FOR SHARE", "SET LOCAL")


def t_entry(**over) -> ApprovedModel:
    values = {"model_id": THERMAL_ID, "module": "digital-twin", "kind": "thermal", "building_id": BUILDING,
              "version": TV, "protocol": None, "artefact_sha256": T_SHA}
    return ApprovedModel(**{**values, **over})


def c_entry(protocol: str = "m2.1", **over) -> ApprovedModel:
    values = {"model_id": CONTROL_ID, "module": "digital-twin", "kind": "control", "building_id": BUILDING,
              "version": CV, "protocol": protocol, "artefact_sha256": C_SHA}
    return ApprovedModel(**{**values, **over})


def rows(protocol: str = "m2.1") -> dict:
    return {
        "pairing": {PAIRING_ID: {"pairing_id": PAIRING_ID, "building_id": BUILDING, "thermal_model_id": THERMAL_ID,
                                 "control_model_id": CONTROL_ID, "status": "ACTIVE", "protocol": protocol,
                                 "activated_at": ACTIVATED}},
        "model": {THERMAL_ID: {"model_id": THERMAL_ID, "module": "digital-twin", "building_id": BUILDING, "version": TV,
                               "status": "READY", "artefact_sha256": T_SHA, "kind": "thermal", "test_scored_at": SCORED,
                               "protocol": None, "thermal_model_id": None},
                  CONTROL_ID: {"model_id": CONTROL_ID, "module": "digital-twin", "building_id": BUILDING, "version": CV,
                               "status": "READY", "artefact_sha256": C_SHA, "kind": "control",
                               "test_scored_at": SCORED, "protocol": protocol, "thermal_model_id": THERMAL_ID}},
        "twin": {THERMAL_ID: {"model_id": THERMAL_ID, "building_id": BUILDING, "version": TV}},
    }


class FakeCursor:
    def __init__(self, row):
        self.row = row

    def fetchone(self):
        return self.row


class FakeConn:
    def __init__(self, fake: "FakeDb", number: int):
        self.fake, self.number, self.closed = fake, number, False

    def _log(self, *event):
        self.fake.events.append((self.number, *event))

    def execute(self, sql, params=None):
        assert not self.closed
        self._log("execute", " ".join(sql.split()), params)
        for needle, error in self.fake.fail:
            if needle in sql:
                raise error
        if sql.startswith("SET"):
            return FakeCursor(None)
        table = "pairing" if "twin.model_pairing" in sql else "twin" if "twin.twin_model" in sql else "model"
        row = self.fake.rows[table].get(params[0])
        return FakeCursor(None if row is None else dict(row))

    def rollback(self):
        self._log("rollback")
        if self.fake.rollback_error is not None:
            raise self.fake.rollback_error

    def commit(self):
        self._log("commit")

    def close(self):
        self._log("close")
        self.closed = True


class FakeDb:
    def __init__(self, protocol: str = "m2.1"):
        self.rows = rows(protocol)
        self.events: list[tuple] = []
        self.fail: list[tuple[str, BaseException]] = []
        self.conns: list[FakeConn] = []
        self.rollback_error = None
        self.connect_error = None

    @contextmanager
    def connect(self, settings=None, autocommit=False):
        if self.connect_error is not None:
            raise self.connect_error
        conn = FakeConn(self, len(self.conns))
        self.conns.append(conn)
        self.events.append((conn.number, "open"))
        try:
            yield conn
        except BaseException:                                        # psycopg: roll back unless closed
            if not conn.closed:
                conn.rollback()
                conn.close()
            raise
        if not conn.closed:                                          # psycopg: commit on a clean exit
            conn.commit()
            conn.close()

    def statements(self, number: int) -> list[str]:
        return [e[2] for e in self.events if e[0] == number and e[1] == "execute"]

    def calls(self, number: int) -> list[str]:
        return [e[1] for e in self.events if e[0] == number and e[1] in ("rollback", "commit", "close")]


@pytest.fixture()
def guard(monkeypatch, caplog):
    """Fake database, synthetic manifest (m2.1 control) and in-memory loader. Returns the FakeDb, whose
    `bundles`, `loads` and `before_load` attributes the tests adjust."""
    caplog.set_level(logging.WARNING, logger=eg.__name__)
    fake = FakeDb()
    fake.caplog = caplog
    fake.bundles = {THERMAL_ID: thermal_raw(), CONTROL_ID: control_raw("m2.1")}
    fake.loads = []
    fake.before_load = None
    monkeypatch.setattr(db, "connect", fake.connect)
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS",
                        MappingProxyType({THERMAL_ID: t_entry(), CONTROL_ID: c_entry()}))

    def load(model_id):
        fake.loads.append((model_id, [c.closed for c in fake.conns]))
        if fake.before_load is not None:
            fake.before_load(model_id)
        entry = manifest.approved(model_id)
        return VerifiedArtefact(model=entry, sha256=entry.artefact_sha256, size=1,
                                bundle=copy.deepcopy(fake.bundles[model_id]))

    monkeypatch.setattr(verified_loader, "load_verified", load)
    return fake


def use_protocol(fake: FakeDb, monkeypatch, protocol: str, legacy: bool = False) -> None:
    fake.rows = rows(protocol)
    if legacy:
        fake.rows["model"][CONTROL_ID]["protocol"] = None               # milestone 2: no protocol recorded
    fake.bundles[CONTROL_ID] = control_raw(protocol, legacy)
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS",
                        MappingProxyType({THERMAL_ID: t_entry(), CONTROL_ID: c_entry(protocol)}))


class Called:
    def __init__(self, result="result", error=None):
        self.result, self.error, self.calls = result, error, []

    def __call__(self, compatible):
        self.calls.append(compatible)
        if self.error is not None:
            raise self.error
        return self.result


def guard_refused(fake: FakeDb, fn: Called, reason: str, pairing: str = PAIRING_ID) -> ApiError:
    """run_guarded refuses with exactly the generic error for reason (MODEL_NOT_READY, or
    DEPENDENCY_UNAVAILABLE for database reasons), logs only that fixed code, never calls fn, and leaves
    every connection rolled back and closed, never committed."""
    assert reason in eg.GUARD_REASONS
    code = "DEPENDENCY_UNAVAILABLE" if reason in eg._DB_REASONS else "MODEL_NOT_READY"
    fake.caplog.clear()
    with pytest.raises(ApiError) as exc:
        run_guarded(pairing, fn)
    err = exc.value
    detail = eg.GUARD_DETAIL if code == "MODEL_NOT_READY" else eg.DB_DETAIL
    assert type(err) is ApiError and (err.code, err.detail, err.errors, err.extra) == (code, detail, [], {})
    assert err.args == (detail,) and err.__cause__ is None and err.__context__ is None
    text = f"{err!r} {err} {vars(err)}"
    for secret in (*GUARD_SECRETS, *ROW_SECRETS):
        assert secret not in text, secret
    assert fn.calls == []
    assert_cleaned(fake)
    messages = [r.getMessage() for r in fake.caplog.records if r.name == eg.__name__]
    assert messages[-1] == f"execution guard refused: {reason}", messages
    for message in messages:
        for secret in (*GUARD_SECRETS, *ROW_SECRETS):
            assert secret not in message, secret
    return err


def assert_cleaned(fake: FakeDb) -> None:
    for conn in fake.conns:
        assert conn.closed
        calls = fake.calls(conn.number)
        assert "commit" not in calls and calls[-1] == "close" and "rollback" in calls, calls


# ---------------------------------------------------------------- success

@pytest.mark.parametrize("protocol,legacy", PROTOCOLS, ids=PROTOCOL_IDS)
def test_run_guarded_calls_fn_with_the_compatible_pairing_and_returns_its_result(guard, monkeypatch, protocol, legacy):
    use_protocol(guard, monkeypatch, protocol, legacy)
    marker = object()
    fn = Called(marker)
    assert run_guarded(PAIRING_ID, fn) is marker
    assert len(fn.calls) == 1
    pair = fn.calls[0]
    assert type(pair) is CompatiblePairing and type(pair.thermal) is ThermalView and type(pair.control) is ControlView
    assert pair.snapshot == snapshot(protocol)
    assert pair.thermal.model == t_entry() and pair.control.model == c_entry(protocol)
    assert_cleaned(guard)
    assert len(guard.conns) == 2


def test_the_preflight_reads_without_locks_and_the_recheck_locks_in_the_fixed_order(guard):
    run_guarded(PAIRING_ID, Called())
    pre, locked = guard.statements(0), guard.statements(1)
    assert pre[0] == "SET TRANSACTION READ ONLY" and not any("FOR SHARE" in s for s in pre)
    assert locked[0] == "SET LOCAL lock_timeout = '3s'"
    order = [(s.split(" FROM ")[1].split()[0], s.endswith("FOR SHARE")) for s in locked[1:]]
    assert order == [("twin.model_pairing", True), ("ml.model", True), ("twin.twin_model", True), ("ml.model", True)]
    params = [e[3] for e in guard.events if e[0] == 1 and e[1] == "execute"][1:]
    assert params == [(PAIRING_ID,), (THERMAL_ID,), (THERMAL_ID,), (CONTROL_ID,)]
    assert [s.split(" FROM ")[1].split()[0] for s in pre[1:]] == ["twin.model_pairing", "ml.model", "twin.twin_model",
                                                                    "ml.model"]


def test_no_connection_is_open_while_artefacts_load(guard):
    run_guarded(PAIRING_ID, Called())
    assert [m for m, _ in guard.loads] == [THERMAL_ID, CONTROL_ID]
    assert all(closed == [True] for _, closed in guard.loads)             # only the preflight connection, closed


def test_fn_runs_inside_the_open_locked_transaction(guard):
    seen = []

    def fn(pair):
        conn = guard.conns[1]
        seen.append((conn.closed, guard.calls(1), guard.statements(1)[-1].endswith("FOR SHARE")))
        return "ok"

    assert run_guarded(PAIRING_ID, fn) == "ok"
    assert seen == [(False, [], True)]                                     # not yet rolled back or closed
    assert guard.calls(1) == ["rollback", "rollback", "close"]              # checked rollback, then cleanup


def test_callback_exception_propagates_unchanged_after_rollback(guard):
    boom = RuntimeError("callback failure")
    fn = Called(error=boom)
    with pytest.raises(RuntimeError) as exc:
        run_guarded(PAIRING_ID, fn)
    assert exc.value is boom and len(fn.calls) == 1
    assert_cleaned(guard)


@pytest.mark.parametrize("error", [psycopg.OperationalError("callback db"), ApiError("CONFLICT", "callback"),
                                   KeyboardInterrupt()], ids=["psycopg", "api_error", "interrupt"])
def test_callback_errors_are_never_converted(guard, error):
    with pytest.raises(type(error)) as exc:
        run_guarded(PAIRING_ID, Called(error=error))
    assert exc.value is error
    assert_cleaned(guard)


def test_a_failed_rollback_after_fn_discards_the_result(guard):
    """M2a.4c: a rollback failure after fn means the connection (and with it the locks) may have been lost
    while fn ran; fn's result is discarded and the run fails closed as DEPENDENCY_UNAVAILABLE."""
    guard.rollback_error = psycopg.OperationalError(f"server closed the connection {PAIRING_ID}")
    fn = Called("discarded")
    with pytest.raises(ApiError) as exc:
        run_guarded(PAIRING_ID, fn)
    err = exc.value
    assert (err.code, err.detail, err.errors, err.extra) == ("DEPENDENCY_UNAVAILABLE", eg.DB_DETAIL, [], {})
    assert err.__cause__ is None and err.__context__ is None and PAIRING_ID not in f"{err!r} {err}"
    assert len(fn.calls) == 1
    messages = [r.getMessage() for r in guard.caplog.records if r.name == eg.__name__]
    assert "execution guard refused: connection_lost" in messages          # cleanup's own warning follows
    for conn in guard.conns:
        assert conn.closed and "commit" not in guard.calls(conn.number)


def test_a_failed_rollback_keeps_the_callback_error(guard):
    guard.rollback_error = psycopg.OperationalError("connection lost")
    boom = ValueError("callback")
    with pytest.raises(ValueError) as exc:
        run_guarded(PAIRING_ID, Called(error=boom))
    assert exc.value is boom


def test_uppercase_pairing_id_is_canonicalised(guard):
    assert run_guarded(PAIRING_ID.upper(), Called("ok")) == "ok"


# ---------------------------------------------------------------- refusals before and during the preflight

@pytest.mark.parametrize("value", ["", "not-a-uuid", "1234", PAIRING_ID + "0"])
def test_malformed_pairing_id_is_refused_without_a_connection(guard, value):
    guard_refused(guard, Called(), "bad_pairing_id", pairing=value)
    assert guard.conns == []


@pytest.mark.parametrize("args", [(None, Called()), (uuid.UUID(PAIRING_ID), Called()), (b"x", Called()),
                                  (PAIRING_ID, None), (PAIRING_ID, "fn")])
def test_wrong_argument_types_are_caller_errors_before_any_connection(guard, args):
    with pytest.raises(TypeError):
        run_guarded(*args)
    assert guard.conns == []


def test_missing_pairing_is_refused(guard):
    guard.rows["pairing"].clear()
    guard_refused(guard, Called(), "pairing_missing")


@pytest.mark.parametrize("status", ["DRAFT", "RETIRED", "active", ""])
def test_non_active_pairing_is_refused(guard, status):
    guard.rows["pairing"][PAIRING_ID]["status"] = status
    guard_refused(guard, Called(), "pairing_inactive")


@pytest.mark.parametrize("protocol", ["m2.2", "m3", "", "M2.1"])
def test_pairing_with_an_unsupported_protocol_is_refused(guard, protocol):
    guard.rows["pairing"][PAIRING_ID]["protocol"] = protocol
    guard_refused(guard, Called(), "pairing_protocol")


def test_pairing_row_with_another_id_is_refused(guard):
    guard.rows["pairing"][PAIRING_ID]["pairing_id"] = OTHER_ID
    guard_refused(guard, Called(), "pairing_identity")


@pytest.mark.parametrize("which", ["thermal", "control", "twin"])
def test_missing_model_row_is_refused(guard, which):
    table, key = {"thermal": ("model", THERMAL_ID), "control": ("model", CONTROL_ID),
                  "twin": ("twin", THERMAL_ID)}[which]
    del guard.rows[table][key]
    guard_refused(guard, Called(), "model_missing")


@pytest.mark.parametrize("which", ["thermal", "control"])
def test_model_without_manifest_approval_is_refused(guard, monkeypatch, which):
    approved = {THERMAL_ID: t_entry(), CONTROL_ID: c_entry()}
    del approved[THERMAL_ID if which == "thermal" else CONTROL_ID]
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType(approved))
    guard_refused(guard, Called(), "not_approved")
    assert guard.loads == []                                               # refused before any artefact


def test_the_production_manifest_refuses_every_pairing(guard, monkeypatch):
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({}))
    guard_refused(guard, Called(), "not_approved")
    assert guard.loads == []


def test_entries_under_the_wrong_kind_are_refused(guard, monkeypatch):
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({
        THERMAL_ID: t_entry(), CONTROL_ID: c_entry()}))
    guard.rows["pairing"][PAIRING_ID].update(thermal_model_id=CONTROL_ID, control_model_id=THERMAL_ID)
    guard_refused(guard, Called(), "model_identity")


@pytest.mark.parametrize("field,value", [("module", "forecasting"), ("building_id", "b-other"),
                                         ("version", "rc-20260101000000-ffffffff"), ("kind", "control"),
                                         ("kind", None), ("artefact_sha256", "c" * 64), ("model_id", OTHER_ID)])
def test_thermal_row_identity_mismatch_is_refused(guard, field, value):
    guard.rows["model"][THERMAL_ID][field] = value
    guard_refused(guard, Called(), "model_identity")


@pytest.mark.parametrize("field,value", [("module", "forecasting"), ("building_id", "b-other"),
                                         ("version", "pi-20260101000000-ffffffff"), ("kind", "thermal"),
                                         ("artefact_sha256", "c" * 64), ("thermal_model_id", OTHER_ID),
                                         ("thermal_model_id", None)])
def test_control_row_identity_mismatch_is_refused(guard, field, value):
    guard.rows["model"][CONTROL_ID][field] = value
    guard_refused(guard, Called(), "model_identity")


@pytest.mark.parametrize("field,value", [("building_id", "b-other"), ("version", "rc-20260101000000-ffffffff"),
                                         ("model_id", OTHER_ID)])
def test_twin_row_identity_mismatch_is_refused(guard, field, value):
    guard.rows["twin"][THERMAL_ID][field] = value
    guard_refused(guard, Called(), "model_identity")


@pytest.mark.parametrize("which", [THERMAL_ID, CONTROL_ID], ids=["thermal", "control"])
@pytest.mark.parametrize("status", ["TRAINING", "RETIRED", "FAILED", "ready"])
def test_unusable_model_status_is_refused(guard, which, status):
    guard.rows["model"][which]["status"] = status
    guard_refused(guard, Called(), "model_status")


@pytest.mark.parametrize("which", [THERMAL_ID, CONTROL_ID], ids=["thermal", "control"])
def test_active_model_status_is_usable(guard, which):
    guard.rows["model"][which]["status"] = "ACTIVE"
    assert run_guarded(PAIRING_ID, Called("ok")) == "ok"


@pytest.mark.parametrize("which", [THERMAL_ID, CONTROL_ID], ids=["thermal", "control"])
@pytest.mark.parametrize("value", [None, ""])
def test_model_without_test_scoring_is_refused(guard, which, value):
    guard.rows["model"][which]["test_scored_at"] = value
    guard_refused(guard, Called(), "not_test_scored")


@pytest.mark.parametrize("row_protocol", ["m2", None, "m2.2"])
def test_control_row_protocol_must_equal_the_entry(guard, row_protocol):
    guard.rows["model"][CONTROL_ID]["protocol"] = row_protocol            # None means m2 (V11)
    guard_refused(guard, Called(), "protocol")


def test_pairing_protocol_must_equal_the_control_entry(guard):
    guard.rows["pairing"][PAIRING_ID]["protocol"] = "m2"
    guard_refused(guard, Called(), "protocol")


# ---------------------------------------------------------------- artefacts, bundles, compatibility

@pytest.mark.parametrize("error", [ApiError("MODEL_NOT_READY", verified_loader.DETAIL),
                                   ApiError("FORBIDDEN", f"Model {THERMAL_ID} is not approved for scenario use")])
@pytest.mark.parametrize("which", [THERMAL_ID, CONTROL_ID], ids=["thermal", "control"])
def test_artefact_verification_failure_is_refused(guard, error, which):
    def fail(model_id):
        if model_id == which:
            raise error
    guard.before_load = fail
    guard_refused(guard, Called(), "artefact")


def test_bundle_validation_failure_is_refused(guard):
    guard.bundles[CONTROL_ID]["zones"]["z-a"]["controller"] = {"kp": "not a number"}
    guard_refused(guard, Called(), "bundle")


def test_compatibility_failure_is_refused_and_logs_fixed_codes_only(guard):
    guard.bundles[CONTROL_ID]["thermal_version"] = "rc-20260101000000-0123abce"
    guard_refused(guard, Called(), "compatibility")
    assert len(guard.conns) == 1                                           # refused before the locked phase
    messages = [r.getMessage() for r in guard.caplog.records if r.name == eg.__name__]
    assert messages == ["execution guard compatibility refusal: thermal_version",
                        "execution guard refused: compatibility"]


def test_a_loaded_artefact_for_another_entry_is_refused(guard, monkeypatch):
    def swap(model_id):
        if model_id == CONTROL_ID:
            monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({
                THERMAL_ID: t_entry(), CONTROL_ID: c_entry(artefact_sha256="c" * 64)}))
    guard.before_load = swap
    guard_refused(guard, Called(), "manifest_changed")


@pytest.mark.parametrize("error", [TypeError("defect"), KeyboardInterrupt()], ids=["defect", "interrupt"])
def test_loader_defects_and_interrupts_are_not_converted(guard, error):
    def fail(model_id):
        raise error
    guard.before_load = fail
    with pytest.raises(type(error)) as exc:
        run_guarded(PAIRING_ID, Called())
    assert exc.value is error
    assert_cleaned(guard)


# ---------------------------------------------------------------- changes between the phases

def _change_after_preflight(guard, change):
    def hook(model_id):
        if model_id == THERMAL_ID:
            change()
    guard.before_load = hook


@pytest.mark.parametrize("change,reason", [
    (lambda r: r["pairing"][PAIRING_ID].update(status="RETIRED"), "pairing_inactive"),
    (lambda r: r["pairing"][PAIRING_ID].update(activated_at=datetime(2026, 2, 1, tzinfo=timezone.utc)), "changed"),
    (lambda r: r["pairing"].clear(), "pairing_missing"),
    (lambda r: r["model"][THERMAL_ID].update(status="RETIRED"), "model_status"),
    (lambda r: r["model"][THERMAL_ID].update(status="ACTIVE"), "changed"),
    (lambda r: r["model"][CONTROL_ID].update(status="FAILED"), "model_status"),
    (lambda r: r["model"][CONTROL_ID].update(status="ACTIVE"), "changed"),
    (lambda r: r["model"][THERMAL_ID].update(test_scored_at="2026-02-02T00:00:00+00:00"), "changed"),
    (lambda r: r["model"][CONTROL_ID].update(test_scored_at=None), "not_test_scored"),
    (lambda r: r["twin"][THERMAL_ID].update(version="rc-20260101000000-ffffffff"), "model_identity"),
    (lambda r: r["model"][THERMAL_ID].update(version="rc-20260101000000-ffffffff"), "model_identity"),
    (lambda r: r["model"][CONTROL_ID].update(thermal_model_id=OTHER_ID), "model_identity"),
    (lambda r: r["twin"].clear(), "model_missing"),
], ids=["pairing_retired", "pairing_reactivated", "pairing_deleted", "thermal_retired", "thermal_activated",
        "control_failed", "control_activated", "thermal_rescored", "control_unscored", "twin_version",
        "thermal_version", "control_thermal_id", "twin_deleted"])
def test_a_change_between_the_preflight_and_the_lock_is_refused(guard, change, reason):
    _change_after_preflight(guard, lambda: change(guard.rows))
    guard_refused(guard, Called(), reason)
    assert len(guard.conns) == 2                                           # refused in the locked phase


def test_unrelated_manifest_entries_added_between_the_phases_do_not_matter(guard, monkeypatch):
    def add(model_id):
        if model_id == CONTROL_ID:
            monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({
                THERMAL_ID: t_entry(), CONTROL_ID: c_entry(), OTHER_ID: t_entry(model_id=OTHER_ID)}))
    guard.before_load = add
    assert run_guarded(PAIRING_ID, Called("ok")) == "ok"


def _load_then(monkeypatch, after) -> None:
    loaded = verified_loader.load_verified

    def load(model_id):
        out = loaded(model_id)
        if model_id == CONTROL_ID:
            after()
        return out
    monkeypatch.setattr(verified_loader, "load_verified", load)


@pytest.mark.parametrize("entries,reason", [
    ({THERMAL_ID: t_entry()}, "not_approved"),
    ({CONTROL_ID: c_entry()}, "not_approved"),
    ({THERMAL_ID: t_entry(module="forecasting"), CONTROL_ID: c_entry()}, "not_approved"),
    ({THERMAL_ID: t_entry(), CONTROL_ID: c_entry(protocol="m2.2")}, "not_approved"),
    ({THERMAL_ID: t_entry(), CONTROL_ID: c_entry(artefact_sha256="c" * 64)}, "model_identity"),
    ({THERMAL_ID: t_entry(artefact_sha256="c" * 64), CONTROL_ID: c_entry()}, "model_identity"),
], ids=["control_removed", "thermal_removed", "thermal_malformed", "control_m22", "control_digest",
        "thermal_digest"])
def test_a_manifest_change_after_loading_is_refused_in_the_locked_phase(guard, monkeypatch, entries, reason):
    """The entries are looked up again under the locks; a changed entry no longer matches the rows."""
    _load_then(monkeypatch, lambda: monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS",
                                                        MappingProxyType(entries)))
    guard_refused(guard, Called(), reason)
    assert len(guard.conns) == 2


def test_views_verified_against_other_entries_are_refused(guard, monkeypatch):
    """Rows and manifest agree again under the locks, but no longer with the entries the views were
    verified against: refused (the locked state differs from the preflight state)."""
    def change():
        monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({
            THERMAL_ID: t_entry(), CONTROL_ID: c_entry(artefact_sha256="c" * 64)}))
        guard.rows["model"][CONTROL_ID]["artefact_sha256"] = "c" * 64
    _load_then(monkeypatch, change)
    guard_refused(guard, Called(), "changed")


# ---------------------------------------------------------------- database failures

def test_connection_failure_is_dependency_unavailable(guard):
    guard.connect_error = psycopg.OperationalError(f"could not connect: password for bm_twin {PAIRING_ID}")
    guard_refused(guard, Called(), "db_connect")
    assert [r.getMessage() for r in guard.caplog.records if r.name == eg.__name__] == [
        "execution guard refused: db_connect"]


def test_settings_failure_is_dependency_unavailable(guard, monkeypatch):
    from bm_common import settings

    def broken():
        raise ValueError("BM_DB_PORT=not-a-port")
    monkeypatch.setattr(settings, "get_settings", broken)
    guard_refused(guard, Called(), "config_error")
    assert guard.conns == []


@pytest.mark.parametrize("needle", ["twin.model_pairing", "ml.model", "twin.twin_model", "SET TRANSACTION",
                                    "SET LOCAL"])
def test_query_failure_is_dependency_unavailable(guard, needle):
    guard.fail.append((needle, psycopg.errors.UndefinedTable(f"relation {needle} {THERMAL_ID} does not exist")))
    guard_refused(guard, Called(), "db_error")


def test_lock_timeout_is_model_not_ready(guard):
    guard.fail.append(("FOR SHARE", psycopg.errors.LockNotAvailable("canceling statement due to lock timeout")))
    guard_refused(guard, Called(), "lock_timeout")
    assert len(guard.conns) == 2


def test_query_interrupt_is_not_converted(guard):
    guard.fail.append(("FOR SHARE", KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        run_guarded(PAIRING_ID, Called())
    assert_cleaned(guard)


# ---------------------------------------------------------------- boundaries

def test_run_guarded_reads_no_file_and_never_uses_the_registry(guard, monkeypatch):
    def forbidden(*_a, **_k):
        raise AssertionError("run_guarded must load artefacts only through load_verified")

    for target, name in [(registry, "load"), (registry, "get"), (registry, "_load"), (os, "open"),
                         (builtins, "open"), (io, "open")]:
        monkeypatch.setattr(target, name, forbidden)
    assert run_guarded(PAIRING_ID, Called("ok")) == "ok"


def test_guard_source_has_no_direct_file_registry_or_write_access():
    import inspect
    source = inspect.getsource(eg)
    code = source.split('"""', 2)[2]                                       # past the module docstring
    for needle in ("registry", "open(", "joblib", "INSERT", "UPDATE ", "DELETE", "commit(", "FOR UPDATE"):
        assert needle not in code, needle


def test_guard_constants_match_the_pairing_rules():
    from twin import pairing                                               # comparison only
    assert eg.USABLE == pairing.USABLE and eg.DEFAULT_PROTOCOL == pairing.DEFAULT_PROTOCOL
    assert eg.LOCK_TIMEOUT == "3s"
    assert eg.GUARD_DETAIL == "Pairing unavailable or failed verification"


def test_nothing_is_cached_between_calls(guard):
    run_guarded(PAIRING_ID, Called())
    run_guarded(PAIRING_ID, Called())
    assert [m for m, _ in guard.loads] == [THERMAL_ID, CONTROL_ID] * 2 and len(guard.conns) == 4

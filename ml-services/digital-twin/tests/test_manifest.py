"""Approved-model manifest (milestone 3, stage 2a, decision D3; research doc 13.13 part 9).

The production manifest holds exactly the six models of amendment 8 and the two each of amendments 9 and 10 (research doc 13.20 to
13.22) and is read-only.
Everything else is exercised through synthetic entries swapped in with monkeypatch: random ids, made-up versions and hashes of
made-up bytes, never a real model row or artefact. No database is needed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
import sys
import uuid
from pathlib import Path
from types import MappingProxyType

import pytest

from bm_common.problems import ApiError
from twin import manifest
from twin.manifest import ApprovedModel, approved, validate_entry

PRODUCTION = manifest.APPROVED_SCENARIO_MODELS    # the object as imported, before any test patches it
# Written out, not read from the code: a changed, added or removed approval must show up here as well.
APPROVED_IDS = {
    "2445844f-3c9e-4463-9054-bd40721e5b99": ("b-dfab", "thermal", "f4a2514750d2675b0f014724c16e1410e006fd7f9e832ec43a4db246f44b242b"),
    "90c0fa5c-c8f2-4d9a-a058-afec4e15f82c": ("b-dfab", "control", "61dd1aa58389f152d2708132919c800a504a5a33822752e49e25f8016d33468c"),
    "3ee761f4-87f6-4868-a42b-ae0aa940fe65": ("b-solace", "thermal", "810e71d0b39d08444157579630c03e108dab826cbe8fb55f597a06f5c48b6d7f"),
    "13ce60bb-7d45-4d6b-840e-1cc48479e562": ("b-solace", "control", "a4a3a9e41397d3e0653e5e4da8b564cde55aa28b2bfd9f04e57e648b42578390"),
    "cc35eef7-bd08-4fd6-84b3-73fd26bba98c": ("b-umar", "thermal", "9f38a837851d98f61a50b16870a7b50b68f30fd93702662d1b42efb02e3eaf68"),
    "6688670c-a694-4e4b-be07-a72d8767e8e6": ("b-umar", "control", "e7e1a4fc6e7ef9cb13e0b649fdc573b7af280610a3030a64cf50f32f38d3e025"),
    "c3d3659b-4222-4d89-903c-6fcc6619a3e7": ("b-dfab", "control", "022f4fa2ce1e1f1addf5768b272c96be7a02b9f57436e3dab33756f47da72c6a"),      # amendment 9
    "0c6e0700-bd9f-4d1d-8332-634bc8de04be": ("b-solace", "control", "5e4051727aafcc74f5182bbf1cf58c52820c04df12b32bed71b4846acbd7434f"),    # amendment 9
    "b859ebe9-b375-4187-af98-171cb086b8d7": ("b-dfab", "control", "862a908c63e03a33119e5a3977b0b709456cd6abe99a1d3653dbb83f4c842b02"),      # amendment 10
    "fab191c0-fd32-4c2a-8e31-d17f19053163": ("b-solace", "control", "1640d6385dfb664b81ab67c041cbcd3fd3a2873b02da1a55d491ac6ad9b131ea"),    # amendment 10
}


def assert_production_unchanged() -> None:
    assert isinstance(PRODUCTION, MappingProxyType)
    assert {k: (m.building_id, m.kind, m.artefact_sha256) for k, m in PRODUCTION.items()} == APPROVED_IDS
    assert len(PRODUCTION) == len(APPROVED_IDS)


def _entry(**overrides) -> ApprovedModel:
    """A synthetic, well-formed control entry (nothing here names a real model or artefact)."""
    fields = {"model_id": str(uuid.uuid4()), "module": "digital-twin", "kind": "control",
              "building_id": "b-twin", "version": "pi-20260101000000-0123abcd", "protocol": "m2.1",
              "artefact_sha256": hashlib.sha256(b"synthetic artefact").hexdigest()}
    return ApprovedModel(**{**fields, **overrides})


def _thermal(**overrides) -> ApprovedModel:
    return _entry(**{"kind": "thermal", "version": "rc-20260101000000-89abcdef", "protocol": None, **overrides})


@pytest.fixture
def synthetic(monkeypatch):
    """Install a synthetic manifest for one test; monkeypatch restores the production object afterwards."""
    def install(*entries: ApprovedModel) -> None:
        monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS",
                            MappingProxyType({e.model_id: e for e in entries}))
    return install


def _fields(exc: pytest.ExceptionInfo) -> set[str]:
    return {e["field"] for e in exc.value.errors}


def _assert_generic_refusal(exc: pytest.ExceptionInfo, key: str) -> None:
    """FORBIDDEN with the one generic message and no field errors: nothing about the entry leaks."""
    assert exc.value.code == "FORBIDDEN" and exc.value.status == 403
    assert exc.value.detail == f"Model {key} is not approved for scenario use"
    assert exc.value.errors == [] and exc.value.extra == {}


# --- production manifest ---------------------------------------------------------------------------

def test_production_manifest_is_exactly_the_approved_models():
    assert manifest.APPROVED_SCENARIO_MODELS is PRODUCTION
    assert_production_unchanged()
    for model_id, entry in PRODUCTION.items():
        assert validate_entry(entry) is entry and approved(model_id) is entry
        assert entry.protocol == (None if entry.kind == "thermal" else "m2.1")


def test_production_manifest_cannot_be_mutated():
    entry = _entry()
    with pytest.raises(TypeError):
        PRODUCTION[entry.model_id] = entry
    with pytest.raises(TypeError):
        del PRODUCTION["anything"]
    for method in ("update", "clear", "pop", "popitem", "setdefault"):
        assert not hasattr(PRODUCTION, method)
    assert_production_unchanged()


def test_entries_are_frozen():
    entry = _entry()
    for name in ("model_id", "kind", "protocol", "artefact_sha256"):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(entry, name, "0" * 64)
    with pytest.raises(dataclasses.FrozenInstanceError):
        del entry.protocol
    assert entry.artefact_sha256 == hashlib.sha256(b"synthetic artefact").hexdigest()


def test_entries_are_slotted():
    # object.__setattr__ bypasses the frozen check, so only __slots__ can refuse an undeclared attribute.
    entry = _entry()
    assert "__slots__" in vars(ApprovedModel)
    assert set(ApprovedModel.__slots__) == {f.name for f in dataclasses.fields(ApprovedModel)}
    assert not hasattr(entry, "__dict__")
    with pytest.raises(AttributeError):
        object.__setattr__(entry, "extra", "x")


def test_production_manifest_refuses_every_other_model():
    failed_umar_candidate = "770a939a-81ac-42ed-84c7-150bf20017ee"          # research doc 13.21
    for model_id in (str(uuid.uuid4()), uuid.uuid4(), failed_umar_candidate):
        with pytest.raises(ApiError) as exc:
            approved(model_id)
        assert exc.value.code == "FORBIDDEN" and exc.value.status == 403


def test_synthetic_fixture_cannot_modify_the_production_manifest(synthetic):
    entry = _entry()
    synthetic(entry)
    assert approved(entry.model_id) == entry
    assert manifest.APPROVED_SCENARIO_MODELS is not PRODUCTION
    assert_production_unchanged()


def test_monkeypatch_restores_the_production_manifest_object():
    # Self-contained: patches and undoes within this test, so it does not depend on test order.
    original = manifest.APPROVED_SCENARIO_MODELS
    assert original is PRODUCTION
    entry = _entry()
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({entry.model_id: entry}))
        assert manifest.APPROVED_SCENARIO_MODELS is not original
        assert approved(entry.model_id) is entry
    finally:
        mp.undo()
    assert manifest.APPROVED_SCENARIO_MODELS is original
    assert_production_unchanged()
    with pytest.raises(ApiError) as exc:
        approved(entry.model_id)
    assert exc.value.code == "FORBIDDEN"


# --- valid synthetic entries --------------------------------------------------------------------------

@pytest.mark.parametrize("entry", [_thermal(), _thermal(version="rc-20260101000000"), _entry(protocol="m2"),
                                   _entry(protocol="m2.1")], ids=["thermal", "thermal-old", "control-m2", "control-m2.1"])
def test_valid_synthetic_entries_are_approved(synthetic, entry):
    assert validate_entry(entry) is entry
    synthetic(entry)
    assert approved(entry.model_id) is entry
    assert approved(uuid.UUID(entry.model_id)) is entry          # a UUID object resolves to the same entry
    assert approved(entry.model_id.upper()) is entry             # as the database would read it back


# --- invalid entries ----------------------------------------------------------------------------------

INVALID = {
    "thermal with protocol": (_thermal(protocol="m2"), "protocol"),
    "thermal with empty protocol": (_thermal(protocol=""), "protocol"),
    "control without protocol": (_entry(protocol=None), "protocol"),
    "control with empty protocol": (_entry(protocol=""), "protocol"),
    "m2.2": (_entry(protocol="m2.2"), "protocol"),
    "unknown protocol": (_entry(protocol="m3"), "protocol"),
    "protocol with whitespace": (_entry(protocol=" m2.1"), "protocol"),
    "protocol not a string": (_entry(protocol=2.1), "protocol"),
    "short sha": (_entry(artefact_sha256="a" * 63), "artefact_sha256"),
    "long sha": (_entry(artefact_sha256="a" * 65), "artefact_sha256"),
    "uppercase sha": (_entry(artefact_sha256="A" * 64), "artefact_sha256"),
    "non-hex sha": (_entry(artefact_sha256="g" * 64), "artefact_sha256"),
    "sha with newline": (_entry(artefact_sha256="a" * 64 + "\n"), "artefact_sha256"),
    "not a uuid": (_entry(model_id="not-a-uuid"), "model_id"),
    "uppercase uuid": (_entry(model_id=str(uuid.uuid4()).upper()), "model_id"),
    "uuid without hyphens": (_entry(model_id=uuid.uuid4().hex), "model_id"),
    "uuid in braces": (_entry(model_id="{%s}" % uuid.uuid4()), "model_id"),
    "other module": (_entry(module="forecasting"), "module"),
    "empty module": (_entry(module=""), "module"),
    "unknown kind": (_entry(kind="power"), "kind"),
    "kind in capitals": (_entry(kind="Control"), "kind"),
    "building with capitals": (_entry(building_id="B-TWIN"), "building_id"),
    "building with space": (_entry(building_id="b twin"), "building_id"),
    "empty building": (_entry(building_id=""), "building_id"),
    "building with leading hyphen": (_entry(building_id="-b-twin"), "building_id"),
    "excluded building": (_entry(building_id="b-robod"), "building_id"),
    "control with thermal version": (_entry(version="rc-20260101000000-0123abcd"), "version"),
    "thermal with control version": (_thermal(version="pi-20260101000000-0123abcd"), "version"),
    "control without suffix": (_entry(version="pi-20260101000000"), "version"),
    "thermal with half a suffix": (_thermal(version="rc-20260101000000-"), "version"),
    "malformed version": (_entry(version="pi-2026-0123abcd"), "version"),
    "arabic-indic digits in control version": (_entry(version="pi-" + "\u0662" * 14 + "-0123abcd"), "version"),
    "fullwidth digits in control version": (_entry(version="pi-" + "\uff12" * 14 + "-0123abcd"), "version"),
    "arabic-indic digits in thermal version": (_thermal(version="rc-" + "\u0662" * 14 + "-89abcdef"), "version"),
    "fullwidth digits in thermal version": (_thermal(version="rc-" + "\uff12" * 14 + "-89abcdef"), "version"),
    "version with newline": (_entry(version="pi-20260101000000-0123abcd\n"), "version"),
    "version with uppercase hex": (_entry(version="pi-20260101000000-0123ABCD"), "version"),
    "model id not a string": (_entry(model_id=uuid.uuid4()), "model_id"),
}


@pytest.mark.parametrize("entry,field", INVALID.values(), ids=INVALID.keys())
def test_invalid_entries_are_rejected(entry, field):
    with pytest.raises(ApiError) as exc:
        validate_entry(entry)
    assert exc.value.code == "VALIDATION_FAILED" and exc.value.status == 400
    assert field in _fields(exc)


@pytest.mark.parametrize("entry,field", INVALID.values(), ids=INVALID.keys())
def test_invalid_entries_never_become_approved(monkeypatch, entry, field):
    # Listed under the key approved() looks up (the canonical form of its id, or any uuid if it has
    # none), so the refusal comes from the entry check, not from a missed lookup.
    try:
        key = str(uuid.UUID(str(entry.model_id)))
    except ValueError:
        key = str(uuid.uuid4())
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({key: entry}))
    with pytest.raises(ApiError) as exc:
        approved(key)
    _assert_generic_refusal(exc, key)
    assert_production_unchanged()


def test_malformed_entry_refusal_leaks_no_details(monkeypatch):
    entry = _entry(protocol="m2.2")
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({entry.model_id: entry}))
    with pytest.raises(ApiError) as exc:
        approved(entry.model_id)
    _assert_generic_refusal(exc, entry.model_id)
    text = f"{exc.value.detail} {exc.value} {exc.value.errors}"
    for secret in ("m2.2", "m2.1", "protocol", "malformed", "allow"):
        assert secret not in text
    assert exc.value.__cause__ is None and exc.value.__suppress_context__


def test_missing_and_malformed_refusals_are_indistinguishable(monkeypatch):
    bad = _entry(artefact_sha256="A" * 64)
    missing = str(uuid.uuid4())
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({bad.model_id: bad}))
    with pytest.raises(ApiError) as malformed_exc:
        approved(bad.model_id)
    with pytest.raises(ApiError) as missing_exc:
        approved(missing)
    assert malformed_exc.value.detail.replace(bad.model_id, "<id>") == missing_exc.value.detail.replace(missing, "<id>")
    assert malformed_exc.value.errors == missing_exc.value.errors == []


def test_m22_is_rejected_with_the_protocol_named():
    with pytest.raises(ApiError) as exc:
        validate_entry(_entry(protocol="m2.2"))
    assert exc.value.code == "VALIDATION_FAILED"
    assert any(e["field"] == "protocol" and "m2.2" in e["message"] for e in exc.value.errors)


def test_every_bad_field_is_reported():
    with pytest.raises(ApiError) as exc:
        validate_entry(_entry(module="x", kind="control", protocol="m2.2", artefact_sha256="z"))
    assert {"module", "protocol", "artefact_sha256"} <= _fields(exc)


def test_non_entries_are_rejected():
    fields = dataclasses.asdict(_entry())
    for value in (None, fields, tuple(fields.values())):
        with pytest.raises(ApiError) as exc:
            validate_entry(value)
        assert exc.value.code == "VALIDATION_FAILED"


# --- lookup -------------------------------------------------------------------------------------------

def test_missing_model_is_forbidden(synthetic):
    synthetic(_entry(), _thermal())
    missing = str(uuid.uuid4())
    with pytest.raises(ApiError) as exc:
        approved(missing)
    _assert_generic_refusal(exc, missing)


def test_malformed_model_id_is_a_validation_error():
    for value in ("not-a-uuid", "", None, 42):
        with pytest.raises(ApiError) as exc:
            approved(value)
        assert exc.value.code == "VALIDATION_FAILED"


def test_entry_under_another_models_id_is_forbidden(monkeypatch):
    entry = _entry()
    other = str(uuid.uuid4())
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({other: entry}))
    with pytest.raises(ApiError) as exc:
        approved(other)
    _assert_generic_refusal(exc, other)
    assert entry.model_id not in f"{exc.value.detail} {exc.value} {exc.value.errors}"


def test_non_entry_value_in_manifest_is_forbidden(monkeypatch):
    key = str(uuid.uuid4())
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({key: {"model_id": key}}))
    with pytest.raises(ApiError) as exc:
        approved(key)
    _assert_generic_refusal(exc, key)


def test_scenario_allowlist_is_its_own_immutable_constant():
    from twin import pairing
    assert manifest.SCENARIO_CONTROL_PROTOCOLS == ("m2", "m2.1")
    assert isinstance(manifest.SCENARIO_CONTROL_PROTOCOLS, tuple)
    assert manifest.SCENARIO_CONTROL_PROTOCOLS == pairing.APPROVED_CONTROL_PROTOCOLS
    assert "APPROVED_CONTROL_PROTOCOLS" not in vars(manifest)              # not imported from pairing


def test_scenario_excluded_buildings_mirror_pairing():
    from twin import pairing
    assert manifest.SCENARIO_EXCLUDED_BUILDINGS == frozenset({"b-robod"})
    assert isinstance(manifest.SCENARIO_EXCLUDED_BUILDINGS, frozenset)
    assert set(manifest.SCENARIO_EXCLUDED_BUILDINGS) == set(pairing.EXCLUDED_BUILDINGS)
    assert "EXCLUDED_BUILDINGS" not in vars(manifest)                       # not imported from pairing


def test_excluded_building_has_a_fixed_message():
    with pytest.raises(ApiError) as exc:
        validate_entry(_entry(building_id="b-robod"))
    assert {"field": "building_id", "message": "is excluded from digital twin scenario approval"} in exc.value.errors


# Modules the manifest must not load: it is a leaf, so a guard can import it next to pairing, and pairing
# could import it later, without an import cycle or the registry and database layers coming along.
NOT_LOADED = ("twin.pairing", "twin.control", "twin.data", "bm_common.registry", "bm_common.db")


def test_manifest_imports_no_other_twin_module():
    # A fresh interpreter (this one has already loaded pairing for other tests): the same Python as the
    # test run, started in the service directory, so it resolves the same editable twin and bm_common.
    script = ("import json, sys, twin.manifest; "
              "print(json.dumps({'file': twin.manifest.__file__, 'modules': sorted(sys.modules)}))")
    service_dir = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, "-c", script], cwd=service_dir, capture_output=True, text=True,
                         timeout=120)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert Path(out["file"]).resolve() == Path(manifest.__file__).resolve()      # same source as tested here
    loaded = set(out["modules"])
    assert "twin.manifest" in loaded and "bm_common.problems" in loaded
    assert not loaded & set(NOT_LOADED), sorted(loaded & set(NOT_LOADED))
    assert {m for m in loaded if m.startswith("twin.")} == {"twin.manifest"}


def test_widening_the_pairing_allowlist_does_not_widen_scenario_approval(monkeypatch):
    from twin import pairing
    monkeypatch.setattr(pairing, "APPROVED_CONTROL_PROTOCOLS", ("m2", "m2.1", "m2.2", "m3"))
    for protocol in ("m2.2", "m3"):
        entry = _entry(protocol=protocol)
        with pytest.raises(ApiError) as exc:
            validate_entry(entry)
        assert "protocol" in _fields(exc)
        monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({entry.model_id: entry}))
        with pytest.raises(ApiError) as exc:
            approved(entry.model_id)
        _assert_generic_refusal(exc, entry.model_id)


def test_constants_match_the_training_modules():
    from twin import control_training, pairing, training
    assert manifest.KINDS == (training.KIND, control_training.KIND)
    assert pairing.APPROVED_CONTROL_PROTOCOLS == ("m2", "m2.1")           # allowlist unchanged
    assert not set(control_training.RESEARCH_PROTOCOLS) & set(pairing.APPROVED_CONTROL_PROTOCOLS)
    assert manifest._VERSION["thermal"].fullmatch(training.model_version())
    assert manifest._VERSION["control"].fullmatch(control_training.model_version())

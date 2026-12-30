"""Approved-model manifest for scenario use (milestone 3, stage 2a; decision D3, research doc 13.13 part 9).

A twin-local, in-code list of the thermal and control models the scenario guard may use. A mutable
ml.model row is not proof of a model's identity: the guard compares each row with its entry here and
hashes the artefact bytes against the entry's artefact_sha256, never against the row's.

The production manifest was empty until amendment 8 (research doc 13.20, 2026-12-30), which approved the
six models behind the ACTIVE pairings of DFAB, SolAce and UMAR. A new entry needs its own reviewed code
change and explicit owner approval. Tests replace APPROVED_SCENARIO_MODELS with monkeypatch (read at call
time, as control_training.RESEARCH_TRAINING_APPROVED).
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from bm_common.problems import ApiError
from twin import SERVICE

KINDS = ("thermal", "control")             # training.KIND, control_training.KIND
# Controller protocols a manifest entry may carry. Deliberately its own constant, not an import of
# pairing.APPROVED_CONTROL_PROTOCOLS: widening the pairing allowlist must not silently widen scenario
# approval (a test keeps the two equal, so any change to either is reviewed). m2.2 is never listed.
SCENARIO_CONTROL_PROTOCOLS = ("m2", "m2.1")
# Buildings no manifest entry may name. Mirrors pairing.EXCLUDED_BUILDINGS (ROBOD, milestone-1 review) as
# its own constant, so this module imports no other twin module (it stays a leaf: no pairing, registry or
# database dependencies, and no import cycle if pairing ever imports it); a test keeps the two equal.
SCENARIO_EXCLUDED_BUILDINGS = frozenset({"b-robod"})
# Model versions as written by training.model_version (thermal, rc) and control_training.model_version
# (control, pi): <prefix>-<UTC second>-<8 hex>. The approved thermal models are older than the suffix, so it
# is optional for them. ASCII digits only ([0-9], not \d, which matches any Unicode digit).
_VERSION = {"thermal": re.compile(r"rc-[0-9]{14}(-[0-9a-f]{8})?"), "control": re.compile(r"pi-[0-9]{14}-[0-9a-f]{8}")}
_BUILDING = re.compile(r"[a-z0-9][a-z0-9-]*")        # core.building id CHECK (migration V2)
_SHA256 = re.compile(r"[0-9a-f]{64}")                # lowercase hex, as registry.save writes it


@dataclass(frozen=True, slots=True)
class ApprovedModel:
    """One approved model. Thermal models carry protocol None; control models their exact protocol."""
    model_id: str
    module: str
    kind: str
    building_id: str
    version: str
    protocol: str | None
    artefact_sha256: str


# Amendment 8 (research doc 13.20). Read-only: a mapping proxy over a dict nothing else references.
APPROVED_SCENARIO_MODELS: Mapping[str, ApprovedModel] = MappingProxyType({m.model_id: m for m in (
    ApprovedModel("2445844f-3c9e-4463-9054-bd40721e5b99", SERVICE, "thermal", "b-dfab", "rc-20261209085828", None,
                  "f4a2514750d2675b0f014724c16e1410e006fd7f9e832ec43a4db246f44b242b"),
    ApprovedModel("90c0fa5c-c8f2-4d9a-a058-afec4e15f82c", SERVICE, "control", "b-dfab", "pi-20261209104457-4f10aaba", "m2.1",
                  "61dd1aa58389f152d2708132919c800a504a5a33822752e49e25f8016d33468c"),
    ApprovedModel("3ee761f4-87f6-4868-a42b-ae0aa940fe65", SERVICE, "thermal", "b-solace", "rc-20261209085745", None,
                  "810e71d0b39d08444157579630c03e108dab826cbe8fb55f597a06f5c48b6d7f"),
    ApprovedModel("13ce60bb-7d45-4d6b-840e-1cc48479e562", SERVICE, "control", "b-solace", "pi-20261209104436-60b834d6", "m2.1",
                  "a4a3a9e41397d3e0653e5e4da8b564cde55aa28b2bfd9f04e57e648b42578390"),
    ApprovedModel("cc35eef7-bd08-4fd6-84b3-73fd26bba98c", SERVICE, "thermal", "b-umar", "rc-20261209085802", None,
                  "9f38a837851d98f61a50b16870a7b50b68f30fd93702662d1b42efb02e3eaf68"),
    ApprovedModel("6688670c-a694-4e4b-be07-a72d8767e8e6", SERVICE, "control", "b-umar", "pi-20261209104505-5f057120", "m2.1",
                  "e7e1a4fc6e7ef9cb13e0b649fdc573b7af280610a3030a64cf50f32f38d3e025"),
    # Amendment 9 (research doc 13.21), approved by the owner on 2026-12-30 for local activation. The models above stay
    # approved, so a rollback needs no code change. The UMAR candidate failed its test rule and is not listed.
    ApprovedModel("c3d3659b-4222-4d89-903c-6fcc6619a3e7", SERVICE, "control", "b-dfab", "pi-20261230123218-b13c743b", "m2.1",
                  "022f4fa2ce1e1f1addf5768b272c96be7a02b9f57436e3dab33756f47da72c6a"),
    ApprovedModel("0c6e0700-bd9f-4d1d-8332-634bc8de04be", SERVICE, "control", "b-solace", "pi-20261230123206-fce0b3dd", "m2.1",
                  "5e4051727aafcc74f5182bbf1cf58c52820c04df12b32bed71b4846acbd7434f"),
    # Amendment 10 (research doc 13.22), approved by the owner on 2026-12-30 for local activation; all models above stay approved.
    ApprovedModel("b859ebe9-b375-4187-af98-171cb086b8d7", SERVICE, "control", "b-dfab", "pi-20261230130452-52e4269e", "m2.1",
                  "862a908c63e03a33119e5a3977b0b709456cd6abe99a1d3653dbb83f4c842b02"),
    ApprovedModel("fab191c0-fd32-4c2a-8e31-d17f19053163", SERVICE, "control", "b-solace", "pi-20261230130443-66b9fa4c", "m2.1",
                  "1640d6385dfb664b81ab67c041cbcd3fd3a2873b02da1a55d491ac6ad9b131ea"),
)})


def _canonical_uuid(value: object) -> str | None:
    """The lowercase hyphenated form ml.model ids are read in (id::text), or None if value is not one."""
    if not isinstance(value, str):
        return None
    try:
        canonical = str(uuid.UUID(value))
    except ValueError:
        return None
    return canonical if canonical == value else None


def validate_entry(entry: object) -> ApprovedModel:
    """The entry if every field is well formed; otherwise VALIDATION_FAILED listing each bad field."""
    if not isinstance(entry, ApprovedModel):
        raise ApiError("VALIDATION_FAILED", "Manifest entry is not an ApprovedModel",
                       errors=[{"field": "entry", "message": f"got {type(entry).__name__}"}])
    errors: list[dict[str, str]] = []

    def bad(field: str, message: str) -> None:
        errors.append({"field": field, "message": message})

    for name in ("model_id", "module", "kind", "building_id", "version", "artefact_sha256"):
        if not isinstance(getattr(entry, name), str):
            bad(name, "must be a string")
    if errors:
        raise ApiError("VALIDATION_FAILED", "Manifest entry is malformed", errors=errors)

    if _canonical_uuid(entry.model_id) is None:
        bad("model_id", "must be a lowercase hyphenated uuid")
    if entry.module != SERVICE:
        bad("module", f"must be '{SERVICE}'")
    if entry.kind not in KINDS:
        bad("kind", f"must be one of {', '.join(KINDS)}")
    if not _BUILDING.fullmatch(entry.building_id):
        bad("building_id", "is not a valid building id")
    elif entry.building_id in SCENARIO_EXCLUDED_BUILDINGS:
        bad("building_id", "is excluded from digital twin scenario approval")
    if entry.kind in _VERSION and not _VERSION[entry.kind].fullmatch(entry.version):
        bad("version", f"is not a {entry.kind} model version")
    if not _SHA256.fullmatch(entry.artefact_sha256):
        bad("artefact_sha256", "must be 64 lowercase hex characters")
    if entry.kind == "thermal" and entry.protocol is not None:
        bad("protocol", "must be None for a thermal model")
    elif entry.kind == "control":
        if not isinstance(entry.protocol, str) or not entry.protocol:
            bad("protocol", "is required for a control model")
        elif entry.protocol not in SCENARIO_CONTROL_PROTOCOLS:
            bad("protocol", f"'{entry.protocol}' is not an approved controller protocol "
                            f"({', '.join(SCENARIO_CONTROL_PROTOCOLS)})")
    if errors:
        raise ApiError("VALIDATION_FAILED", "Manifest entry is malformed", errors=errors)
    return entry


def approved(model_id: object) -> ApprovedModel:
    """The manifest entry for model_id. VALIDATION_FAILED if model_id is not a uuid. Otherwise FORBIDDEN,
    with one generic message and no field errors, unless the model is listed under its own id with a
    well-formed entry: a caller cannot tell a missing entry from a malformed one, and learns nothing about
    the manifest's contents or the protocol allowlist (validate_entry keeps the details, for review and
    tests)."""
    try:
        key = str(uuid.UUID(str(model_id)))
    except ValueError:
        raise ApiError("VALIDATION_FAILED", f"model id '{model_id}' is not a uuid",
                       errors=[{"field": "model_id", "message": "not a uuid"}]) from None
    refused = ApiError("FORBIDDEN", f"Model {key} is not approved for scenario use")
    entry = APPROVED_SCENARIO_MODELS.get(key)            # read at call time
    if entry is None:
        raise refused
    try:
        validate_entry(entry)
    except ApiError:
        raise refused from None
    if entry.model_id != key:
        raise refused
    return entry

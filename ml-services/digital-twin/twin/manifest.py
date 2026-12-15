"""Approved-model manifest for scenario use (milestone 3, stage 2a; decision D3, research doc 13.13 part 9).

A twin-local, in-code list of the thermal and control models a future scenario guard may use. A mutable
ml.model row is not proof of a model's identity: the guard will compare each row with its entry here and
hash the artefact bytes against the entry's artefact_sha256, never against the row's.

The production manifest is EMPTY in stage 2a, so approved() refuses every model. Synthetic entries exist
only in isolated test fixtures, which replace APPROVED_SCENARIO_MODELS with monkeypatch (read at call time,
as control_training.RESEARCH_TRAINING_APPROVED). A real entry needs its own reviewed code change and
explicit owner approval. Nothing outside the tests uses this module yet.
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
# (control, pi): <prefix>-<UTC second>-<8 hex>. ASCII digits only ([0-9], not \d, which matches any
# Unicode digit).
_VERSION = {"thermal": re.compile(r"rc-[0-9]{14}-[0-9a-f]{8}"), "control": re.compile(r"pi-[0-9]{14}-[0-9a-f]{8}")}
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


# Empty in stage 2a, and read-only: a mapping proxy over a dict nothing else references.
APPROVED_SCENARIO_MODELS: Mapping[str, ApprovedModel] = MappingProxyType({})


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
    tests). Refuses everything while the manifest is empty."""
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

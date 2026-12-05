"""Validate every BuildingMind contract.

Checks:
  1. Each OpenAPI file in contracts/openapi is a valid OpenAPI 3.1 document,
     including its cross-file $refs.
  2. Every example in a request or response body validates against its schema.
  3. operationIds are unique within each service file.
  4. Each event schema and the dataset-mapping schema are valid JSON Schema 2020-12.
  5. Each dataset mapping in contracts/dataset-mappings validates against the
     mapping schema.

Usage (from the repository root):
    python -m pip install -r contracts/scripts/requirements.txt
    python contracts/scripts/validate_contracts.py

Exit code 0 when everything passes, 1 otherwise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import quote

import yaml
from jsonschema import Draft202012Validator
from openapi_spec_validator import validate
from openapi_spec_validator.readers import read_from_filename
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

ROOT = Path(__file__).resolve().parents[2]
OPENAPI_DIR = ROOT / "contracts" / "openapi"
EVENTS_DIR = ROOT / "contracts" / "events"
MAPPINGS_DIR = ROOT / "contracts" / "dataset-mappings"
HTTP_METHODS = {"get", "put", "post", "delete", "patch", "head", "options", "trace"}

failures: list[str] = []


def fail(message: str) -> None:
    if len(message) > 300:
        message = message[:300] + " ..."
    failures.append(message)
    print(f"  FAIL {message}")


def load_yaml(path: Path) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle)


def pointer(*parts: str) -> str:
    """Build a JSON pointer, escaping ~ and / and percent-encoding for use in a URI fragment."""
    escaped = [p.replace("~", "~0").replace("/", "~1") for p in parts]
    return "/" + "/".join(quote(p, safe="~") for p in escaped)


def build_registry(docs: dict[str, dict]) -> Registry:
    resources = [
        (uri, Resource.from_contents(doc, default_specification=DRAFT202012))
        for uri, doc in docs.items()
    ]
    return Registry().with_resources(resources)


def resolve_path_item(item: dict, base_uri: str, docs: dict[str, dict]) -> tuple[dict, str, str]:
    """Follow a path-item $ref to another file. Returns (item, uri, json pointer)."""
    ref = item.get("$ref")
    if not ref:
        return item, base_uri, ""
    file_part, _, frag = ref.partition("#")
    uri = (OPENAPI_DIR / file_part).resolve().as_uri() if file_part else base_uri
    node = docs[uri]
    for part in frag.strip("/").split("/"):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    return node, uri, frag


def check_examples(service_uri: str, doc: dict, docs: dict[str, dict], registry: Registry) -> int:
    checked = 0
    for path, raw_item in (doc.get("paths") or {}).items():
        item, item_uri, item_ptr = resolve_path_item(raw_item, service_uri, docs)
        if not item_ptr:
            item_ptr = pointer("paths", path)
        for method, operation in item.items():
            if method not in HTTP_METHODS:
                continue
            bodies: list[tuple[str, dict, str]] = []
            request = operation.get("requestBody", {})
            for media, content in request.get("content", {}).items():
                bodies.append((f"{method.upper()} {path} request {media}", content,
                               f"{item_ptr}{pointer(method, 'requestBody', 'content', media)}"))
            for status, response in operation.get("responses", {}).items():
                if "$ref" in response:
                    continue
                for media, content in response.get("content", {}).items():
                    bodies.append((f"{method.upper()} {path} {status} {media}", content,
                                   f"{item_ptr}{pointer(method, 'responses', status, 'content', media)}"))
            for label, content, content_ptr in bodies:
                examples = content.get("examples") or {}
                if not examples or "schema" not in content:
                    continue
                schema = {"$ref": f"{item_uri}#{content_ptr}/schema"}
                validator = Draft202012Validator(schema, registry=registry)
                for name, example in examples.items():
                    value = example.get("value")
                    errors = sorted(validator.iter_errors(value), key=lambda e: list(e.path))
                    checked += 1
                    for error in errors[:5]:
                        location = "/".join(str(p) for p in error.absolute_path) or "(root)"
                        fail(f"{Path(service_uri).name}: {label} example '{name}' at {location}: {error.message}")
    return checked


def check_operation_ids(name: str, doc: dict, docs: dict[str, dict], service_uri: str) -> None:
    seen: dict[str, str] = {}
    for path, raw_item in (doc.get("paths") or {}).items():
        item, _, _ = resolve_path_item(raw_item, service_uri, docs)
        for method, operation in item.items():
            if method in HTTP_METHODS:
                op_id = operation.get("operationId")
                if not op_id:
                    fail(f"{name}: {method.upper()} {path} has no operationId")
                elif op_id in seen:
                    fail(f"{name}: operationId {op_id} used by {seen[op_id]} and {method.upper()} {path}")
                else:
                    seen[op_id] = f"{method.upper()} {path}"


def main() -> int:
    files = sorted(OPENAPI_DIR.glob("*.v1.yaml"))
    docs = {f.resolve().as_uri(): load_yaml(f) for f in files}
    registry = build_registry(docs)

    print("OpenAPI documents")
    total_examples = 0
    for f in files:
        uri = f.resolve().as_uri()
        try:
            spec, base_uri = read_from_filename(str(f))
            validate(spec, base_uri=base_uri)
        except Exception as exc:  # noqa: BLE001 - report every validator error type
            fail(f"{f.name}: invalid OpenAPI: {str(exc).splitlines()[0]}")
            continue
        before = len(failures)
        check_operation_ids(f.name, docs[uri], docs, uri)
        count = check_examples(uri, docs[uri], docs, registry)
        total_examples += count
        if len(failures) == before:
            print(f"  ok   {f.name} ({count} examples)")

    print("Event schemas")
    for f in sorted(EVENTS_DIR.glob("*.schema.json")):
        try:
            Draft202012Validator.check_schema(json.loads(f.read_text()))
            print(f"  ok   {f.name}")
        except Exception as exc:  # noqa: BLE001
            fail(f"{f.name}: {exc}")

    print("Dataset mappings")
    mapping_schema = json.loads((MAPPINGS_DIR / "dataset-mapping.schema.json").read_text())
    Draft202012Validator.check_schema(mapping_schema)
    mapping_validator = Draft202012Validator(mapping_schema)
    for f in sorted(MAPPINGS_DIR.glob("*.yaml")):
        errors = sorted(mapping_validator.iter_errors(load_yaml(f)), key=lambda e: list(e.path))
        for error in errors[:10]:
            location = "/".join(str(p) for p in error.absolute_path) or "(root)"
            fail(f"{f.name} at {location}: {error.message}")
        if not errors:
            print(f"  ok   {f.name}")

    print(f"\n{len(files)} OpenAPI files, {total_examples} examples checked, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

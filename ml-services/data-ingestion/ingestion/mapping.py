"""Mapping validation: the shared JSON Schema plus checks that need the point-type
registry and the actual files (columns present, units convertible)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import yaml
from jsonschema import Draft202012Validator

from bm_common import points
from bm_common.settings import ServiceSettings, get_settings


@lru_cache
def _schema_validator() -> Draft202012Validator:
    path = get_settings().repo_root / "contracts" / "dataset-mappings" / "dataset-mapping.schema.json"
    return Draft202012Validator(json.loads(path.read_text()))


def load_mapping_file(relative_path: str, settings: ServiceSettings | None = None) -> dict[str, Any]:
    s = settings or get_settings()
    path = s.resolve_data_path(relative_path)
    if not str(path).startswith(str((s.repo_root / "contracts" / "dataset-mappings").resolve())):
        raise ValueError("mapping_ref must point into contracts/dataset-mappings/")
    return yaml.safe_load(path.read_text())


@dataclass
class Validation:
    """contracts/openapi/data-ingestion.v1.yaml#/components/schemas/MappingValidation"""
    errors: list[dict[str, str]] = field(default_factory=list)
    detected_columns: int | None = None
    mapped_columns: int | None = None
    ignored_columns: int | None = None
    unmapped_columns: list[str] = field(default_factory=list)
    unit_problems: list[dict[str, str]] = field(default_factory=list)
    derived_capabilities: dict[str, str] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return not self.errors and not self.unit_problems

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"valid": self.valid, "errors": self.errors,
                               "unmapped_columns": self.unmapped_columns, "unit_problems": self.unit_problems,
                               "derived_capabilities": self.derived_capabilities}
        for k in ("detected_columns", "mapped_columns", "ignored_columns"):
            if getattr(self, k) is not None:
                out[k] = getattr(self, k)
        return out


def validate(mapping: dict[str, Any], settings: ServiceSettings | None = None, check_files: bool = True) -> Validation:
    from ingestion.adapters import get_adapter  # local import: adapters import this module

    result = Validation()
    for err in sorted(_schema_validator().iter_errors(mapping), key=lambda e: list(e.absolute_path)):
        path = "$" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in err.absolute_path)
        result.errors.append({"path": path, "message": err.message})
    if result.errors:
        return result

    adapter_type = mapping["adapter"]["type"]
    survey = adapter_type == "survey_rows"
    zone_ids = {z["id"] for z in mapping.get("zones", [])}
    entity_zones = set((mapping["adapter"].get("entity_zones") or {}).values())

    for i, p in enumerate(mapping["points"]):
        if p.get("zone") and p["zone"] not in zone_ids:
            result.errors.append({"path": f"$.points[{i}].zone", "message": f"zone '{p['zone']}' is not declared"})
        if survey:
            continue  # survey fields are record keys, not canonical point types
        if p["point_type"] not in points.POINT_TYPES:
            result.errors.append({"path": f"$.points[{i}].point_type",
                                  "message": f"unknown point type '{p['point_type']}'"})
        elif not points.can_convert(p["unit"], p["point_type"]):
            result.unit_problems.append({"column": p["column"], "message":
                                         f"cannot convert '{p['unit']}' to '{points.canonical_unit(p['point_type'])}'"})
    for z in entity_zones - zone_ids:
        result.errors.append({"path": "$.adapter.entity_zones", "message": f"zone '{z}' is not declared"})

    # Capabilities provided by the mapped points; synthetic ones by type name.
    for p in mapping["points"]:
        cap = None if survey else points.capability_of(p["point_type"])
        if cap and cap not in result.derived_capabilities:
            result.derived_capabilities[cap] = "SYNTHETIC" if cap == "occupancy_synthetic" else "MEASURED"
    if survey:
        result.derived_capabilities["comfort_votes"] = "MEASURED"
    if adapter_type == "scenario_runs":
        result.derived_capabilities["fault_labels"] = "MEASURED"
    for cap, status in mapping.get("capabilities", {}).items():
        if status in ("MEASURED", "SYNTHETIC") and cap not in result.derived_capabilities \
                and cap not in ("comfort_votes", "fault_labels", "tariff", "carbon_intensity", "holidays"):
            result.errors.append({"path": f"$.capabilities.{cap}",
                                  "message": f"declared {status} but no mapped point provides it"})

    if check_files:
        try:
            columns = get_adapter(adapter_type).columns(mapping, settings or get_settings())
        except (FileNotFoundError, ValueError, KeyError) as exc:
            result.errors.append({"path": "$.adapter.files", "message": str(exc)})
            return result
        ignore = [re.compile(r) for r in mapping["adapter"].get("ignore_columns_matching", [])]
        ts_col = mapping["adapter"].get("timestamp_column")
        mapped = {p["column"] for p in mapping["points"]}
        quality_cols = {r["when_column"] for r in mapping.get("quality", {}).get("rules", [])}
        result.detected_columns = len(columns)
        result.mapped_columns = len(mapped & set(columns))
        result.ignored_columns = sum(1 for c in columns if any(r.search(c) for r in ignore))
        result.unmapped_columns = sorted(c for c in columns if c not in mapped and c != ts_col
                                         and c not in quality_cols and not any(r.search(c) for r in ignore)
                                         and c.strip() != "")
        for i, p in enumerate(mapping["points"]):
            if p["column"] not in columns:
                result.errors.append({"path": f"$.points[{i}].column", "message": f"column '{p['column']}' not found in files"})
        for c in quality_cols - set(columns):
            result.errors.append({"path": "$.quality.rules", "message": f"quality column '{c}' not found in files"})
    return result

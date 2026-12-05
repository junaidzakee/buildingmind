"""Adapter interface and helpers shared by adapters."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from bm_common.settings import ServiceSettings


@dataclass
class EntityFrame:
    """Rows from one source unit (a file, or one entity's file), indexed by UTC time."""
    df: pd.DataFrame
    source: str
    entity: str | None = None
    zone: str | None = None  # zone for points that do not name one (per-entity data)


@dataclass
class Run:
    """One labelled run (scenario_runs)."""
    run_id: str
    label: str
    severity: str | None
    fault_free: bool
    df: pd.DataFrame
    source: str


class Adapter:
    type: ClassVar[str]
    kind: ClassVar[str]  # timeseries | survey | runs
    description: ClassVar[str]
    options: ClassVar[dict[str, Any]] = {}

    def columns(self, mapping: dict[str, Any], settings: ServiceSettings) -> list[str]:
        raise NotImplementedError

    def frames(self, mapping: dict[str, Any], settings: ServiceSettings) -> Iterator[EntityFrame]:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"type": self.type, "description": self.description,
                "options_schema": {"type": "object", "properties": self.options}}


def resolve_files(pattern: str, settings: ServiceSettings) -> list[Path]:
    """Expands a repository-relative path or glob; every match must stay inside the repository."""
    root = settings.repo_root.resolve()
    if any(ch in pattern for ch in "*?["):
        matches = sorted(p.resolve() for p in root.glob(pattern))
    else:
        matches = [settings.resolve_data_path(pattern)]
    matches = [m for m in matches if root in m.parents]
    if not matches or not all(m.is_file() for m in matches):
        raise FileNotFoundError(f"no files match '{pattern}'")
    return matches


def read_header(path: Path, delimiter: str = ",", skip_rows: int = 0) -> list[str]:
    return list(pd.read_csv(path, sep=delimiter, skiprows=skip_rows, nrows=0).columns)


def time_options(mapping: dict[str, Any]) -> tuple[str, str | None, str]:
    a = mapping["adapter"]
    return a["timestamp_column"], a.get("timestamp_format"), mapping["dataset"]["timezone"]

"""per_entity_csv: one file per room/zone (ROBOD). The entity is taken from the file name
with `entity_from` (first regex group) and mapped to a zone with `entity_zones`. Points
without an explicit zone are created once per entity, in that entity's zone."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import pandas as pd

from bm_common.settings import ServiceSettings
from ingestion.adapters.base import Adapter, EntityFrame, read_header, resolve_files, time_options
from ingestion.timeutil import to_utc


class PerEntityCsv(Adapter):
    type = "per_entity_csv"
    kind = "timeseries"
    description = "One file per room or zone; entity from the file name, mapped to a zone"
    options = {
        "files": {"type": "string"},
        "entity_from": {"type": "string", "description": "Regex with one group applied to the file name"},
        "entity_zones": {"type": "object", "additionalProperties": {"type": "string"}},
        "timestamp_column": {"type": "string"},
        "timestamp_format": {"type": "string"},
        "delimiter": {"type": "string", "maxLength": 1},
    }

    def _entities(self, mapping: dict[str, Any], settings: ServiceSettings):
        a = mapping["adapter"]
        pattern = re.compile(a["entity_from"])
        zones = a.get("entity_zones", {})
        for f in resolve_files(a["files"], settings):
            m = pattern.search(f.name)
            if not m:
                raise ValueError(f"entity_from does not match file '{f.name}'")
            entity = m.group(1)
            if entity not in zones:
                raise ValueError(f"entity '{entity}' from '{f.name}' has no entry in entity_zones")
            yield f, entity, zones[entity]

    def columns(self, mapping: dict[str, Any], settings: ServiceSettings) -> list[str]:
        cols: list[str] = []
        for f, _, _ in self._entities(mapping, settings):
            for c in read_header(f, mapping["adapter"].get("delimiter", ",")):
                if c not in cols:
                    cols.append(c)
        return cols

    def frames(self, mapping: dict[str, Any], settings: ServiceSettings) -> Iterator[EntityFrame]:
        ts_col, fmt, tz = time_options(mapping)
        for f, entity, zone in self._entities(mapping, settings):
            df = pd.read_csv(f, sep=mapping["adapter"].get("delimiter", ","), dtype={ts_col: "string"},
                             low_memory=False)
            df.index = to_utc(df[ts_col], tz, fmt)
            df = df[df.index.notna()]
            df = df[~df.index.duplicated(keep="first")].sort_index()
            yield EntityFrame(df=df, source=f.name, entity=entity, zone=zone)

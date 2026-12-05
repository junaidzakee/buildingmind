"""wide_csv: one timestamp column and one column per sensor (NEST prepared and raw files,
Open-Meteo exports). Several files are concatenated; duplicate timestamps keep the first."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pandas as pd

from bm_common.settings import ServiceSettings
from ingestion.adapters.base import Adapter, EntityFrame, read_header, resolve_files, time_options
from ingestion.timeutil import to_utc


class WideCsv(Adapter):
    type = "wide_csv"
    kind = "timeseries"
    description = "One timestamp column, one column per sensor; one or more files concatenated in time"
    options = {
        "files": {"type": "string", "description": "Repository-relative path or glob"},
        "timestamp_column": {"type": "string"},
        "timestamp_format": {"type": "string"},
        "delimiter": {"type": "string", "maxLength": 1},
        "skip_rows": {"type": "integer", "minimum": 0, "description": "Lines before the header row"},
    }

    def columns(self, mapping: dict[str, Any], settings: ServiceSettings) -> list[str]:
        a = mapping["adapter"]
        cols: list[str] = []
        for f in resolve_files(a["files"], settings):
            for c in read_header(f, a.get("delimiter", ","), a.get("skip_rows", 0)):
                if c not in cols:
                    cols.append(c)
        return cols

    def frames(self, mapping: dict[str, Any], settings: ServiceSettings) -> Iterator[EntityFrame]:
        a = mapping["adapter"]
        ts_col, fmt, tz = time_options(mapping)
        parts = []
        for f in resolve_files(a["files"], settings):
            df = pd.read_csv(f, sep=a.get("delimiter", ","), skiprows=a.get("skip_rows", 0),
                             dtype={ts_col: "string"}, low_memory=False)
            df.index = to_utc(df[ts_col], tz, fmt)
            parts.append(df[df.index.notna()])
        df = pd.concat(parts) if len(parts) > 1 else parts[0]
        df = df[~df.index.duplicated(keep="first")].sort_index()
        yield EntityFrame(df=df, source=a["files"])

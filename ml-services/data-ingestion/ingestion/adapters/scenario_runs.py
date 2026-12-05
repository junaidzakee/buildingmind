"""scenario_runs: one file per labelled run (LBNL fault-detection data). Files may sit in
a zip archive (read in place, never unpacked). The run label and severity come from the
file name via `label_from` (named groups `label`, optional `severity`)."""

from __future__ import annotations

import fnmatch
import re
import zipfile
from collections.abc import Iterator
from typing import Any

import pandas as pd

from bm_common.settings import ServiceSettings
from ingestion.adapters.base import Adapter, Run, resolve_files, time_options
from ingestion.timeutil import to_utc


def snake(text: str) -> str:
    text = re.sub(r"\+(?=\d)", "plus", text)
    text = re.sub(r"(?<![A-Za-z0-9])-(?=\d)|(?<=_)-(?=\d)", "minus", text)
    text = text.replace("%", "pct")
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", text)
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


class ScenarioRuns(Adapter):
    type = "scenario_runs"
    kind = "runs"
    description = "One file per labelled run, optionally inside a zip archive; label and severity from the file name"
    options = {
        "files": {"type": "string", "description": "Zip archive or glob of run files"},
        "member_glob": {"type": "string", "description": "Glob of run files inside the archive"},
        "label_from": {"type": "string", "description": "Regex with named groups label and optional severity"},
        "fault_free_label": {"type": "string"},
        "timestamp_column": {"type": "string"},
        "timestamp_format": {"type": "string"},
    }

    def _members(self, mapping: dict[str, Any], settings: ServiceSettings):
        a = mapping["adapter"]
        for path in resolve_files(a["files"], settings):
            if zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as zf:
                    names = sorted(n for n in zf.namelist()
                                   if not n.endswith("/") and fnmatch.fnmatch(n, a.get("member_glob", "*.csv")))
                for name in names:
                    yield path, name
            else:
                yield path, None

    @staticmethod
    def _read(path, member, **kwargs) -> pd.DataFrame:
        if member is None:
            return pd.read_csv(path, **kwargs)
        with zipfile.ZipFile(path) as zf, zf.open(member) as fh:
            return pd.read_csv(fh, **kwargs)

    def columns(self, mapping: dict[str, Any], settings: ServiceSettings) -> list[str]:
        for path, member in self._members(mapping, settings):
            return list(self._read(path, member, nrows=0).columns)
        raise FileNotFoundError("no run files found")

    def runs(self, mapping: dict[str, Any], settings: ServiceSettings) -> Iterator[Run]:
        a = mapping["adapter"]
        pattern = re.compile(a["label_from"])
        free_label = a.get("fault_free_label", "FaultFree")
        ts_col, fmt, tz = time_options(mapping)
        for path, member in self._members(mapping, settings):
            name = (member or path.name).rsplit("/", 1)[-1]
            m = pattern.search(name)
            if not m:
                raise ValueError(f"label_from does not match '{name}'")
            label_raw = m.group("label")
            severity = m.groupdict().get("severity")
            df = self._read(path, member, dtype={ts_col: "string"}, low_memory=False)
            df.index = to_utc(df[ts_col], tz, fmt)
            df = df[df.index.notna()]
            df = df[~df.index.duplicated(keep="first")].sort_index()
            run_id = snake(name.rsplit(".", 1)[0])
            yield Run(run_id=run_id, label=snake(label_raw), severity=severity, fault_free=label_raw == free_label,
                      df=df, source=name)

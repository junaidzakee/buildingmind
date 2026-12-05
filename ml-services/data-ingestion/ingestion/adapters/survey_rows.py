"""survey_rows: non-time-series records (ASHRAE Global Thermal Comfort DB II). Each row
becomes one JSON record in occ.comfort_survey, keyed by the mapping's field names
(`point_type` of each point), converted to canonical units where the field is a known
point type."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from bm_common import points
from bm_common.settings import ServiceSettings
from ingestion.adapters.base import Adapter, read_header, resolve_files


class SurveyRows(Adapter):
    type = "survey_rows"
    kind = "survey"
    description = "One record per row (comfort surveys); stored as JSON records with canonical field names"
    options = {"files": {"type": "string"}, "delimiter": {"type": "string", "maxLength": 1}}

    def columns(self, mapping: dict[str, Any], settings: ServiceSettings) -> list[str]:
        cols: list[str] = []
        for f in resolve_files(mapping["adapter"]["files"], settings):
            cols += [c for c in read_header(f, mapping["adapter"].get("delimiter", ",")) if c not in cols]
        return cols

    def records(self, mapping: dict[str, Any], settings: ServiceSettings) -> pd.DataFrame:
        frames = [pd.read_csv(f, sep=mapping["adapter"].get("delimiter", ","), low_memory=False)
                  for f in resolve_files(mapping["adapter"]["files"], settings)]
        raw = pd.concat(frames, ignore_index=True)
        out = pd.DataFrame(index=raw.index)
        for p in mapping["points"]:
            col = raw[p["column"]]
            if p["point_type"] in points.POINT_TYPES:
                col = points.convert(pd.to_numeric(col, errors="coerce"), p["unit"], p["point_type"])
            elif p.get("unit") not in (None, "text"):
                col = pd.to_numeric(col, errors="coerce")
            out[p["point_type"]] = col
        return out.replace({np.nan: None})

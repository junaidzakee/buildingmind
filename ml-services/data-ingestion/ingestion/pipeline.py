"""Turns one source column into a canonical series: transform, unit conversion,
quality codes, plausibility, and resampling to the canonical step (UTC, SI)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from bm_common import points

MEASURED, GAP_FILLED, SYNTHETIC, OUTLIER, OUT_OF_RANGE = 0, 1, 2, 3, 4


@dataclass
class CanonicalSeries:
    point_type: str
    column: str
    zone: str | None
    kind: str
    frame: pd.DataFrame  # index: UTC bucket start; columns: value (float), quality (int)


def quality_codes(df: pd.DataFrame, column: str, mapping: dict[str, Any]) -> np.ndarray:
    q = np.zeros(len(df), dtype=np.int16)
    for rule in mapping.get("quality", {}).get("rules", []):
        targets = rule["apply_to"]
        if targets != "all" and column not in targets:
            continue
        if rule["when_column"] not in df.columns:
            continue  # e.g. a per-entity file without this flag column
        flag = pd.to_numeric(df[rule["when_column"]], errors="coerce").eq(rule["equals"]).to_numpy()
        q = np.where(flag, np.maximum(q, rule["quality"]), q)
    return q


def canonicalise(df: pd.DataFrame, point: dict[str, Any], mapping: dict[str, Any], zone: str | None) -> CanonicalSeries:
    """df is indexed by UTC timestamps (NaT already removed)."""
    ptype = point["point_type"]
    values = pd.to_numeric(df[point["column"]], errors="coerce").astype("float64")
    t = point.get("transform") or {}
    values = values * t.get("scale", 1.0) + t.get("offset", 0.0)
    values = values * t.get("sign", 1)
    values = points.convert(values, point["unit"], ptype)

    quality = quality_codes(df, point["column"], mapping)
    lo_hi = mapping.get("quality", {}).get("plausible_ranges", {}).get(ptype)
    if lo_hi is not None:
        outside = ((values < lo_hi[0]) | (values > lo_hi[1])).to_numpy()
        quality = np.where(outside, np.maximum(quality, OUT_OF_RANGE), quality)

    frame = pd.DataFrame({"value": values.to_numpy(), "quality": quality}, index=df.index)
    frame = frame[frame["value"].notna()]
    frame = resample(frame, mapping, ptype)
    return CanonicalSeries(ptype, point["column"], zone, point["kind"], frame)


def resample(frame: pd.DataFrame, mapping: dict[str, Any], point_type: str) -> pd.DataFrame:
    step = mapping["resample"]["step_min"]
    aggregations = mapping["resample"].get("aggregation", {})
    how = aggregations.get(point_type) or aggregations.get("default") or points.POINT_TYPES[point_type].aggregation
    if frame.empty:
        return frame
    grouped = frame.resample(f"{step}min", origin="epoch", label="left", closed="left")
    out = pd.DataFrame({"value": grouped["value"].agg(how), "quality": grouped["quality"].max(),
                        "n": grouped["value"].count()})
    # Keep only buckets that had observations: 'sum' of an empty bucket is 0, not missing.
    out = out[(out["n"] > 0) & out["value"].notna()].drop(columns="n")
    out["quality"] = out["quality"].astype("int16")
    return out

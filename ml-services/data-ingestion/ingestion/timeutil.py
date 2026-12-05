"""Timestamp parsing to UTC, including local-time data with mislabelled DST hours.

Some sources (the NEST files) store Swiss local time on a regular grid with no gap in
spring and no repeat in autumn. For such data: the non-existent spring hour is
dropped, and the single copy of the ambiguous autumn hour is read as its first (DST)
occurrence, leaving a one-hour gap after it. See data/external/README.md, Time zones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_utc(raw: pd.Series, timezone: str, fmt: str | None = None) -> pd.DatetimeIndex:
    """Parses timestamps and returns a UTC DatetimeIndex. Unparseable or non-existent times become NaT."""
    values = raw.astype("string")
    has_offset = values.str.contains(r"(?:[+-]\d\d:?\d\d|Z)\s*$", regex=True, na=False)
    if has_offset.all():
        return pd.DatetimeIndex(pd.to_datetime(values, format=fmt, utc=True, errors="coerce"))
    if has_offset.any():
        raise ValueError("timestamps mix values with and without UTC offsets")

    naive = pd.DatetimeIndex(pd.to_datetime(values, format=fmt, errors="coerce"))
    if timezone.upper() == "UTC":
        return naive.tz_localize("UTC")
    local = naive.tz_localize(timezone, ambiguous=np.ones(len(naive), dtype=bool), nonexistent="NaT")
    return local.tz_convert("UTC")

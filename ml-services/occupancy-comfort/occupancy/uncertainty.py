"""Uncertainty of a mean difference when rows of one day depend on each other: whole days are resampled."""

from __future__ import annotations

import numpy as np
import pandas as pd


def day_bootstrap(differences: dict[int, pd.Series], draws: int = 5000, seed: int = 0) -> tuple[float, float | None, float | None]:
    """differences: horizon -> one value per row, indexed by the row's day. Returns the mean over
    rows, averaged over the horizons, and its 95% interval over resampled days (the same days for
    every horizon). With fewer than two days there is no interval. Few days mean a rough interval."""
    days = sorted(set().union(*(s.index for s in differences.values())))
    grouped = [s.groupby(level=0).agg(["sum", "count"]).reindex(days, fill_value=0) for s in differences.values()]
    total = np.column_stack([g["sum"] for g in grouped]).astype(float)      # days x horizons
    rows = np.column_stack([g["count"] for g in grouped]).astype(float)
    mean = float((total.sum(axis=0) / rows.sum(axis=0)).mean())
    if len(days) < 2:
        return mean, None, None
    weights = np.random.default_rng(seed).multinomial(len(days), np.full(len(days), 1 / len(days)), size=draws)
    with np.errstate(invalid="ignore"):
        means = ((weights @ total) / (weights @ rows)).mean(axis=1)
    low, high = np.nanquantile(means, [0.025, 0.975])
    return mean, float(low), float(high)

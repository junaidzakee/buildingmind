"""Request validation helpers: malformed input becomes 400 VALIDATION_FAILED with field errors,
never an unhandled exception."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from bm_common.problems import ApiError

Errors = list[dict[str, str]]


def utc_time(value: Any, field: str, errors: Errors, required: bool = True) -> pd.Timestamp | None:
    """ISO 8601 date-time with an explicit offset ('Z' or '+hh:mm'), returned as UTC. Naive times
    are refused: guessing a zone would silently shift results by hours."""
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value:
        errors.append({"field": field, "message": "required ISO 8601 date-time string with offset"})
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        errors.append({"field": field, "message": "not an ISO 8601 date-time"})
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        errors.append({"field": field, "message": "needs a UTC offset, e.g. '2021-10-05T09:00:00Z'"})
        return None
    return pd.Timestamp(parsed).tz_convert("UTC")


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value  # not NaN


def int_list(value: Any, field: str, allowed: tuple[int, ...], errors: Errors) -> list[int] | None:
    if (not isinstance(value, list) or not value
            or any(isinstance(h, bool) or not isinstance(h, int) or h not in allowed for h in value)):
        errors.append({"field": field, "message": f"non-empty list of integers from {list(allowed)}"})
        return None
    if len(set(value)) != len(value):
        errors.append({"field": field, "message": "no duplicates"})
        return None
    return value


def str_list(value: Any, field: str, errors: Errors, max_items: int = 1000) -> list[str] | None:
    if (not isinstance(value, list) or not value or len(value) > max_items
            or not all(isinstance(v, str) and v for v in value)):
        errors.append({"field": field, "message": f"non-empty list of up to {max_items} strings"})
        return None
    if len(set(value)) != len(value):
        errors.append({"field": field, "message": "no duplicates"})
        return None
    return value


def number(value: Any, field: str, errors: Errors, *, integer: bool = False, low: float | None = None,
           high: float | None = None, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    ok = is_number(value) and (not integer or float(value).is_integer())
    if not ok or (low is not None and value < low) or (high is not None and value > high):
        kind = "integer" if integer else "number"
        bounds = (f" >= {low}" if low is not None else "") + (f" and <= {high}" if high is not None else "")
        errors.append({"field": field, "message": f"{kind}{bounds}" + (" or null" if nullable else "")})


def raise_if(errors: Errors, title: str = "Invalid request") -> None:
    if errors:
        raise ApiError("VALIDATION_FAILED", title, errors=errors)

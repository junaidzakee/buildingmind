"""Request validation: every malformed input becomes 400 VALIDATION_FAILED with field errors,
never an unhandled exception (review finding H1)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from bm_common.problems import ApiError

Errors = list[dict[str, str]]


def utc_time(value: Any, field: str, errors: Errors) -> pd.Timestamp | None:
    """ISO 8601 date-time with an explicit offset ('Z' or '+hh:mm'), as UTC. Naive times are
    refused: guessing a zone would silently shift a forecast by hours."""
    if not isinstance(value, str) or not value:
        errors.append({"field": field, "message": "required ISO 8601 date-time string with offset"})
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        errors.append({"field": field, "message": "not an ISO 8601 date-time"})
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        errors.append({"field": field, "message": "needs a UTC offset, e.g. '2022-07-15T08:00:00Z'"})
        return None
    return pd.Timestamp(parsed).tz_convert("UTC")


def int_list(value: Any, field: str, allowed: tuple[int, ...], errors: Errors) -> list[int] | None:
    if (not isinstance(value, list) or not value
            or any(isinstance(h, bool) or not isinstance(h, int) or h not in allowed for h in value)):
        errors.append({"field": field, "message": f"non-empty list of integers from {list(allowed)}"})
        return None
    if len(set(value)) != len(value):
        errors.append({"field": field, "message": "no duplicates"})
        return None
    return value


def optional(body: dict[str, Any], field: str, kind: type, errors: Errors) -> None:
    value = body.get(field)
    if value is None:
        return
    if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
        errors.append({"field": field, "message": f"must be {kind.__name__} or null"})


def number(value: Any, field: str, errors: Errors, *, integer: bool, low: float, high: float | None = None) -> None:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and (not integer or float(value).is_integer())
    if not ok or value < low or (high is not None and value > high):
        kind = "integer" if integer else "number"
        errors.append({"field": field, "message": f"{kind} >= {low}" + (f" and <= {high}" if high is not None else "")})


def raise_if(errors: Errors, title: str = "Invalid request") -> None:
    if errors:
        raise ApiError("VALIDATION_FAILED", title, errors=errors)

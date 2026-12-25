"""S2 follows the shared definition of 'occupied' (contracts/README.md) on every shared case."""

from __future__ import annotations

import json

import numpy as np
import pytest

from occupancy import features
from tests.conftest import REPO
from tests.test_occupancy_comfort import _frame

CASES = json.loads((REPO / "contracts/test-fixtures/occupied.v1.json").read_text())["cases"]


def occupied(cases: list[dict]) -> list[bool | None]:
    frame = _frame(**{c: [np.nan if case[c] is None else case[c] for case in cases]
                      for c in ("occupancy_count", "occupancy_presence")})
    return [None if np.isnan(v) else bool(v) for v in features.occupied(frame)[0]]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_s2_follows_the_shared_definition(case):
    assert occupied([case]) == [case["occupied"]]


def test_s2_decides_step_by_step():
    """All cases as consecutive steps of one zone: a count elsewhere in the window changes nothing."""
    assert occupied(CASES) == [c["occupied"] for c in CASES]

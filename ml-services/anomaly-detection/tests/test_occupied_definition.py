"""S3 against the shared cases for 'occupied' (contracts/README.md, contracts/test-fixtures/).

S3 decides per zone and window, not per step: if the zone has any count in the window, only the count
is used. The tests document that behaviour as it is; the models in use were trained on it."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bm_common import db
from tests.conftest import REPO

CASES = json.loads((REPO / "contracts/test-fixtures/occupied.v1.json").read_text())["cases"]
START = pd.Timestamp("2022-01-10T00:00:00Z")
KNOWN_DIFFERENCE = "count missing with presence 1"


def s3_occupied(admin, cases: list[dict]) -> list[bool | None]:
    """The cases as consecutive steps of one zone with a light meter, read through load_scopes."""
    from anomaly.data import building_info, load_scopes
    admin.execute("INSERT INTO core.building (id, name, timezone) VALUES ('b-occ', 'Occupied cases', 'UTC')")
    admin.execute("INSERT INTO core.zone (id, building_id, code) VALUES ('z-occ', 'b-occ', 'occ')")
    steps = pd.date_range(START, periods=len(cases), freq="15min")
    try:
        for ptype in ("lighting_power", "occupancy_count", "occupancy_presence"):
            pid = admin.execute("""INSERT INTO core.point (building_id, zone_id, dataset_id, point_type, unit, kind, source_column)
                                   VALUES ('b-occ', 'z-occ', 'robodsyn', %s, 'x', 'sensor', %s) RETURNING id""",
                                (ptype, ptype)).fetchone()[0]
            for ts, case in zip(steps, cases):
                value = 0.1 if ptype == "lighting_power" else case[ptype]
                if value is not None:
                    admin.execute("INSERT INTO ts.observation (point_id, ts, value, quality) VALUES (%s, %s, %s, 0)",
                                  (pid, ts.to_pydatetime(), value))
        with db.connect() as conn:
            scope, = load_scopes(conn, building_info(conn, "b-occ"), START, steps[-1] + pd.Timedelta(minutes=15))
    finally:
        admin.execute("DELETE FROM ts.observation WHERE point_id IN (SELECT id FROM core.point WHERE building_id = 'b-occ')")
        for table in ("point", "zone"):
            admin.execute(f"DELETE FROM core.{table} WHERE building_id = 'b-occ'")
        admin.execute("DELETE FROM core.building WHERE id = 'b-occ'")
    values = scope.frame["occupied"] if "occupied" in scope.frame else pd.Series(np.nan, index=steps)
    return [None if np.isnan(v) else bool(v) for v in values]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_s3_agrees_when_the_zone_has_one_kind_of_occupancy_data(env, case):
    """Each case alone in its window: S3 falls back to presence, because no count exists at all."""
    assert s3_occupied(env, [case]) == [case["occupied"]]


def test_known_difference_s3_ignores_presence_at_a_count_gap(env):
    """KNOWN DIFFERENCE from the shared definition: with a count elsewhere in the window, a step
    without a count is unknown to S3 even when presence says someone was there."""
    found = dict(zip([c["name"] for c in CASES], s3_occupied(env, CASES)))
    shared = {c["name"]: c["occupied"] for c in CASES}
    # presence 0.33 is also a step without a count here, so it is the same difference
    assert {name for name in shared if found[name] != shared[name]} == {KNOWN_DIFFERENCE, "presence 0.33"}
    assert found[KNOWN_DIFFERENCE] is None and shared[KNOWN_DIFFERENCE] is True
    assert found["presence 0.33"] is None

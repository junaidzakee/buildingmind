"""M3 stage 2b.3: temporal split policy (twin.scenario_split). Pure; synthetic split dates only.

The split is the synthetic one of tests/conftest.py (train 2022-01-01..03-02, validation ..03-23, test
..04-13). These tests check software behaviour; they say nothing about model or intervention accuracy.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from bm_common.problems import ApiError
from tests.conftest import SPLIT
from twin import scenario_split as s

D = timedelta(minutes=15)
A_TR, B_TR = pd.Timestamp(SPLIT["train"]["start"]), pd.Timestamp(SPLIT["train"]["end"])
A_TE = pd.Timestamp(SPLIT["test"]["start"])
WINDOWS = s.parse_split(SPLIT)
DATES = {"field": "start", "message": "not permitted by the split policy"}
CONFIG = {"field": "building_id", "message": "no consistent train/validation/test split"}


def _t(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone(timezone.utc)


def _admit(start: str, steps: int = 96, windows=WINDOWS):
    return s.admit(windows, s.read_window(_t(start), steps))


def _refused(exc: pytest.ExceptionInfo, entry: dict) -> None:
    e = exc.value
    assert type(e) is ApiError and e.code == "VALIDATION_FAILED" and e.status == 400
    assert e.detail == "Invalid scenario request" and e.errors == [entry] and e.extra == {}


# ---------------------------------------------------------------- constants and decisions

def test_constants_equal_the_frozen_values():
    from twin import STEP_MIN, data, rc, scenario_inputs, scenario_request, scenario_timeline
    assert s.STEP == timedelta(minutes=STEP_MIN)
    assert s.LOOKBACK_STEPS * s.STEP == data.LOOKBACK
    assert s.MAX_STEPS == scenario_request.HORIZON_MIN[1] // STEP_MIN
    assert s.INVALID == scenario_request.INVALID
    assert scenario_inputs.WARMUP_STEPS == rc.WARMUP
    assert scenario_inputs.KINDS == scenario_timeline.SUPPORTED_KINDS


def test_recorded_decisions():
    assert s.OPTION == "A" and s.PERMITTED_SPLITS == ("train",)
    assert s.TARGET_ROW == "structural_nan" and s.PRE_TRAIN_CONTEXT == "allow"


def test_option_a_has_no_validation_flag():
    for fn in (s.admit,):
        assert "allow_validation" not in inspect.signature(fn).parameters
    rw = s.read_window(_t("2022-02-01T00:00:00Z"), 4)
    for flag in (False, True):
        with pytest.raises(TypeError):
            s.admit(WINDOWS, rw, allow_validation=flag)
    assert _admit("2022-02-01T00:00:00Z").validation_flag is None


# ---------------------------------------------------------------- the policy matrix (H = 96, T2)

ACCEPT = ["2022-02-28T23:45:00Z", "2022-03-01T00:00:00Z", "2022-01-03T00:00:00Z", "2022-01-06T00:00:00Z",
          "2022-01-05T23:45:00Z", "2022-01-01T00:00:00Z"]
REFUSE = ["2022-03-01T00:15:00Z",                       # straddles train and validation
          "2022-03-02T00:00:00Z", "2022-03-21T23:45:00Z", "2022-03-22T00:00:00Z",   # validation (option A)
          "2022-03-22T00:15:00Z",                       # e > a_te
          "2022-03-23T00:00:00Z", "2022-04-01T00:00:00Z", "2022-04-13T00:00:00Z", "2022-05-01T00:00:00Z",
          "2021-12-31T23:45:00Z", "2021-12-01T00:00:00Z"]  # before a_tr


@pytest.mark.parametrize("start", ACCEPT)
def test_matrix_accepts(start):
    m = _admit(start)
    assert (m.split, m.option, m.validation_flag) == ("train", "A", None)
    assert m.read.read_end <= A_TE and m.read.member_end <= B_TR and m.test_start == A_TE


@pytest.mark.parametrize("start", REFUSE)
def test_matrix_refuses_with_class_b(start):
    with pytest.raises(ApiError) as exc:
        _admit(start)
    _refused(exc, DATES)


def test_membership_end_boundary_one_step_either_side():
    e = B_TR
    for steps in (1, 4, 96, 192):
        start = e - steps * D
        assert s.admit(WINDOWS, s.read_window(start.to_pydatetime(), steps)).split == "train"     # e = b_tr
        assert s.admit(WINDOWS, s.read_window((start - D).to_pydatetime(), steps)).split == "train"
        with pytest.raises(ApiError):
            s.admit(WINDOWS, s.read_window((start + D).to_pydatetime(), steps))                      # e = b_tr + D


def test_membership_start_boundary_one_step_either_side():
    assert _admit("2022-01-01T00:00:00Z", 1).split == "train"
    assert _admit("2022-01-01T00:15:00Z", 1).split == "train"
    with pytest.raises(ApiError):
        _admit("2021-12-31T23:45:00Z", 1)


def test_context_before_training_start_is_allowed_and_never_widens_membership():
    m = _admit("2022-01-03T00:00:00Z")
    assert m.read.context_start == pd.Timestamp("2021-12-29T00:00:00Z") < A_TR      # rule K
    with pytest.raises(ApiError):                                                   # membership still M
        _admit("2021-12-31T23:45:00Z", 1)


def _overlapping(test_start: pd.Timestamp) -> s.SplitWindows:
    """Direct construction (bypassing parse_split's ordering check) so that X is tested on its own."""
    return s.SplitWindows(train=(A_TR, B_TR), validation=(B_TR, B_TR + D), test=(test_start, test_start + D))


@pytest.mark.parametrize("offset, ok", [(-1, False), (0, True), (1, True)])
def test_test_exclusion_is_checked_independently(offset, ok):
    start = pd.Timestamp("2022-02-01T00:00:00Z")
    rw = s.read_window(start.to_pydatetime(), 96)
    windows = _overlapping(rw.read_end + offset * D)       # e_read in {a_te + D, a_te, a_te - D}
    if ok:
        assert s.admit(windows, rw).split == "train"
    else:
        with pytest.raises(ApiError) as exc:
            s.admit(windows, rw)
        _refused(exc, DATES)


def test_read_window_geometry():
    rw = s.read_window(_t("2022-02-10T06:00:00Z"), 8)
    assert rw.context_start == pd.Timestamp("2022-02-05T06:00:00Z")
    assert rw.member_end == rw.read_end == rw.target == pd.Timestamp("2022-02-10T08:00:00Z")
    assert str(rw.start.tz) == "UTC"


def test_read_window_converts_offsets_to_utc():
    local = datetime(2022, 2, 10, 7, 0, tzinfo=timezone(timedelta(hours=1)))
    assert s.read_window(local, 4).start == pd.Timestamp("2022-02-10T06:00:00Z")


@pytest.mark.parametrize("start, steps, exc", [
    ("2022-02-10T06:00:00", 4, ValueError),               # naive
    ("2022-02-10T06:05:00Z", 4, ValueError),              # off the grid
    ("2022-02-10T06:00:30Z", 4, ValueError),
    ("2022-02-10T06:00:00Z", 0, ValueError),
    ("2022-02-10T06:00:00Z", 193, ValueError),
    ("2022-02-10T06:00:00Z", True, TypeError),
    ("2022-02-10T06:00:00Z", 4.0, TypeError),
    ("2022-02-10T06:00:00Z", "4", TypeError),
])
def test_read_window_refuses_misuse(start, steps, exc):
    with pytest.raises(exc):
        s.read_window(datetime.fromisoformat(start.replace("Z", "+00:00")) if "Z" in start
                      else datetime.fromisoformat(start), steps)


@pytest.mark.parametrize("start", ["2022-02-10T06:00:00Z", 1644472800, None, pd.NaT])
def test_read_window_refuses_non_datetime(start):
    with pytest.raises((TypeError, ValueError)):
        s.read_window(start, 4)


def test_admit_type_checks():
    rw = s.read_window(_t("2022-02-01T00:00:00Z"), 4)
    with pytest.raises(TypeError):
        s.admit(SPLIT, rw)
    with pytest.raises(TypeError):
        s.admit(WINDOWS, (rw.start, rw.steps))


# ---------------------------------------------------------------- split parsing and consistency

def test_parse_split_gives_utc_instants():
    w = s.parse_split(SPLIT)
    assert w.train == (A_TR, B_TR) and w.test[0] == A_TE
    assert all(str(t.tz) == "UTC" for n in s.SPLIT_NAMES for t in w.window(n))


def _spelled(fmt) -> dict:
    return {n: {k: fmt(pd.Timestamp(v)) for k, v in SPLIT[n].items()} for n in SPLIT}


def test_same_instants_in_different_notation_are_equal():
    plus = _spelled(lambda t: t.strftime("%Y-%m-%dT%H:%M:%S+00:00"))
    zurich = _spelled(lambda t: t.tz_convert("Europe/Zurich").isoformat())
    assert s.same_split(s.parse_split(SPLIT), s.parse_split(plus))
    assert s.same_split(s.parse_split(SPLIT), s.parse_split(zurich))
    assert s.consistent_split([SPLIT, plus, zurich]) == s.parse_split(SPLIT)


@pytest.mark.parametrize("name", s.SPLIT_NAMES)
@pytest.mark.parametrize("key", ["start", "end"])
def test_a_one_step_difference_at_any_boundary_is_refused(name, key):
    other = json.loads(json.dumps(SPLIT))
    t = pd.Timestamp(other[name][key])
    earlier = (name, key) in {("train", "start"), ("train", "end"), ("validation", "end")}
    other[name][key] = (t - D if earlier else t + D).strftime("%Y-%m-%dT%H:%M:%SZ")   # still well-formed
    parsed = s.parse_split(other)
    assert not s.same_split(s.parse_split(SPLIT), parsed)
    with pytest.raises(ApiError) as exc:
        s.consistent_split([SPLIT, other])
    _refused(exc, CONFIG)


def _mut(path, value=None, delete=False) -> dict:
    out = json.loads(json.dumps(SPLIT))
    node = out
    for p in path[:-1]:
        node = node[p]
    if delete:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return out


MALFORMED = {
    "not a mapping": ["train"],
    "missing split": _mut(["test"], delete=True),
    "extra split": {**SPLIT, "holdout": SPLIT["test"]},
    "missing key": _mut(["train", "end"], delete=True),
    "extra key": _mut(["train", "note"], "x"),
    "no offset": _mut(["train", "start"], "2022-01-01T00:00:00"),
    "not a string": _mut(["train", "start"], 1640995200),
    "null": _mut(["validation", "end"], None),
    "not a date": _mut(["train", "start"], "January 2022"),
    "empty": _mut(["train", "start"], ""),
    "off grid": _mut(["train", "start"], "2022-01-01T00:05:00Z"),       # still ordered: only the grid fails
    "seconds": _mut(["test", "end"], "2022-04-13T00:00:01Z"),
    "microseconds": _mut(["validation", "start"], "2022-03-02T00:00:00.000001Z"),
    "start = end": _mut(["test", "end"], SPLIT["test"]["start"]),
    "start > end": _mut(["train", "end"], "2021-12-01T00:00:00Z"),
    "overlap train/validation": _mut(["train", "end"], "2022-03-03T00:00:00Z"),
    "overlap validation/test": _mut(["validation", "end"], "2022-03-24T00:00:00Z"),
    "unordered": {"train": SPLIT["test"], "validation": SPLIT["validation"], "test": SPLIT["train"]},
    "part not a mapping": _mut(["validation"], "2022-03-02T00:00:00Z"),
}


@pytest.mark.parametrize("name", list(MALFORMED))
def test_malformed_split_is_class_c(name):
    with pytest.raises(ApiError) as exc:
        s.parse_split(MALFORMED[name])
    _refused(exc, CONFIG)
    with pytest.raises(ApiError):
        s.consistent_split([SPLIT, MALFORMED[name]])


def test_no_split_at_all_is_class_c():
    with pytest.raises(ApiError) as exc:
        s.consistent_split([])
    _refused(exc, CONFIG)


def test_parse_split_does_not_modify_its_input():
    raw = json.loads(json.dumps(SPLIT))
    s.parse_split(raw)
    assert raw == SPLIT


def test_same_split_type_checks():
    with pytest.raises(TypeError):
        s.same_split(SPLIT, WINDOWS)


# ---------------------------------------------------------------- errors and isolation

def test_errors_are_fixed_and_fresh():
    a, b = s.dates_refused(), s.dates_refused()
    assert a.errors == b.errors == [DATES] and a.errors is not b.errors and a.errors[0] is not b.errors[0]
    a.errors[0]["message"] = "changed"
    assert s.dates_refused().errors == [DATES]
    assert s.config_refused().errors == [CONFIG]
    for e in (s.dates_refused(), s.config_refused()):
        assert e.detail == "Invalid scenario request" and e.extra == {} and str(e) == e.detail


def test_frozen_results():
    m = _admit("2022-02-01T00:00:00Z")
    for obj, field in ((m, "split"), (m.read, "steps"), (WINDOWS, "train")):
        with pytest.raises((AttributeError, TypeError)):
            setattr(obj, field, None)


def test_split_module_imports_no_database_or_loader():
    code = ("import sys, twin.scenario_split; bad = [m for m in ('psycopg', 'twin.data', 'twin.training', "
            "'twin.evaluation', 'bm_common.registry', 'twin.execution_guard') if m in sys.modules]; print(bad)")
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), str(root.parent / "common")])}
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"

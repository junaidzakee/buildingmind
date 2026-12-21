"""Temporal split policy for historical scenario replay (milestone 3, stage 2b.3; research doc 13.15).

Pure: no database, file, network or model access, and no import of twin.data or psycopg. The input builder
(twin.scenario_inputs) reads the metadata, calls this module, and only then reads observations.

Owner decisions (research doc 13.15, 2026-12-21): D4 option A (scenario membership in the training split
only), the interval semantics below (D-2b3-2), straddling refused (D-2b3-3; implied by option A), context
before the training start allowed (D-2b3-4 = allow, rule K), structural target row T2.

Notation. Step D = 15 min, lookback L = 480 steps (5 days, data.LOOKBACK), horizon H steps (1..192), start
s on the grid. Splits TR = [a_tr, b_tr), VA = [a_va, b_va), TE = [a_te, b_te), half-open UTC instants.

Timestamp classes of one scenario, disjoint and half-open:
- context     C  = [s - L D, s)    past inputs only (warm-up, running mean); never membership;
- membership  Hz = [s, s + H D)    the horizon's input steps;
- target      under T2 none is read: the row at s + H D that the frozen run builder requires is an
              in-memory all-NaN row (scenario_inputs), never an observation and never an outcome.
The read window is R = [s - L D, e_read) with e_read = e_mem = s + H D.

Rules (option A, P = {TR}):
- M  membership: a_tr <= s and e_mem <= b_tr (one split only, so no straddling);
- X  test exclusion, checked on its own: e_read <= a_te;
- K  context may begin before a_tr (D-2b3-4 = allow); it never relaxes M.
Every read t satisfies t < e_read <= b_tr <= a_va <= b_va <= a_te, so no test-year timestamp is read.

Whether enough measured observations exist inside a permitted window is a separate question (class D),
decided by the frozen run builder in scenario_inputs.

Errors raised here are fixed and carry no identifier, value or timestamp:
- class B (dates): 400 VALIDATION_FAILED, errors [{start: "not permitted by the split policy"}];
- class C (split configuration): 400 VALIDATION_FAILED, errors [{building_id: "no consistent
  train/validation/test split"}].
Programming misuse (wrong argument types or values) raises TypeError or ValueError. Option A has no
allow_validation parameter: passing one raises Python's own TypeError before anything runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd

from bm_common.problems import ApiError

STEP = timedelta(minutes=15)                 # twin.STEP_MIN; re-declared (D-2b3-10), equality tested
LOOKBACK_STEPS = 480                         # data.LOOKBACK / STEP (5 days); re-declared, equality tested
MAX_STEPS = 192                              # scenario_request.HORIZON_MIN[1] / 15 (48 h)
SPLIT_NAMES = ("train", "validation", "test")
OPTION = "A"                                 # D4
PERMITTED_SPLITS = ("train",)                # D4 option A
TARGET_ROW = "structural_nan"                # T2
PRE_TRAIN_CONTEXT = "allow"                  # D-2b3-4 (rule K)

INVALID = "Invalid scenario request"         # scenario_request.INVALID; equality tested
DATES_ERROR = ("start", "not permitted by the split policy")
CONFIG_ERROR = ("building_id", "no consistent train/validation/test split")


def dates_refused() -> ApiError:
    """Class B: the dates are not permitted by the split policy."""
    return ApiError("VALIDATION_FAILED", INVALID, [{"field": DATES_ERROR[0], "message": DATES_ERROR[1]}])


def config_refused() -> ApiError:
    """Class C: the building's datasets do not declare one consistent, well-formed split."""
    return ApiError("VALIDATION_FAILED", INVALID, [{"field": CONFIG_ERROR[0], "message": CONFIG_ERROR[1]}])


@dataclass(frozen=True, slots=True)
class SplitWindows:
    """The three splits as half-open UTC instants [start, end), ordered and non-overlapping."""

    train: tuple[pd.Timestamp, pd.Timestamp]
    validation: tuple[pd.Timestamp, pd.Timestamp]
    test: tuple[pd.Timestamp, pd.Timestamp]

    def window(self, name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        return {"train": self.train, "validation": self.validation, "test": self.test}[name]


@dataclass(frozen=True, slots=True)
class ReadWindow:
    """The read window of one scenario: start s, H steps, context [s - L D, s), membership [s, s + H D)."""

    start: pd.Timestamp
    steps: int

    @property
    def context_start(self) -> pd.Timestamp:
        return self.start - LOOKBACK_STEPS * STEP

    @property
    def member_end(self) -> pd.Timestamp:
        """e_mem (T2): the end of the membership interval, exclusive."""
        return self.start + self.steps * STEP

    @property
    def read_end(self) -> pd.Timestamp:
        """e_read: no observation at or after this instant is read (T2: equal to e_mem)."""
        return self.member_end

    @property
    def target(self) -> pd.Timestamp:
        """The structural target row's timestamp (T2: never read)."""
        return self.start + self.steps * STEP


@dataclass(frozen=True, slots=True)
class SplitMembership:
    """An admitted scenario: its membership split, the policy option and the read window."""

    split: str
    option: str
    validation_flag: bool | None           # None under options A and B (the flag does not exist)
    read: ReadWindow
    test_start: pd.Timestamp


def _instant(value: object) -> pd.Timestamp | None:
    """An ISO 8601 date-time string with an explicit offset, on the 15-min grid, as a UTC Timestamp."""
    if type(value) is not str:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        dt = None
    if dt is None or dt.tzinfo is None or dt.utcoffset() is None:
        return None
    ts = pd.Timestamp(dt.astimezone(timezone.utc))
    if ts.nanosecond or ts.microsecond or ts.second or ts.minute % 15:
        return None
    return ts


def parse_split(raw: object) -> SplitWindows:
    """A dataset mapping's `split` object as SplitWindows, or class C.

    Required: exactly the keys train, validation, test; each exactly start and end; each value an ISO 8601
    string with an explicit offset on the 15-min grid; start < end in every split; train.end <=
    validation.start and validation.end <= test.start (ordered, not overlapping)."""
    if not isinstance(raw, Mapping) or set(raw) != set(SPLIT_NAMES):
        raise config_refused()
    parsed: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    for name in SPLIT_NAMES:
        part = raw[name]
        if not isinstance(part, Mapping) or set(part) != {"start", "end"}:
            raise config_refused()
        start, end = _instant(part["start"]), _instant(part["end"])
        if start is None or end is None or not start < end:
            raise config_refused()
        parsed[name] = (start, end)
    if not (parsed["train"][1] <= parsed["validation"][0] and parsed["validation"][1] <= parsed["test"][0]):
        raise config_refused()
    return SplitWindows(**parsed)


def same_split(a: SplitWindows, b: SplitWindows) -> bool:
    """True only if every boundary is the same UTC instant (Z and +00:00 spellings are equal)."""
    if type(a) is not SplitWindows or type(b) is not SplitWindows:
        raise TypeError("same_split compares SplitWindows")
    return all(a.window(n)[i] == b.window(n)[i] for n in SPLIT_NAMES for i in (0, 1))


def consistent_split(raws: list[object]) -> SplitWindows:
    """One SplitWindows for every contributing dataset's split, or class C if any is malformed or any two
    differ (by as little as one step at any boundary). An empty list is class C."""
    if not raws:
        raise config_refused()
    windows = [parse_split(r) for r in raws]
    first = windows[0]
    if not all(same_split(first, w) for w in windows[1:]):
        raise config_refused()
    return first


def read_window(start: object, steps: object) -> ReadWindow:
    """The read window of a scenario starting at `start` (timezone-aware, on the 15-min grid) with
    `steps` steps (int, 1..MAX_STEPS). These are request checks that need no data (FR2); ScenarioRequest
    already guarantees them, so a failure here is programming misuse (TypeError or ValueError)."""
    if not isinstance(start, datetime):
        raise TypeError("start must be a timezone-aware datetime")
    if start.tzinfo is None or start.utcoffset() is None:
        raise ValueError("start must be timezone-aware")
    if type(steps) is not int:
        raise TypeError("steps must be an int")
    if not 1 <= steps <= MAX_STEPS:
        raise ValueError("steps must be between 1 and 192")
    ts = pd.Timestamp(start).tz_convert("UTC")
    if ts.nanosecond or ts.microsecond or ts.second or ts.minute % 15:
        raise ValueError("start must be on the 15-minute grid")
    return ReadWindow(start=ts, steps=steps)


def admit(windows: SplitWindows, rw: ReadWindow) -> SplitMembership:
    """Rules M and X (option A); class B if either fails. Context is allowed before the training start (K)."""
    if type(windows) is not SplitWindows:
        raise TypeError("windows must be SplitWindows")
    if type(rw) is not ReadWindow:
        raise TypeError("rw must be a ReadWindow")
    a_te = windows.test[0]
    if not rw.read_end <= a_te:                                   # X, independent of M
        raise dates_refused()
    member = None
    for name in PERMITTED_SPLITS:                                 # M: one permitted split holds the horizon
        a, b = windows.window(name)
        if a <= rw.start and rw.member_end <= b:
            member = name
            break
    if member is None:
        raise dates_refused()
    return SplitMembership(split=member, option=OPTION, validation_flag=None, read=rw, test_start=a_te)

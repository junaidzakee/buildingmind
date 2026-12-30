"""Verified artefact loader (milestone 3, stage 2a, M2a.2; research doc 13.13 part 9).

Synthetic artefacts only, written with joblib in the registry layout under a temporary artefact root
(BM_ARTEFACT_ROOT, set for every test here); synthetic manifest entries are swapped in with monkeypatch
from the SHA-256 of those bytes. No database, Docker, real model id, real artefact or production hash.
"""

from __future__ import annotations

import errno
import hashlib
import inspect
import io
import json
import logging
import os
import signal
import stat
import subprocess
import sys
import uuid
from pathlib import Path
from types import MappingProxyType

import joblib
import numpy as np
import pydantic
import pytest

from bm_common.problems import ApiError
from bm_common.settings import get_settings
from tests.test_manifest import assert_production_unchanged
from twin import manifest, verified_loader
from twin.manifest import ApprovedModel
from twin.verified_loader import DETAIL, MAX_ARTEFACT_BYTES, VerifiedArtefact, load_verified

PRODUCTION = manifest.APPROVED_SCENARIO_MODELS
LOGGER = "twin.verified_loader"
FILE = "model.joblib"


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    """A temporary artefact root for every test; get_settings() is re-read before and after."""
    artefacts = tmp_path / "artefacts"
    artefacts.mkdir()
    monkeypatch.setenv("BM_ARTEFACT_ROOT", str(artefacts))
    get_settings.cache_clear()
    assert Path(get_settings().artefact_root).resolve().is_relative_to(tmp_path.resolve())
    yield artefacts
    get_settings.cache_clear()


def _bundle(**extra) -> dict:
    return {"kind": "control", "version": "pi-20260101000000-0123abcd", "spec": {"protocol": "m2.1"},
            "zones": {"z1": {"controller": {"kp": 0.5}}}, "arr": np.arange(64.0), **extra}


def _dump(obj) -> bytes:
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=3)
    return buf.getvalue()


def _entry(model_id: str, data: bytes) -> ApprovedModel:
    return ApprovedModel(model_id=model_id, module="digital-twin", kind="control", building_id="b-twin",
                         version="pi-20260101000000-0123abcd", protocol="m2.1",
                         artefact_sha256=hashlib.sha256(data).hexdigest())


def _model_dir(root: Path, model_id: str) -> Path:
    return root / "models" / "digital-twin" / model_id


def _make(root: Path, data: bytes | None = None, *, sha_of: bytes | None = None, write: bool = True):
    """A synthetic artefact in the registry layout and its manifest entry (hash of sha_of, else data)."""
    data = _dump(_bundle()) if data is None else data
    model_id = str(uuid.uuid4())
    path = _model_dir(root, model_id) / FILE
    if write:
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
    return _entry(model_id, data if sha_of is None else sha_of), path, data


def _install(monkeypatch, *entries: ApprovedModel) -> None:
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({e.model_id: e for e in entries}))


def _spy_open(monkeypatch, hook=None) -> list:
    """Record every os.open call (name, dir_fd); the spy stays a dir_fd-capable os.open for the loader."""
    calls, real = [], os.open

    def spy(path, flags, mode=0o777, *, dir_fd=None):
        calls.append((os.fspath(path), dir_fd))
        if hook is not None:
            hook(os.fspath(path), dir_fd)
        return real(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", spy)
    monkeypatch.setattr(os, "supports_dir_fd", set(os.supports_dir_fd) | {spy})
    return calls


def _spy_joblib(monkeypatch, before=None) -> list:
    calls, real = [], joblib.load

    def spy(source, *args, **kwargs):
        calls.append(source)
        if before is not None:
            before(source)
        return real(source, *args, **kwargs)

    monkeypatch.setattr(verified_loader.joblib, "load", spy)
    return calls


def _secrets(root: Path, entry: ApprovedModel) -> list[str]:
    values = [str(root), str(root.resolve()), entry.model_id, entry.artefact_sha256, FILE, "digital-twin/"]
    return [v for v in values if len(v) >= 8]            # short test components ('.', '') are not secrets


HAVE_DEV_FD = os.path.isdir("/dev/fd")


def _open_fds() -> int:
    return len(os.listdir("/dev/fd")) if HAVE_DEV_FD else -1


def _refused(caplog, root: Path, entry: ApprovedModel, reason: str, *, extra_secrets=()) -> ApiError:
    """load_verified(entry) fails with the one generic MODEL_NOT_READY, nothing in it or the log leaks,
    exactly the fixed reason code is logged, and no descriptor is left open."""
    assert reason in verified_loader.REASONS
    caplog.clear()
    before = _open_fds()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        with pytest.raises(ApiError) as exc:
            load_verified(entry.model_id)
    assert _open_fds() == before                         # descriptor cleanup on every refusal path
    err = exc.value
    assert err.code == "MODEL_NOT_READY" and err.status == 409
    assert err.detail == DETAIL and str(err) == DETAIL
    assert err.errors == [] and err.extra == {}
    assert err.__cause__ is None and err.__context__ is None and exc.traceback[-1].name == "load_verified"
    text = f"{err.detail} {err} {err.errors} {err.extra} {err.args}"
    for secret in _secrets(root, entry) + [reason, *extra_secrets]:
        assert secret not in text, secret
    records = [r for r in caplog.records if r.name == LOGGER]
    assert len(records) == 1
    record = records[0]
    assert record.levelno == logging.WARNING and record.exc_info is None and record.exc_text is None
    assert record.args == (reason,) and record.getMessage() == f"verified artefact refused: {reason}"
    for secret in _secrets(root, entry) + list(extra_secrets):
        assert secret not in record.getMessage()
    return err


def _track_fds(monkeypatch, fail_close=(), close_exc=None) -> tuple[list, list]:
    """Record (name, fd) for every os.open and every fd passed to os.close. A close of a descriptor
    opened under a name in fail_close really closes it and then raises (close_exc, else an OSError), as
    a failing close(2) does."""
    opened, closes = [], []
    real_open, real_close = os.open, os.close

    def spy_open(path, flags, mode=0o777, *, dir_fd=None):
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        opened.append((os.fspath(path), fd))
        return fd

    def spy_close(fd):
        closes.append(fd)
        real_close(fd)
        if any(fd == f and name in fail_close for name, f in opened):
            raise close_exc if close_exc is not None else OSError(errno.EIO, f"close failed for {LEAK_MARKER}")

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "supports_dir_fd", set(os.supports_dir_fd) | {spy_open})
    monkeypatch.setattr(os, "close", spy_close)
    return opened, closes


def _assert_each_closed_once(opened, closes) -> None:
    assert sorted(fd for _, fd in opened) == sorted(closes) and len(set(closes)) == len(closes)


LEAK_MARKER = "/very/secret/path-and-exception-text"


# --- 1. success ---------------------------------------------------------------------------------------

def test_correct_artefact_loads(root, monkeypatch, caplog):
    entry, path, data = _make(root)
    _install(monkeypatch, entry)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = load_verified(entry.model_id)
    assert isinstance(result, VerifiedArtefact)
    assert result.model is entry and result.sha256 == entry.artefact_sha256 and result.size == len(data)
    assert result.bundle["kind"] == "control" and np.array_equal(result.bundle["arr"], np.arange(64.0))
    assert not [r for r in caplog.records if r.name == LOGGER]


def test_verified_artefact_is_frozen_and_slotted(root, monkeypatch):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    result = load_verified(entry.model_id)
    with pytest.raises(AttributeError):
        result.sha256 = "0" * 64
    assert not hasattr(result, "__dict__") and "__slots__" in vars(VerifiedArtefact)


# --- 2-4. hash, missing, unreadable -------------------------------------------------------------------

def test_hash_mismatch_refuses(root, monkeypatch, caplog):
    entry, _, _ = _make(root, sha_of=b"other bytes")
    _install(monkeypatch, entry)
    loads = _spy_joblib(monkeypatch)
    _refused(caplog, root, entry, "sha_mismatch")
    assert loads == []                                   # test 23: never deserialized on a mismatch


@pytest.mark.parametrize("what", ["file", "model_dir", "module_dir", "models_dir"])
def test_missing_artefact_refuses(root, monkeypatch, caplog, what):
    entry, path, _ = _make(root, write=False)
    keep = {"file": path.parent, "model_dir": path.parent.parent, "module_dir": root / "models",
            "models_dir": None}[what]
    if keep is not None:
        keep.mkdir(parents=True)
    _install(monkeypatch, entry)
    _refused(caplog, root, entry, "missing")


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root ignores file permissions")
@pytest.mark.parametrize("target", ["file", "model_dir"])
def test_unreadable_artefact_refuses(root, monkeypatch, caplog, target):
    entry, path, _ = _make(root)
    _install(monkeypatch, entry)
    locked = path if target == "file" else path.parent
    mode = locked.stat().st_mode
    locked.chmod(0)
    try:
        _refused(caplog, root, entry, "unreadable")
    finally:
        locked.chmod(stat.S_IMODE(mode))


# --- 5-6. no caller paths; plain components only -----------------------------------------------------

def test_caller_path_traversal_is_impossible(root, monkeypatch):
    assert list(inspect.signature(load_verified).parameters) == ["model_id"]
    calls = _spy_open(monkeypatch)
    for attempt in ("../x", "/etc/passwd", "models/digital-twin/../../x", str(root / FILE), "..", ""):
        with pytest.raises(ApiError) as exc:
            load_verified(attempt)
        assert exc.value.code == "VALIDATION_FAILED"
    assert calls == []


@pytest.mark.parametrize("field,value", [
    ("module", ""), ("module", "."), ("module", ".."), ("module", "a/b"), ("module", "a\x00b"),
    ("model_id", "../x"), ("model_id", "x/y"), ("model_id", "."), ("model_id", "")])
def test_invalid_components_are_refused(root, monkeypatch, caplog, field, value):
    entry, _, _ = _make(root)
    bad = ApprovedModel(**{**{f: getattr(entry, f) for f in entry.__slots__}, field: value})
    monkeypatch.setattr(manifest, "approved", lambda model_id: bad)     # as if validation were broken
    calls = _spy_open(monkeypatch)
    _refused(caplog, root, bad, "bad_component")
    assert calls == []


def test_alternate_separator_is_refused(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    bad = ApprovedModel(**{**{f: getattr(entry, f) for f in entry.__slots__}, "module": "a\\b"})
    monkeypatch.setattr(manifest, "approved", lambda model_id: bad)
    monkeypatch.setattr(os, "altsep", "\\")
    calls = _spy_open(monkeypatch)
    _refused(caplog, root, bad, "bad_component")
    assert calls == []


# --- 7-10. symlinks ----------------------------------------------------------------------------------

def test_symlinked_final_file_refuses(root, tmp_path, monkeypatch, caplog):
    entry, path, data = _make(root)
    outside = tmp_path / "outside.joblib"
    outside.write_bytes(data)                            # same bytes: the hash would match
    path.unlink()
    path.symlink_to(outside)
    _install(monkeypatch, entry)
    _refused(caplog, root, entry, "symlink")


@pytest.mark.parametrize("level", ["model_dir", "module_dir", "models_dir"])
def test_symlinked_directory_refuses(root, tmp_path, monkeypatch, caplog, level):
    entry, path, _ = _make(root)
    link = {"model_dir": path.parent, "module_dir": path.parent.parent, "models_dir": root / "models"}[level]
    moved = tmp_path / "outside"
    link.rename(moved)                                   # the intact tree, valid artefact included
    link.symlink_to(moved, target_is_directory=True)
    _install(monkeypatch, entry)
    _refused(caplog, root, entry, "symlink")


def test_root_path_symlink_is_resolved(root, tmp_path, monkeypatch):
    entry, _, _ = _make(root)
    link = tmp_path / "root-link"
    link.symlink_to(root, target_is_directory=True)
    monkeypatch.setenv("BM_ARTEFACT_ROOT", str(link))
    get_settings.cache_clear()
    _install(monkeypatch, entry)
    assert load_verified(entry.model_id).sha256 == entry.artefact_sha256


# --- 11-16. root, file type, size ----------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["missing", "a_file"])
def test_missing_root_refuses(root, tmp_path, monkeypatch, caplog, kind):
    entry, _, _ = _make(root)
    other = tmp_path / "no-such-root"
    if kind == "a_file":
        other.write_bytes(b"x")
    monkeypatch.setenv("BM_ARTEFACT_ROOT", str(other))
    get_settings.cache_clear()
    _install(monkeypatch, entry)
    _refused(caplog, other, entry, "root_missing")


def test_directory_instead_of_file_refuses(root, monkeypatch, caplog):
    entry, path, _ = _make(root, write=False)
    path.mkdir(parents=True)
    _install(monkeypatch, entry)
    _refused(caplog, root, entry, "not_file")


def test_file_instead_of_directory_refuses(root, monkeypatch, caplog):
    entry, path, _ = _make(root, write=False)
    path.parent.parent.mkdir(parents=True)
    path.parent.write_bytes(b"not a directory")
    _install(monkeypatch, entry)
    _refused(caplog, root, entry, "not_dir")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs on this platform")
def test_fifo_refuses_without_hanging(root, monkeypatch, caplog):
    entry, path, _ = _make(root, write=False)
    path.parent.mkdir(parents=True)
    os.mkfifo(path)
    _install(monkeypatch, entry)

    def timeout(*_):
        raise AssertionError("load_verified blocked on a FIFO")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(10)
    try:
        _refused(caplog, root, entry, "not_file")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_empty_artefact_refuses(root, monkeypatch, caplog):
    entry, _, _ = _make(root, data=b"")                  # the manifest even lists the empty-bytes hash
    _install(monkeypatch, entry)
    loads = _spy_joblib(monkeypatch)
    _refused(caplog, root, entry, "empty")
    assert loads == []


def test_size_limit_is_512_mib():
    assert MAX_ARTEFACT_BYTES == 512 * 1024 * 1024 == verified_loader.MAX_ARTEFACT_BYTES


def test_oversized_artefact_refuses_before_hashing(root, monkeypatch, caplog):
    entry, _, data = _make(root, data=os.urandom(4096))
    _install(monkeypatch, entry)
    monkeypatch.setattr(verified_loader, "MAX_ARTEFACT_BYTES", 1024)
    hashed, loads = [], _spy_joblib(monkeypatch)
    real_sha = hashlib.sha256
    monkeypatch.setattr(verified_loader.hashlib, "sha256", lambda *a: hashed.append(a) or real_sha(*a))
    _refused(caplog, root, entry, "oversized")
    assert hashed == [] and loads == []


def _fake_fstat(monkeypatch, size: int) -> None:
    real = os.fstat

    def fstat(fd):
        st = real(fd)
        if not stat.S_ISREG(st.st_mode):
            return st
        values = list(st[:10])
        values[stat.ST_SIZE] = size
        return os.stat_result(values)

    monkeypatch.setattr(os, "fstat", fstat)


@pytest.mark.parametrize("reported", ["smaller", "larger"])
def test_size_change_during_read_refuses(root, monkeypatch, caplog, reported):
    entry, _, data = _make(root)
    _install(monkeypatch, entry)
    _fake_fstat(monkeypatch, len(data) - 7 if reported == "smaller" else len(data) + 7)
    _refused(caplog, root, entry, "size_changed")


def test_understated_size_reads_at_most_size_plus_one(root, monkeypatch, caplog):
    entry, _, _ = _make(root, data=os.urandom(4096))
    _install(monkeypatch, entry)
    monkeypatch.setattr(verified_loader, "MAX_ARTEFACT_BYTES", 1024)
    _fake_fstat(monkeypatch, 100)                        # fstat said small; the file is not
    reads, real_read = [], os.read
    monkeypatch.setattr(os, "read", lambda fd, n: reads.append(n) or real_read(fd, n))
    _refused(caplog, root, entry, "size_changed")
    assert reads == [101]                                # one read of st_size + 1, nothing more


def _spy_read(monkeypatch, before=None, cap=None) -> list:
    """Record (requested, returned) for every os.read; optionally act before it, or cap its length."""
    calls, real = [], os.read

    def spy(fd, n):
        if before is not None:
            before(len(calls))
        out = real(fd, n if cap is None else min(n, cap))
        calls.append((n, out))
        return out

    monkeypatch.setattr(os, "read", spy)
    return calls


def _within_bounds(reads, want: int) -> bool:
    """Each request asks for no more than what is left of want, so at most want bytes are ever read."""
    got = 0
    for n, out in reads:
        if n > want - got:
            return False
        got += len(out)
    return got <= want


@pytest.mark.parametrize("case", ["grows_under_limit", "grows_past_limit"])
def test_real_growth_during_read_is_bounded_and_refused(root, monkeypatch, caplog, case):
    entry, path, data = _make(root)
    _install(monkeypatch, entry)
    if case == "grows_past_limit":
        monkeypatch.setattr(verified_loader, "MAX_ARTEFACT_BYTES", len(data))      # exactly at the limit
    loads = _spy_joblib(monkeypatch)

    def grow(call):                                      # after fstat, before the first read
        if call == 0:
            with open(path, "ab") as f:
                f.write(os.urandom(64 * 1024))

    reads = _spy_read(monkeypatch, before=grow)
    _refused(caplog, root, entry, "size_changed" if case == "grows_under_limit" else "oversized")
    assert reads[0][0] == len(data) + 1 and _within_bounds(reads, len(data) + 1) and loads == []
    assert path.stat().st_size == len(data) + 64 * 1024                         # it really grew


def test_real_truncation_during_read_is_refused(root, monkeypatch, caplog):
    entry, path, data = _make(root)
    _install(monkeypatch, entry)

    def truncate(call):
        if call == 0:
            os.truncate(path, len(data) // 2)

    _spy_read(monkeypatch, before=truncate)
    _refused(caplog, root, entry, "size_changed")


def test_normal_path_is_one_read_and_one_object(root, monkeypatch):
    entry, _, data = _make(root)
    _install(monkeypatch, entry)
    reads = _spy_read(monkeypatch)
    hashed, real_sha = [], hashlib.sha256
    monkeypatch.setattr(verified_loader.hashlib, "sha256", lambda b: hashed.append(b) or real_sha(b))
    loads = _spy_joblib(monkeypatch)
    result = load_verified(entry.model_id)
    first = reads[0][1]
    assert [n for n, _ in reads] == [len(data) + 1, 1] and reads[1][1] == b""   # one read, then EOF check
    assert first == data and len(hashed) == 1 and hashed[0] is first             # no copy before hashing
    assert loads[0].getvalue() is first                  # BytesIO shares the very object that was hashed
    assert result.size == len(data)


def test_short_reads_fall_back_to_bounded_chunks(root, monkeypatch):
    entry, _, data = _make(root, data=_dump(_bundle(big=np.arange(20_000.0))))
    _install(monkeypatch, entry)
    reads = _spy_read(monkeypatch, cap=1000)             # the OS hands back at most 1000 bytes per call
    loads = _spy_joblib(monkeypatch)
    result = load_verified(entry.model_id)
    assert len(reads) > 3 and _within_bounds(reads, len(data) + 1)
    assert loads[0].getvalue() == data and result.sha256 == hashlib.sha256(data).hexdigest()
    assert np.array_equal(result.bundle["big"], np.arange(20_000.0))


# --- 17-20. manifest refusals, deserialization ------------------------------------------------------

def test_malformed_manifest_entry_refuses_before_filesystem(root, monkeypatch):
    entry, _, _ = _make(root)
    bad = ApprovedModel(**{**{f: getattr(entry, f) for f in entry.__slots__},
                           "artefact_sha256": entry.artefact_sha256.upper()})
    _install(monkeypatch, bad)
    calls, loads = _spy_open(monkeypatch), _spy_joblib(monkeypatch)
    with pytest.raises(ApiError) as exc:
        load_verified(entry.model_id)
    assert exc.value.code == "FORBIDDEN"
    assert exc.value.detail == f"Model {entry.model_id} is not approved for scenario use"
    assert calls == [] and loads == []


def test_unknown_model_refuses_before_filesystem(root, monkeypatch):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    calls = _spy_open(monkeypatch)
    with pytest.raises(ApiError) as exc:
        load_verified(str(uuid.uuid4()))
    assert exc.value.code == "FORBIDDEN" and calls == []


def test_deserialization_failure_refuses_without_leaking(root, monkeypatch, caplog):
    entry, _, _ = _make(root, data=b"\x00 synthetic garbage, not a joblib file")   # hash matches
    _install(monkeypatch, entry)
    err = _refused(caplog, root, entry, "deserialize")
    assert "KeyError" not in f"{err} {err.detail}" and "garbage" not in f"{err} {err.detail}"


def test_non_dict_result_refuses(root, monkeypatch, caplog):
    entry, _, _ = _make(root, data=_dump([1, 2, 3]))
    _install(monkeypatch, entry)
    _refused(caplog, root, entry, "not_dict")


# --- 21-25. exact bytes, single read, descriptors, no caching -----------------------------------------

def test_hashed_bytes_are_the_deserialized_bytes(root, monkeypatch):
    entry, path, data = _make(root)
    _install(monkeypatch, entry)
    swapped = _dump(_bundle(kind="swapped on disk"))

    def swap_file_on_disk(source):
        path.write_bytes(swapped)                       # after the hash, before deserialization

    loads = _spy_joblib(monkeypatch, before=swap_file_on_disk)
    result = load_verified(entry.model_id)
    assert len(loads) == 1 and isinstance(loads[0], io.BytesIO)
    assert loads[0].getvalue() == data and hashlib.sha256(loads[0].getvalue()).hexdigest() == result.sha256
    assert result.bundle["kind"] == "control"           # the verified bytes, not the swapped file
    assert path.read_bytes() == swapped


def test_exactly_one_artefact_open_and_read_pass(root, monkeypatch):
    entry, _, data = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch)
    reads = _spy_read(monkeypatch)
    load_verified(entry.model_id)
    assert [name for name, _ in opened][1:] == ["models", "digital-twin", entry.model_id, FILE]
    assert [name for name, _ in opened].count(FILE) == 1
    file_fd = dict(opened)[FILE]
    assert sum(len(out) for _, out in reads) == len(data)                # every byte read exactly once
    assert _within_bounds(reads, len(data) + 1)
    _assert_each_closed_once(opened, closes)
    assert closes[0] == file_fd                          # newest first: the file, then the directories


def test_directory_swapped_before_open_refuses(root, tmp_path, monkeypatch, caplog):
    entry, path, data = _make(root)
    _install(monkeypatch, entry)
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / FILE).write_bytes(data)                     # an outside copy whose hash would match
    model_dir = path.parent

    def swap(name, dir_fd):
        if dir_fd is not None and name == entry.model_id and not model_dir.is_symlink():
            model_dir.rename(tmp_path / "moved")
            model_dir.symlink_to(decoy, target_is_directory=True)

    _spy_open(monkeypatch, hook=swap)
    _refused(caplog, root, entry, "symlink")
    assert model_dir.is_symlink()                        # the swap really happened


def test_directory_swapped_after_open_reads_original(root, tmp_path, monkeypatch):
    entry, path, data = _make(root)
    _install(monkeypatch, entry)
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / FILE).write_bytes(_dump(_bundle(kind="decoy")))
    model_dir = path.parent

    def swap(name, dir_fd):
        if dir_fd is not None and name == FILE and not model_dir.is_symlink():
            model_dir.rename(tmp_path / "moved")         # the descriptor already held keeps the original
            model_dir.symlink_to(decoy, target_is_directory=True)

    _spy_open(monkeypatch, hook=swap)
    result = load_verified(entry.model_id)
    assert model_dir.is_symlink() and result.bundle["kind"] == "control" and result.size == len(data)


@pytest.mark.skipif(not HAVE_DEV_FD, reason="no /dev/fd to count descriptors")
def test_no_descriptor_leaks(root, tmp_path, monkeypatch):
    good, _, _ = _make(root)
    bad_hash, _, _ = _make(root, sha_of=b"other")
    as_dir, dir_path, _ = _make(root, write=False)
    dir_path.mkdir(parents=True)
    missing, _, _ = _make(root, write=False)
    garbage, _, _ = _make(root, data=b"\x00garbage")
    linked, link_path, link_data = _make(root)
    outside = tmp_path / "outside.joblib"
    outside.write_bytes(link_data)
    link_path.unlink()
    link_path.symlink_to(outside)
    _install(monkeypatch, good, bad_hash, as_dir, missing, garbage, linked)
    before = _open_fds()
    for _ in range(3):
        load_verified(good.model_id)
        for entry in (bad_hash, as_dir, missing, garbage, linked):
            with pytest.raises(ApiError):
                load_verified(entry.model_id)
        with pytest.raises(ApiError):
            load_verified(str(uuid.uuid4()))
    assert _open_fds() == before


def test_no_caching_across_calls(root, monkeypatch, caplog):
    entry, path, _ = _make(root)
    _install(monkeypatch, entry)
    opens = _spy_open(monkeypatch)
    first, second = load_verified(entry.model_id), load_verified(entry.model_id)
    assert first.bundle is not second.bundle and first.bundle["arr"] is not second.bundle["arr"]
    assert [n for n, _ in opens].count(FILE) == 2
    path.write_bytes(_dump(_bundle(kind="changed")))     # a later call sees the change and refuses
    _refused(caplog, root, entry, "sha_mismatch")
    own = [v for v in vars(verified_loader).values()             # get_settings is bm_common's, not ours
           if callable(v) and getattr(v, "__module__", None) == verified_loader.__name__]
    assert own and not any(hasattr(v, "cache_info") or hasattr(v, "__wrapped__") for v in own)


# --- 26-27. errors and logs (also checked in every refusal above via _refused) -----------------------

def test_reason_codes_are_a_fixed_set():
    assert verified_loader.REASONS == frozenset({
        "unsupported_platform", "bad_component", "config_error", "root_missing", "missing", "symlink",
        "not_dir", "not_file", "unreadable", "empty", "oversized", "size_changed", "read_error",
        "no_memory", "close_error", "sha_mismatch", "deserialize", "not_dict"})
    assert all(r.isidentifier() and r.islower() for r in verified_loader.REASONS)


def test_an_unlisted_reason_is_logged_as_unknown(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)

    def odd(_entry):
        raise verified_loader._Refused(LEAK_MARKER)      # as if a future code path forgot REASONS

    monkeypatch.setattr(verified_loader, "_read", odd)
    with caplog.at_level(logging.WARNING, logger=LOGGER), pytest.raises(ApiError) as exc:
        load_verified(entry.model_id)
    assert exc.value.code == "MODEL_NOT_READY" and LEAK_MARKER not in str(exc.value)
    assert [r.args for r in caplog.records if r.name == LOGGER] == [("unknown",)]


def test_success_and_manifest_refusals_log_nothing(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        load_verified(entry.model_id)
        with pytest.raises(ApiError):
            load_verified(str(uuid.uuid4()))
    assert not [r for r in caplog.records if r.name == LOGGER]


# --- 28-32. manifest interface, production manifest, registry, imports, platform ----------------------

def test_calls_manifest_approved_at_call_time(root, monkeypatch):
    entry, _, _ = _make(root)
    seen, real = [], manifest.approved
    monkeypatch.setattr(manifest, "approved", lambda model_id: seen.append(model_id) or real(model_id))
    with pytest.raises(ApiError) as exc:                 # installed after import: still the production manifest
        load_verified(entry.model_id)
    assert exc.value.code == "FORBIDDEN"
    _install(monkeypatch, entry)                         # patched after import: takes effect at once
    assert load_verified(entry.model_id).model is entry
    assert seen == [entry.model_id, entry.model_id]
    assert "APPROVED_SCENARIO_MODELS" not in vars(verified_loader) and "approved" not in vars(verified_loader)


def test_production_manifest_refuses_before_artefact_access(root, monkeypatch):
    entry, _, _ = _make(root)                            # a valid file exists, but it is not approved
    calls = _spy_open(monkeypatch)
    with pytest.raises(ApiError) as exc:
        load_verified(entry.model_id)
    assert exc.value.code == "FORBIDDEN" and calls == []
    assert manifest.APPROVED_SCENARIO_MODELS is PRODUCTION
    assert_production_unchanged()


def test_does_not_use_the_registry_loader(root, monkeypatch):
    from bm_common import registry

    def forbidden(*_a, **_k):
        raise AssertionError("registry loader used")

    monkeypatch.setattr(registry, "load", forbidden)
    monkeypatch.setattr(registry, "_load", forbidden)
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    assert load_verified(entry.model_id).sha256 == entry.artefact_sha256


NOT_LOADED = ("bm_common.registry", "bm_common.db", "twin.pairing", "twin.control", "twin.data",
              "twin.training", "twin.control_training", "twin.evaluation")


def test_import_isolation():
    script = ("import json, sys, twin.verified_loader; "
              "print(json.dumps({'file': twin.verified_loader.__file__, 'modules': sorted(sys.modules)}))")
    run = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert Path(out["file"]).resolve() == Path(verified_loader.__file__).resolve()
    loaded = set(out["modules"])
    assert not loaded & set(NOT_LOADED), sorted(loaded & set(NOT_LOADED))
    assert {m for m in loaded if m.startswith("twin.")} == {"twin.manifest", "twin.verified_loader"}


@pytest.mark.parametrize("missing", ["dir_fd", "O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK", "O_CLOEXEC"])
def test_unsupported_platform_refuses_before_opening(root, monkeypatch, caplog, missing):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    calls = _spy_open(monkeypatch)
    if missing == "dir_fd":
        monkeypatch.setattr(os, "supports_dir_fd", set())
    else:
        monkeypatch.delattr(os, missing)
    _refused(caplog, root, entry, "unsupported_platform")
    assert calls == []


# --- remediation: read failures, memory, descriptor close failures, settings, interrupts -----------

def _raise_on_read(monkeypatch, exc, on_call: int = 0, cap=None) -> None:
    real, calls = os.read, []

    def spy(fd, n):
        calls.append(n)
        if len(calls) - 1 == on_call:
            raise exc
        return real(fd, n if cap is None else min(n, cap))

    monkeypatch.setattr(os, "read", spy)


def test_read_oserror_is_read_error(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch)
    loads = _spy_joblib(monkeypatch)
    _raise_on_read(monkeypatch, OSError(errno.EIO, f"I/O error on {LEAK_MARKER}"))
    err = _refused(caplog, root, entry, "read_error", extra_secrets=[LEAK_MARKER, "I/O error", "EIO"])
    assert loads == [] and len(opened) == 5
    _assert_each_closed_once(opened, closes)
    assert err.__cause__ is None and err.__context__ is None


def test_fstat_oserror_is_read_error(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch)
    real = os.fstat

    def fstat(fd):
        if fd == dict(opened).get(FILE):
            raise OSError(errno.EIO, LEAK_MARKER)
        return real(fd)

    monkeypatch.setattr(os, "fstat", fstat)
    _refused(caplog, root, entry, "read_error", extra_secrets=[LEAK_MARKER])
    _assert_each_closed_once(opened, closes)


@pytest.mark.parametrize("on_call", [0, 2], ids=["first_read", "short_read_fallback"])
def test_memory_error_while_reading_is_no_memory(root, monkeypatch, caplog, on_call):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch)
    _raise_on_read(monkeypatch, MemoryError(LEAK_MARKER), on_call=on_call, cap=100)
    _refused(caplog, root, entry, "no_memory", extra_secrets=[LEAK_MARKER])
    _assert_each_closed_once(opened, closes)


@pytest.mark.parametrize("which", ["root", "models", "module_dir", "model_dir", "file"])
def test_close_failure_is_refused_and_every_descriptor_is_closed(root, monkeypatch, caplog, which):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    name = {"root": str(root.resolve()), "models": "models", "module_dir": "digital-twin",
            "model_dir": entry.model_id, "file": FILE}[which]
    opened, closes = _track_fds(monkeypatch, fail_close={name})
    _refused(caplog, root, entry, "close_error", extra_secrets=[LEAK_MARKER, "close failed"])
    assert len(opened) == 5 and name in [n for n, _ in opened]
    _assert_each_closed_once(opened, closes)             # the failing close is not retried; others still run


def test_every_close_failing_still_closes_everything(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    names = {str(root.resolve()), "models", "digital-twin", entry.model_id, FILE}
    opened, closes = _track_fds(monkeypatch, fail_close=names)
    _refused(caplog, root, entry, "close_error", extra_secrets=[LEAK_MARKER])
    _assert_each_closed_once(opened, closes)


@pytest.mark.parametrize("primary", ["read_error", "missing"])
def test_close_failure_keeps_the_primary_reason(root, monkeypatch, caplog, primary):
    entry, path, _ = _make(root)
    _install(monkeypatch, entry)
    if primary == "read_error":
        _raise_on_read(monkeypatch, OSError(errno.EIO, LEAK_MARKER))
        fail = {FILE, "models"}
    else:
        path.unlink()
        fail = {entry.model_id, "models"}                # parents fail to close after the file open failed
    opened, closes = _track_fds(monkeypatch, fail_close=fail)
    _refused(caplog, root, entry, primary, extra_secrets=[LEAK_MARKER])
    _assert_each_closed_once(opened, closes)


def test_settings_validation_failure_is_config_error(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    monkeypatch.setenv("BM_DB_PORT", f"not-a-port{LEAK_MARKER}")            # a real pydantic failure
    get_settings.cache_clear()
    with pytest.raises(pydantic.ValidationError) as raw:
        get_settings()
    assert LEAK_MARKER in str(raw.value)                 # the raw error would have leaked the value
    calls = _spy_open(monkeypatch)
    _refused(caplog, root, entry, "config_error", extra_secrets=[LEAK_MARKER, "not-a-port", "db_port"])
    assert calls == []


def test_other_settings_failure_is_config_error(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)

    def broken():
        raise ValueError(f"bad configuration {LEAK_MARKER}")

    monkeypatch.setattr(verified_loader, "get_settings", broken)
    _refused(caplog, root, entry, "config_error", extra_secrets=[LEAK_MARKER])


INTERRUPTS = [KeyboardInterrupt, SystemExit]


def _propagates(caplog, entry, exc_type) -> None:
    """load_verified lets exc_type through untouched, logs nothing and leaves no descriptor open."""
    before = _open_fds()
    with caplog.at_level(logging.DEBUG, logger=LOGGER), pytest.raises(exc_type):
        load_verified(entry.model_id)
    assert _open_fds() == before and not [r for r in caplog.records if r.name == LOGGER]


@pytest.mark.parametrize("exc_type", INTERRUPTS)
@pytest.mark.parametrize("where", ["read", "deserialize"])
def test_interrupts_propagate_and_descriptors_are_closed(root, monkeypatch, caplog, where, exc_type):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch)
    if where == "read":
        _raise_on_read(monkeypatch, exc_type())
    else:
        monkeypatch.setattr(verified_loader.joblib, "load", lambda _src: (_ for _ in ()).throw(exc_type()))
    _propagates(caplog, entry, exc_type)
    assert len(opened) == 5
    _assert_each_closed_once(opened, closes)


def test_zero_byte_read_of_a_non_empty_file_is_empty(root, monkeypatch, caplog):
    entry, path, data = _make(root)
    _install(monkeypatch, entry)
    assert path.stat().st_size == len(data) > 0          # fstat really reports a non-empty regular file
    opened, closes = _track_fds(monkeypatch)
    reads = []
    monkeypatch.setattr(os, "read", lambda fd, n: reads.append(n) or b"")
    loads = _spy_joblib(monkeypatch)
    _refused(caplog, root, entry, "empty")
    assert reads == [len(data) + 1] and loads == []      # no retry loop after a zero-byte first read
    _assert_each_closed_once(opened, closes)


class _FailingList(list):
    """A list whose append number fail_at raises exc (simulating a failure to record a descriptor)."""

    def __init__(self, fail_at: int, exc: BaseException):
        super().__init__()
        self.fail_at, self.exc, self.appends = fail_at, exc, 0

    def append(self, item):
        n, self.appends = self.appends, self.appends + 1
        if n == self.fail_at:
            raise self.exc
        super().append(item)


def _fail_registration(monkeypatch, fail_at: int, exc: BaseException) -> None:
    """Run the real _open_and_read with a list whose fail_at-th registration fails; descriptors it did
    record are handed back to the loader's own list, so the loader's normal cleanup sees them."""
    real = verified_loader._open_and_read

    def wrapped(root, directories, held):
        failing = _FailingList(fail_at, exc)
        try:
            return real(root, directories, failing)
        finally:
            held.extend(failing)

    monkeypatch.setattr(verified_loader, "_open_and_read", wrapped)


STEPS = ["root", "models", "module_dir", "model_dir", "file"]


@pytest.mark.parametrize("fail_at", range(5), ids=STEPS)
def test_descriptor_registration_failure_closes_the_new_descriptor(root, monkeypatch, caplog, fail_at):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch)
    _fail_registration(monkeypatch, fail_at, MemoryError(LEAK_MARKER))
    _refused(caplog, root, entry, "no_memory", extra_secrets=[LEAK_MARKER])
    assert len(opened) == fail_at + 1                    # the open succeeded, then recording it failed
    assert opened[-1][1] in closes                       # ...and that descriptor was closed right away
    _assert_each_closed_once(opened, closes)


def test_registration_failure_keeps_its_error_when_the_close_also_fails(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch, fail_close={"digital-twin"})
    _fail_registration(monkeypatch, 2, MemoryError(LEAK_MARKER))           # recording "digital-twin"
    _refused(caplog, root, entry, "no_memory", extra_secrets=[LEAK_MARKER, "close failed"])
    _assert_each_closed_once(opened, closes)


@pytest.mark.parametrize("close_exc", INTERRUPTS)
def test_registration_failure_survives_an_interrupt_from_the_immediate_close(root, monkeypatch, caplog,
                                                                            close_exc):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch, fail_close={"digital-twin"}, close_exc=close_exc())
    _fail_registration(monkeypatch, 2, MemoryError(LEAK_MARKER))           # recording "digital-twin"
    _refused(caplog, root, entry, "no_memory",                              # the MemoryError, normalised
             extra_secrets=[LEAK_MARKER, "MemoryError", close_exc.__name__])
    new_fd = dict(opened)["digital-twin"]
    assert len(opened) == 3 and closes.count(new_fd) == 1                   # exactly one close attempt
    _assert_each_closed_once(opened, closes)


def test_registration_interrupt_survives_a_different_interrupt_from_the_close(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch, fail_close={"digital-twin"}, close_exc=SystemExit())
    _fail_registration(monkeypatch, 2, KeyboardInterrupt())
    _propagates(caplog, entry, KeyboardInterrupt)        # the registration's own interrupt, not SystemExit
    assert closes.count(dict(opened)["digital-twin"]) == 1
    _assert_each_closed_once(opened, closes)


@pytest.mark.parametrize("exc_type", INTERRUPTS)
def test_interrupt_during_registration_propagates_and_closes(root, monkeypatch, caplog, exc_type):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch)
    _fail_registration(monkeypatch, 3, exc_type())
    _propagates(caplog, entry, exc_type)
    assert len(opened) == 4
    _assert_each_closed_once(opened, closes)


@pytest.mark.parametrize("exc_type", INTERRUPTS)
def test_interrupt_during_cleanup_still_closes_the_rest(root, monkeypatch, caplog, exc_type):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch, fail_close={"digital-twin"}, close_exc=exc_type())
    _propagates(caplog, entry, exc_type)
    assert len(opened) == 5
    _assert_each_closed_once(opened, closes)


def test_memory_error_while_hashing_is_no_memory(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)
    opened, closes = _track_fds(monkeypatch)
    loads = _spy_joblib(monkeypatch)

    def sha256(_data):
        raise MemoryError(LEAK_MARKER)

    monkeypatch.setattr(verified_loader.hashlib, "sha256", sha256)
    err = _refused(caplog, root, entry, "no_memory", extra_secrets=[LEAK_MARKER, "MemoryError"])
    assert loads == [] and err.__cause__ is None and err.__context__ is None
    _assert_each_closed_once(opened, closes)


def test_root_path_value_error_is_root_missing(root, monkeypatch, caplog):
    entry, _, _ = _make(root)
    _install(monkeypatch, entry)

    class Settings:
        artefact_root = f"{root}\x00{LEAK_MARKER}"      # Path.resolve raises ValueError (embedded NUL)

    monkeypatch.setattr(verified_loader, "get_settings", lambda: Settings())
    calls = _spy_open(monkeypatch)
    _refused(caplog, root, entry, "root_missing", extra_secrets=[LEAK_MARKER])
    assert calls == []

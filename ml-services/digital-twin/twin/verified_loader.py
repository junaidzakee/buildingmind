"""Verified artefact loader for scenario use (milestone 3, stage 2a, M2a.2; research doc 13.13 part 9).

load_verified(model_id) loads a twin model artefact only if the model is in the approved-model manifest
(twin.manifest, M2a.1) and the artefact's bytes match the manifest's SHA-256:

1. manifest.approved(model_id), looked up at call time; its FORBIDDEN / VALIDATION_FAILED pass through.
   Nothing on disk is touched before approval (the production manifest is empty, so this refuses
   every model).
2. The path is built only from the validated entry, in the registry's layout
   models/<module>/<model_id>/model.joblib (bm_common.registry.save); no caller or database path is used.
3. The configured artefact root (bm_common.settings, BM_ARTEFACT_ROOT) is trusted configuration and is
   resolved once. Below it, every directory is opened relative to its already-open parent descriptor
   with O_DIRECTORY | O_NOFOLLOW, and the file with O_NOFOLLOW | O_NONBLOCK, so a symlink anywhere below
   the root, or a component swapped after an earlier check, is refused rather than followed.
4. fstat: a regular, non-empty file no larger than MAX_ARTEFACT_BYTES; then one bounded read pass.
5. SHA-256 over those bytes, compared with the manifest digest (never a database row's) in constant time.
6. joblib.load on exactly those in-memory bytes: the file is never reopened, so what was hashed is what
   is deserialized. The result must be a dict.

Every artefact failure raises one generic MODEL_NOT_READY with no path, hash, size, id or cause; the
reason is logged internally as a fixed code from REASONS only. Nothing is cached: each call reads,
verifies and deserializes again. bm_common.registry.load is never used (it hashes a file and then
reopens it, against the row's hash, behind a cache).

Trust boundary. A matching SHA-256 proves the bytes are the ones the manifest trusts; it does NOT make
pickle/joblib deserialization safe. Unpickling can execute code and import arbitrary modules. This
loader is only as safe as the manifest and its approved digests: it must deserialize nothing but
artefacts produced by the reviewed training code and approved in a reviewed manifest change. Hashing
is not a defence against a malicious pickle.

Memory. The normal path makes one artefact-sized allocation: a single os.read of st_size + 1 bytes,
whose result is the immutable bytes object that is hashed and handed to joblib.load (io.BytesIO shares
it rather than copying). Only if the OS returns a short read are the remaining pieces read in bounded
chunks and joined, which briefly holds a second copy. Requests never exceed st_size + 1 bytes in all,
and st_size is at most MAX_ARTEFACT_BYTES. Deserialization needs further memory for the bundle itself.
A MemoryError while opening, reading, joining or hashing is refused as no_memory, but an exhausted
process may fail again anywhere (including while logging); recovery is not guaranteed.

Descriptors. Every descriptor is opened by _open_owned, which records it in the caller's list at once;
if recording fails, that descriptor gets one immediate close attempt and the original recording failure
propagates, even if the close itself raises (an interrupt raised by that one close is dropped).
All recorded descriptors are kept until the end and closed exactly once by _close_all, which tries every
one even if a close fails, and still closes the rest if an interrupt arrives mid-way. A close failure
never escapes: after an earlier failure the earlier reason stands, otherwise the load is refused as
close_error. A failed close is not retried (POSIX leaves the descriptor's state unspecified, and a retry
could close a descriptor reused by another thread). Residual window: an asynchronous exception (an
interrupt or signal handler) raised after os.open returns but before _open_owned enters its try block
can still leak that one descriptor; Python offers no way to close that gap.

Exceptions. Ordinary operational failures are normalised at fixed boundaries: settings (any Exception,
config_error), root resolution (OSError / RuntimeError / ValueError, root_missing), opening and reading
(OSError, classified), MemoryError anywhere from opening to hashing (no_memory), closing (OSError,
close_error unless an earlier failure stands) and deserialization (any Exception, deserialize: the
pickle may raise anything). Outside those boundaries, programming defects (TypeError, AttributeError ...)
are deliberately not disguised and propagate. KeyboardInterrupt and SystemExit are never caught; the
cleanup above still runs before they propagate. One narrow exception to that rule, which re-raises:
_open_owned catches BaseException only to close the one descriptor it just failed to record and then
re-raises the original failure (an interrupt from that close is dropped in its favour).

Platform: POSIX with descriptor-relative open (macOS, Linux; only macOS has been tested). Where os.open
lacks dir_fd support or a required flag is missing, every load is refused before any file is opened.

MAX_ARTEFACT_BYTES (512 MiB) is a provisional engineering limit: real artefact sizes have not been
inspected and the limit has not been validated against real models. It must be reviewed before any
real production manifest entry is introduced.

Scope: artefact verification only. Bundle identity (kind, version, building), thermal and controller
checks, pairing checks and execution-time authorization belong to later milestones. The bundle in a
VerifiedArtefact is an ordinary mutable dict: frozen=True only stops the fields being reassigned, and
sha256 / size describe the bytes as loaded, not whatever the dict holds after a caller changes it.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import logging
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from bm_common.problems import ApiError
from bm_common.settings import get_settings
from twin import manifest

log = logging.getLogger(__name__)

# Provisional engineering limit, not validated against real models (real artefact sizes have not been
# inspected). Review before any real production manifest entry is introduced. Read at call time.
MAX_ARTEFACT_BYTES = 512 * 1024 * 1024

DETAIL = "Model artefact unavailable or failed verification"
# The only values ever logged.
REASONS = frozenset({
    "unsupported_platform", "bad_component", "config_error", "root_missing", "missing", "symlink",
    "not_dir", "not_file", "unreadable", "empty", "oversized", "size_changed", "read_error", "no_memory",
    "close_error", "sha_mismatch", "deserialize", "not_dict"})
_LAYOUT_DIR = "models"                 # bm_common.registry.save: <root>/models/<module>/<model_id>/model.joblib
_FILE_NAME = "model.joblib"
_CHUNK = 1 << 20                       # short-read fallback only
_REQUIRED_FLAGS = ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC")


@dataclass(frozen=True, slots=True)
class VerifiedArtefact:
    """An approved model's artefact, verified against the manifest digest and freshly deserialized.
    The bundle is a fresh, mutable dict; sha256 and size describe the verified bytes, not later edits."""
    model: manifest.ApprovedModel
    sha256: str
    size: int
    bundle: dict[str, Any]


class _Refused(Exception):
    """Internal only: carries a fixed reason code; never leaves this module."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def load_verified(model_id: object) -> VerifiedArtefact:
    """The approved model's artefact, verified and deserialized. Manifest errors (FORBIDDEN,
    VALIDATION_FAILED) pass through unchanged; any artefact failure is MODEL_NOT_READY with a fixed,
    generic detail."""
    entry = manifest.approved(model_id)                  # first, and at call time (patch-sensitive)
    reason = None
    try:
        data = _read(entry)
        try:
            digest = hashlib.sha256(data).hexdigest()
        except MemoryError:
            raise _Refused("no_memory") from None
        if not hmac.compare_digest(digest, entry.artefact_sha256):
            raise _Refused("sha_mismatch")
        try:
            bundle = joblib.load(io.BytesIO(data))       # the same immutable bytes that were hashed
        except Exception:                                # ordinary errors only; never KeyboardInterrupt
            raise _Refused("deserialize") from None
        if not isinstance(bundle, dict):
            raise _Refused("not_dict")
    except _Refused as refused:
        reason = refused.reason
    if reason is not None:                               # raised outside the handler: no cause, no context
        log.warning("verified artefact refused: %s", reason if reason in REASONS else "unknown")
        raise ApiError("MODEL_NOT_READY", DETAIL)
    return VerifiedArtefact(model=entry, sha256=digest, size=len(data), bundle=bundle)


def _supported() -> bool:
    return (os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
            and os.stat in os.supports_follow_symlinks and all(hasattr(os, f) for f in _REQUIRED_FLAGS))


def _plain(name: object) -> bool:
    """One plain path component: no separator, NUL, '.' or '..'."""
    return (isinstance(name, str) and name not in ("", ".", "..") and "\x00" not in name
            and "/" not in name and os.sep not in name and (os.altsep is None or os.altsep not in name))


def _classify(name: str, dir_fd: int, want_dir: bool) -> str:
    """Fixed reason for a failed open, from metadata read without following symlinks (diagnostics only;
    never trusted for access decisions, and independent of platform errno differences)."""
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "unreadable"
    if stat.S_ISLNK(st.st_mode):
        return "symlink"
    if want_dir and not stat.S_ISDIR(st.st_mode):
        return "not_dir"
    if not want_dir and not stat.S_ISREG(st.st_mode):
        return "not_file"
    return "unreadable"


def _close_all(held: list[int]) -> bool:
    """Close every held descriptor exactly once (newest first), trying all even if one fails; never
    retries a failed close. True if every close succeeded. If an interrupt escapes one close, the rest
    are still closed before it propagates."""
    ok = True
    try:
        while held:
            fd = held.pop()                              # removed before closing: never closed twice
            try:
                os.close(fd)
            except OSError:
                ok = False
    finally:
        if held:                                         # only after an interrupt left the loop early
            _close_all(held)
    return ok


def _open_owned(held: list[int], path: str | Path, flags: int, dir_fd: int | None = None) -> int:
    """os.open, with the new descriptor recorded in held for the caller's cleanup. If recording it fails
    (MemoryError, an interrupt), that one descriptor gets exactly one close attempt here and the original
    recording failure is re-raised. Nothing raised by that close (OSError, or even KeyboardInterrupt /
    SystemExit) may replace it: the recording failure is the error to report, and an interrupt arriving
    in this single close is deliberately dropped in its favour. A failed close is never retried."""
    fd = os.open(path, flags, dir_fd=dir_fd)
    try:
        held.append(fd)
    except BaseException:                                # re-raised below, never swallowed
        try:
            os.close(fd)
        except BaseException:                            # scope: this one immediate close only
            pass
        raise                                            # the original recording failure
    return fd


def _read(entry: manifest.ApprovedModel) -> bytes:
    """The artefact's bytes, read once through descriptor-relative opens below the trusted root."""
    if not _supported():
        raise _Refused("unsupported_platform")
    directories = (_LAYOUT_DIR, entry.module, entry.model_id)
    if not all(_plain(n) for n in (*directories, _FILE_NAME)):
        raise _Refused("bad_component")
    try:
        root = Path(get_settings().artefact_root)
    except Exception:                                    # e.g. pydantic ValidationError on a bad BM_* value
        raise _Refused("config_error") from None
    try:
        root = root.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):          # missing, symlink loop, embedded NUL
        raise _Refused("root_missing") from None
    held: list[int] = []                                 # every descriptor this call owns
    closed = False
    try:
        data = _open_and_read(root, directories, held)
    except MemoryError:                                  # e.g. recording a descriptor
        raise _Refused("no_memory") from None
    finally:
        closed = _close_all(held)                        # on failure the primary _Refused propagates
    if not closed:
        raise _Refused("close_error")
    return data


def _open_and_read(root: Path, directories: tuple[str, ...], held: list[int]) -> bytes:
    """Open the root, each directory below it and the file, each relative to the previous descriptor;
    every descriptor is recorded in held by _open_owned, for the caller to close."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        parent = _open_owned(held, root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError:
        raise _Refused("root_missing") from None
    for name in directories:
        try:
            parent = _open_owned(held, name, dir_flags, parent)
        except OSError:
            raise _Refused(_classify(name, parent, want_dir=True)) from None
    try:
        file_fd = _open_owned(held, _FILE_NAME, file_flags, parent)
    except OSError:
        raise _Refused(_classify(_FILE_NAME, parent, want_dir=False)) from None
    return _read_file(file_fd)


def _read_file(fd: int) -> bytes:
    """One bounded read pass: regular, non-empty, within the limit, and exactly the size fstat reported.
    Normally a single os.read(st_size + 1) whose result is returned as is; short reads continue in
    bounded chunks. Never more than st_size + 1 <= MAX_ARTEFACT_BYTES + 1 bytes requested in all."""
    limit = MAX_ARTEFACT_BYTES                           # read at call time
    try:
        st = os.fstat(fd)
    except OSError:
        raise _Refused("read_error") from None
    if not stat.S_ISREG(st.st_mode):
        raise _Refused("not_file")
    size = st.st_size
    if size == 0:
        raise _Refused("empty")
    if size > limit:
        raise _Refused("oversized")
    want = size + 1                                      # one byte more than expected: detects growth
    try:
        first = os.read(fd, want)                        # normal path: the one artefact-sized allocation
        parts = [first]
        total = len(first)
        while first and total < want:                    # short read (or end of file): continue, bounded
            chunk = os.read(fd, min(_CHUNK, want - total))
            if not chunk:
                break
            parts.append(chunk)
            total += len(chunk)
        if total != size:
            raise _Refused("empty" if total == 0 else "oversized" if total > limit else "size_changed")
        data = first if len(parts) == 1 else b"".join(parts)    # the join only after a short read
    except OSError:
        raise _Refused("read_error") from None
    except MemoryError:
        raise _Refused("no_memory") from None
    return data

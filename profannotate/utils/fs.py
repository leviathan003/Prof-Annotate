"""
profannotate/utils/fs.py
Crash-safe file writes shared by every module that persists text to disk.

`atomic_write_text` writes into a temp file in the target's directory, fsyncs it,
gives it sensible permissions and `os.replace`s it over the target. A crash or
power loss mid-write leaves either the old file or the new one, never a
truncated mix.

Permissions: `tempfile.mkstemp` creates files with mode 0600, which used to leak
onto every saved label and made them unreadable for other users of a shared
dataset. The temp file is chmod-ed to the existing target's mode, or for a new
file to `0o666 & ~umask` (what `open()` would have given it).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_TMP_PREFIX = ".profannotate_"
_TMP_SUFFIX = ".tmp"


def _read_umask() -> int:
    # os.umask can only be read by setting it. Done once at import (the main
    # thread, during startup) so no other thread can observe the 0 mask.
    mask = os.umask(0)
    os.umask(mask)
    return mask


_UMASK = _read_umask()


def default_file_mode() -> int:
    """Mode a freshly created regular file gets under the process umask."""
    return 0o666 & ~_UMASK


def _target_mode(path: Path) -> int:
    try:
        return path.stat().st_mode & 0o7777
    except OSError:
        return default_file_mode()


def _fsync_dir(directory: Path) -> None:
    """Persist the rename itself (POSIX only; Windows can't open directories)."""
    if sys.platform == "win32":
        return
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    mkdir: bool = False,
) -> None:
    """Atomically replace `path` with `text`.

    Raises OSError on failure; the target is untouched and no temp file is left
    behind. `mkdir=True` creates missing parent directories first.
    """
    path = Path(path)
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)
    mode = _target_mode(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=_TMP_PREFIX, suffix=_TMP_SUFFIX)
    try:
        # newline="" writes "\n" verbatim on Windows too: label files and
        # data.yaml must be byte-identical across platforms (clean git diffs).
        with os.fdopen(fd, "w", encoding=encoding, newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _fsync_dir(path.parent)

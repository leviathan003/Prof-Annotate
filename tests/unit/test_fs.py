"""utils.fs.atomic_write_text: content, permissions, failure cleanup."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from profannotate.utils import fs
from profannotate.utils.fs import atomic_write_text, default_file_mode

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def _leftovers(d: Path) -> list[Path]:
    return list(d.glob(".profannotate_*"))


def test_writes_content(tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    atomic_write_text(p, "hello\nworld\n")
    assert p.read_text(encoding="utf-8") == "hello\nworld\n"


def test_replaces_existing(tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    p.write_text("old", encoding="utf-8")
    atomic_write_text(p, "new")
    assert p.read_text(encoding="utf-8") == "new"


def test_newlines_are_lf_on_every_platform(tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    atomic_write_text(p, "a\nb\n")
    assert p.read_bytes() == b"a\nb\n"


def test_unicode_is_utf8(tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    atomic_write_text(p, "naïve — ✓\n")
    assert p.read_bytes() == "naïve — ✓\n".encode()


def test_mkdir_creates_parents(tmp_path: Path) -> None:
    p = tmp_path / "x" / "y" / "a.txt"
    atomic_write_text(p, "z", mkdir=True)
    assert p.read_text(encoding="utf-8") == "z"


def test_missing_parent_without_mkdir_raises(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        atomic_write_text(tmp_path / "nope" / "a.txt", "z")


@posix_only
def test_new_file_gets_umask_mode_not_0600(tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    atomic_write_text(p, "x")
    assert _mode(p) == default_file_mode()
    assert _mode(p) & stat.S_IRGRP, "mkstemp's 0600 leaked onto the target"


@posix_only
def test_default_mode_follows_umask() -> None:
    assert default_file_mode() == 0o666 & ~fs._UMASK


@posix_only
@pytest.mark.parametrize("mode", [0o600, 0o640, 0o664])
def test_existing_file_mode_is_preserved(tmp_path: Path, mode: int) -> None:
    p = tmp_path / "a.txt"
    p.write_text("old", encoding="utf-8")
    os.chmod(p, mode)
    atomic_write_text(p, "new")
    assert _mode(p) == mode


def test_failure_leaves_target_and_no_temp(tmp_path: Path, monkeypatch) -> None:
    p = tmp_path / "a.txt"
    p.write_text("original", encoding="utf-8")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(fs.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(p, "new")
    assert p.read_text(encoding="utf-8") == "original"
    assert _leftovers(tmp_path) == []


def test_data_is_fsynced_before_replace(tmp_path: Path, monkeypatch) -> None:
    order: list[str] = []
    real_fsync, real_replace = fs.os.fsync, fs.os.replace
    monkeypatch.setattr(fs.os, "fsync", lambda fd: (order.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(
        fs.os, "replace", lambda a, b: (order.append("replace"), real_replace(a, b))[1]
    )
    atomic_write_text(tmp_path / "a.txt", "x")
    assert order.index("fsync") < order.index("replace")


def test_prune_old_unpacks_keeps_this_build_and_foreign_folders(tmp_path) -> None:
    from profannotate.utils.paths import prune_old_unpacks

    root = tmp_path / "ProfAnnotate"
    here = root / "1.2.0-20261129T171500"
    old = root / "1.1.0-20251001T090000"
    same_version = root / "1.2.0-20261128T080000"
    foreign = root / "notes"
    for d in (here, old, same_version, foreign):
        (d / "profannotate").mkdir(parents=True)
    removed = prune_old_unpacks(here)
    assert sorted(removed) == sorted([old, same_version])
    assert here.is_dir() and foreign.is_dir()
    assert prune_old_unpacks(tmp_path / "elsewhere" / "1.2.0-20261129T171500") == []

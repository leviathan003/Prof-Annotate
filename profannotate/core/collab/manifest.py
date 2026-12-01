"""
profannotate/core/collab/manifest.py
The images manifest: which images the dataset expects, so a clone whose
`images` link points at the wrong folder (or at a copy missing files) is
caught when it is linked, not halfway through annotating.

`.profannotate/images.manifest` is committed and sorted, one image per line:

  train/img_0001.jpg<TAB>183467<TAB>3f2a…

The quickhash is sha1 over the size and the first and last 64 KB, so
hashing 100k images doesn't read 100k whole files. Checking a link compares
presence and size for every image (one directory walk) and quickhashes a
fixed random sample; `full=True` hashes them all.
"""

from __future__ import annotations

import hashlib
import os
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from profannotate.config.constants import YOLO_IMAGE_EXTS
from profannotate.utils.fs import atomic_write_text

MANIFEST_NAME = "images.manifest"
QUICK_BYTES = 64 * 1024
HEADER = "# profannotate images manifest v1: relpath<TAB>size<TAB>quickhash"


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    relpath: str
    size: int
    qhash: str


def quickhash(path: str | Path, size: int | None = None) -> str:
    """sha1 of the size, the first 64 KB and the last 64 KB (the whole file
    when it is at most 128 KB)."""
    if size is None:
        size = os.path.getsize(path)
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as fh:
        if size <= 2 * QUICK_BYTES:
            h.update(fh.read())
        else:
            h.update(fh.read(QUICK_BYTES))
            fh.seek(size - QUICK_BYTES)
            h.update(fh.read(QUICK_BYTES))
    return h.hexdigest()


def scan_images(images_dir: str | Path) -> list[tuple[str, str, int]]:
    """Every image under `images_dir` (following the folder itself when it is
    a link): sorted `(relpath, absolute path, size)`, relpath in POSIX form."""
    top = str(images_dir)
    out: list[tuple[str, str, int]] = []
    for dirpath, dirnames, filenames in os.walk(top):
        dirnames.sort()
        rel_dir = os.path.relpath(dirpath, top)
        rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/") + "/"
        for fn in filenames:
            dot = fn.rfind(".")
            if dot < 0 or fn[dot:].lower() not in YOLO_IMAGE_EXTS:
                continue
            full = os.path.join(dirpath, fn)
            try:
                size = os.stat(full).st_size
            except OSError:
                continue
            out.append((rel_dir + fn, full, size))
    out.sort()
    return out


def build_manifest(
    images_dir: str | Path,
    progress: Callable[[int, int], None] | None = None,
    stop: Callable[[], bool] | None = None,
) -> list[ManifestEntry]:
    """Hash every image. `progress(done, total)` is called every 200 images
    and at the end; `stop()` returning true ends early with what is done."""
    found = scan_images(images_dir)
    total = len(found)
    out: list[ManifestEntry] = []
    for i, (rel, full, size) in enumerate(found, 1):
        if stop is not None and stop():
            break
        try:
            out.append(ManifestEntry(rel, size, quickhash(full, size)))
        except OSError:
            continue  # vanished or unreadable: reported by the next verify
        if progress is not None and (i % 200 == 0 or i == total):
            progress(i, total)
    return out


def manifest_path(root: str | Path) -> Path:
    return Path(root) / ".profannotate" / MANIFEST_NAME


def write_manifest(root: str | Path, entries: Iterable[ManifestEntry]) -> Path:
    path = manifest_path(root)
    lines = [HEADER]
    lines += [f"{e.relpath}\t{e.size}\t{e.qhash}" for e in sorted(entries, key=_relpath)]
    atomic_write_text(path, "\n".join(lines) + "\n", mkdir=True)
    return path


def _relpath(e: ManifestEntry) -> str:
    return e.relpath


def read_manifest(root: str | Path) -> list[ManifestEntry] | None:
    """The manifest's entries, or None when there is none. Malformed lines
    (and comments) are skipped."""
    try:
        text = manifest_path(root).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    out: list[ManifestEntry] = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        try:
            size = int(parts[1])
        except ValueError:
            continue
        out.append(ManifestEntry(parts[0], size, parts[2]))
    return out


@dataclass
class VerifyReport:
    total: int  # images in the manifest
    missing: list[str] = field(default_factory=list)
    size_mismatch: list[str] = field(default_factory=list)
    hash_mismatch: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)  # on disk, not in the manifest
    hashed: int = 0

    @property
    def ok(self) -> bool:
        """Every manifest image is present and unchanged (extra images alone
        are fine: someone added images and hasn't updated the manifest)."""
        return not (self.missing or self.size_mismatch or self.hash_mismatch)

    def summary(self) -> str:
        parts = []
        if self.missing:
            parts.append(f"{len(self.missing)} missing")
        changed = len(self.size_mismatch) + len(self.hash_mismatch)
        if changed:
            parts.append(f"{changed} changed")
        if self.extra:
            parts.append(f"{len(self.extra)} not in the manifest")
        noun = "image" if self.total == 1 else "images"
        if not parts:
            return f"{self.total} {noun}: all present ({self.hashed} checked by hash)"
        return f"{self.total} {noun}: " + ", ".join(parts)


def verify_images(
    images_dir: str | Path,
    entries: Iterable[ManifestEntry],
    *,
    sample: int = 200,
    full: bool = False,
    stop: Callable[[], bool] | None = None,
    seed: int = 0,
) -> VerifyReport:
    """Compare the images under `images_dir` with the manifest `entries`."""
    entries = list(entries)
    on_disk = {rel: (full_path, size) for rel, full_path, size in scan_images(images_dir)}
    report = VerifyReport(total=len(entries))
    same_size: list[ManifestEntry] = []
    expected = set()
    for e in entries:
        expected.add(e.relpath)
        found = on_disk.get(e.relpath)
        if found is None:
            report.missing.append(e.relpath)
        elif found[1] != e.size:
            report.size_mismatch.append(e.relpath)
        else:
            same_size.append(e)
    report.extra = sorted(rel for rel in on_disk if rel not in expected)
    if full or len(same_size) <= sample:
        to_hash = same_size
    else:
        to_hash = sorted(random.Random(seed).sample(same_size, sample), key=_relpath)
    for e in to_hash:
        if stop is not None and stop():
            break
        full_path = on_disk[e.relpath][0]
        try:
            ok = quickhash(full_path, e.size) == e.qhash
        except OSError:
            report.missing.append(e.relpath)
            continue
        report.hashed += 1
        if not ok:
            report.hash_mismatch.append(e.relpath)
    report.missing.sort()
    return report

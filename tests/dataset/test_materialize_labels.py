"""materialize_empty_labels — ported from the old scripts/_verify_labels.py.

Since plan step 2.1 opening a dataset no longer calls it (labels are written
on first save); it backs the explicit "Create Empty Label Files" action
(tests/ui/test_lazy_labels.py) and the bulk auto-annotate run.
"""

from __future__ import annotations

import os
import stat
import sys
import time
from pathlib import Path

import pytest

from profannotate.core.annotation.writer import materialize_empty_labels


def _txts(root: Path, split: str) -> list[Path]:
    d = root / "labels" / split
    return sorted(d.glob("*.txt")) if d.is_dir() else []


def test_no_labels(make_dataset) -> None:
    root = make_dataset(train=3, val=2)
    assert materialize_empty_labels(root) == 5
    assert len(_txts(root, "train")) == 3 and len(_txts(root, "val")) == 2
    assert all(p.stat().st_size == 0 for p in _txts(root, "train") + _txts(root, "val"))
    img_stems = {p.stem for p in (root / "images/train").glob("*.jpg")}
    assert {p.stem for p in _txts(root, "train")} == img_stems


def test_partial_labels_fill_gaps_without_clobbering(make_dataset) -> None:
    root = make_dataset(train=4, labels={"train/img_000": "0 0.5 0.5 0.2 0.2\n"})
    existing = root / "labels/train/img_000.txt"
    before = existing.read_text()
    assert materialize_empty_labels(root) == 3
    assert existing.read_text() == before
    assert len(_txts(root, "train")) == 4


def test_all_labelled_is_noop(make_dataset) -> None:
    root = make_dataset(train=2, val=2)
    materialize_empty_labels(root)
    for p in _txts(root, "train") + _txts(root, "val"):
        p.write_text("0 0.1 0.1 0.1 0.1\n")
    assert materialize_empty_labels(root) == 0
    assert all(p.stat().st_size > 0 for p in _txts(root, "train") + _txts(root, "val"))


def test_idempotent(make_dataset) -> None:
    root = make_dataset(train=5, val=5)
    assert materialize_empty_labels(root) == 10
    assert materialize_empty_labels(root) == 0


def test_empty_split_dir_still_gets_labels_dir(make_dataset) -> None:
    root = make_dataset(val=1)
    (root / "images/train").mkdir(parents=True)
    assert materialize_empty_labels(root) == 1
    assert (root / "labels/train").is_dir()


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="POSIX perms, non-root")
def test_readonly_dataset_degrades_gracefully(make_dataset) -> None:
    root = make_dataset(train=3)
    os.chmod(root, stat.S_IRUSR | stat.S_IXUSR)
    try:
        assert materialize_empty_labels(root) == 0
    finally:
        os.chmod(root, stat.S_IRWXU)


@pytest.mark.slow
def test_speed_2000_images(tmp_path: Path) -> None:
    for split, n in (("train", 1500), ("val", 500)):
        d = tmp_path / "images" / split
        d.mkdir(parents=True)
        for i in range(n):
            (d / f"img_{i:04d}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    t0 = time.perf_counter()
    assert materialize_empty_labels(tmp_path) == 2000
    assert time.perf_counter() - t0 < 5.0
    t1 = time.perf_counter()
    assert materialize_empty_labels(tmp_path) == 0
    assert time.perf_counter() - t1 < 5.0

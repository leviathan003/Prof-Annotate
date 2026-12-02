"""Persistent index cache (plan 2.1).

A reopen reuses an unchanged images folder's listing and the class histograms
of labels whose size and mtime are unchanged. Everything else is looked at
again: a label rewritten in place, an added or removed image or label, and
anything modified within 2 s of being cached. A broken cache is discarded.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from profannotate.core.dataset import index_cache
from profannotate.core.dataset.index_cache import (
    DatasetScan,
    cache_file,
    clear_cache,
    has_cache,
)
from profannotate.core.dataset.loader import NO_CLASSES, iter_entry_chunks

from ..conftest import age_tree

BOX = ".5 .5 .2 .2"


def _scan(root: Path, *, stop=None) -> tuple[list, DatasetScan]:
    """A full GUI-style pass: entries, then the unknown histograms, then save.
    Returns (entries with histograms filled in, the scan)."""
    scan = DatasetScan(root)
    entries = [e for chunk in scan.chunks(3) for e in chunk]
    filled = {}
    for batch in scan.read_classes(batch_size=2, stop=stop):
        filled.update({id(e): h for e, h in batch})
    for e in entries:
        if e.classes is None and id(e) in filled:
            e.classes = filled[id(e)]
    scan.save()
    return entries, scan


@pytest.fixture
def reads(monkeypatch) -> list[str]:
    """Names of the label files read for a histogram."""
    seen: list[str] = []
    real = index_cache.read_label_classes
    monkeypatch.setattr(
        index_cache, "read_label_classes", lambda p: seen.append(Path(p).name) or real(p)
    )
    return seen


@pytest.fixture
def ds(make_dataset) -> Path:
    root = make_dataset(
        train=4,
        val=2,
        labels={
            "train/img_000": f"0 {BOX}\n1 {BOX}\n1 {BOX}\n",
            "train/img_001": f"2 {BOX}\n",
            "train/img_002": "",  # empty file: no annotations
            "val/img_001": f"0 {BOX}\n",
            "train/orphan": f"5 {BOX}\n",  # no image
        },
    )
    age_tree(root)
    return root


def _age(*paths: Path, seconds: float = 30.0) -> None:
    """Age just these paths (re-ageing the whole tree would change every
    file's mtime, and the cache would rightly read them all again)."""
    t = time.time() - seconds
    for path in paths:
        os.utime(path, (t, t))


def _summary(entries) -> list[tuple[str, str, bool, object]]:
    return [(e.split, Path(e.image_path).name, e.has_label, e.classes) for e in entries]


EXPECTED = [
    ("train", "img_000.jpg", True, ((0, 1), (1, 2))),
    ("train", "img_001.jpg", True, ((2, 1),)),
    ("train", "img_002.jpg", False, ()),
    ("train", "img_003.jpg", False, ()),
    ("val", "img_000.jpg", False, ()),
    ("val", "img_001.jpg", True, ((0, 1),)),
]


def test_cold_scan(ds, reads) -> None:
    assert not has_cache(ds)
    entries, scan = _scan(ds)
    assert _summary(entries) == EXPECTED
    assert sorted(reads) == ["img_000.txt", "img_001.txt", "img_001.txt"], "labelled only"
    assert scan.stats.dirs_listed == 2 and scan.stats.dirs_reused == 0
    assert has_cache(ds)


def test_entries_match_the_uncached_scan(ds) -> None:
    cached = [e for chunk in DatasetScan(ds).chunks() for e in chunk]
    plain = [e for chunk in iter_entry_chunks(ds) for e in chunk]
    assert [(e.image_path, e.label_path, e.split, e.has_label) for e in cached] == [
        (e.image_path, e.label_path, e.split, e.has_label) for e in plain
    ]
    assert not any(e.classes is None for e in plain if not e.has_label)


def test_uncached_scan_writes_no_cache(ds) -> None:
    list(iter_entry_chunks(ds))
    assert not cache_file(ds).exists()


def test_warm_reopen_lists_and_reads_nothing(ds, reads) -> None:
    _scan(ds)
    reads.clear()
    entries, scan = _scan(ds)
    assert _summary(entries) == EXPECTED
    assert reads == []
    assert scan.stats.dirs_reused == 2 and scan.stats.dirs_listed == 0
    assert scan.stats.labels_reused == 3 and scan.stats.labels_unknown == 0
    assert all(e.classes is not None for e in entries), "every histogram known at once"


def test_label_rewritten_in_place_is_read_again(ds, reads) -> None:
    """A script opening a label with "w" changes the file, not its folder."""
    _scan(ds)
    lbl_dir = ds / "labels" / "train"
    dir_times = os.stat(lbl_dir)
    lbl = lbl_dir / "img_001.txt"
    lbl.write_text(f"3 {BOX}\n3 {BOX}\n")
    t = time.time() - 30
    os.utime(lbl, (t, t))
    os.utime(lbl_dir, ns=(dir_times.st_atime_ns, dir_times.st_mtime_ns))
    reads.clear()
    entries, _ = _scan(ds)
    assert reads == ["img_001.txt"]
    assert entries[1].classes == ((3, 2),)


def test_added_and_removed_images(ds, reads) -> None:
    _scan(ds)
    (ds / "images/train/img_001.jpg").unlink()
    (ds / "images/val/img_000.jpg").rename(ds / "images/val/new.jpg")
    _age(ds / "images/train", ds / "images/val")
    reads.clear()
    entries, scan = _scan(ds)
    names = [(e.split, Path(e.image_path).name) for e in entries]
    assert names == [
        ("train", "img_000.jpg"),
        ("train", "img_002.jpg"),
        ("train", "img_003.jpg"),
        ("val", "img_001.jpg"),
        ("val", "new.jpg"),
    ]
    assert scan.stats.dirs_listed == 2
    assert reads == [], "labels unchanged"


def test_deleted_and_emptied_labels(ds, reads) -> None:
    _scan(ds)
    (ds / "labels/train/img_000.txt").unlink()
    (ds / "labels/val/img_001.txt").write_text("")
    _age(ds / "labels/train", ds / "labels/val/img_001.txt", ds / "labels/val")
    reads.clear()
    entries, _ = _scan(ds)
    by_name = {(e.split, Path(e.image_path).name): e for e in entries}
    assert not by_name["train", "img_000.jpg"].has_label
    assert by_name["train", "img_000.jpg"].classes == NO_CLASSES
    assert not by_name["val", "img_001.jpg"].has_label
    assert reads == []
    with closing(sqlite3.connect(cache_file(ds))) as conn:
        stems = {r[0] for r in conn.execute("SELECT stem FROM labels WHERE split='train'")}
    assert "img_000" not in stems


def test_new_label_in_a_new_labels_folder(make_dataset, reads) -> None:
    root = make_dataset(train=2)
    age_tree(root)
    entries, _ = _scan(root)
    assert not any(e.has_label for e in entries)
    lbl = root / "labels/train/img_001.txt"
    lbl.parent.mkdir(parents=True)
    lbl.write_text(f"4 {BOX}\n")
    _age(lbl, lbl.parent, lbl.parent.parent)
    entries, _ = _scan(root)
    assert entries[1].has_label and entries[1].classes == ((4, 1),)


def test_recently_modified_label_is_checked_again(ds, reads) -> None:
    """Modified within 2 s of the scan: the same timestamp tick could hide a
    later change, so the cached histogram is not trusted next time."""
    _scan(ds)
    (ds / "labels/train/img_001.txt").write_text(f"6 {BOX}\n")  # mtime: now
    reads.clear()
    _scan(ds)
    assert reads == ["img_001.txt"]
    reads.clear()
    entries, _ = _scan(ds)
    assert reads == ["img_001.txt"], "still racy: read again rather than trusted"
    assert entries[1].classes == ((6, 1),)
    age_tree(ds)
    _scan(ds)
    reads.clear()
    _scan(ds)
    assert reads == [], "settled: trusted from now on"


def test_recently_changed_images_folder_is_listed_again(ds) -> None:
    _scan(ds)
    (ds / "images/train/late.jpg").write_bytes((ds / "images/train/img_000.jpg").read_bytes())
    _, scan = _scan(ds)
    assert scan.stats.dirs_listed == 1
    _, scan = _scan(ds)
    assert scan.stats.dirs_listed == 1, "listing observed while racy is not reused"


def test_stopped_read_keeps_what_was_read(ds, reads) -> None:
    calls = {"n": 0}

    def _stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 1  # read one label, then stop

    _scan(ds, stop=_stop)
    assert len(reads) == 1
    reads.clear()
    _scan(ds)
    assert len(reads) == 2, "only the labels the stopped scan didn't read"


def test_same_stem_images_share_one_read(make_dataset, reads) -> None:
    root = make_dataset(train=1, labels={"train/img_000": f"1 {BOX}\n"})
    img = root / "images/train/img_000.jpg"
    (root / "images/train/img_000.png").write_bytes(img.read_bytes())
    age_tree(root)
    entries, _ = _scan(root)
    assert [e.classes for e in entries] == [((1, 1),), ((1, 1),)]
    assert reads == ["img_000.txt"]


@pytest.mark.parametrize("damage", ["garbage", "schema", "root"])
def test_broken_cache_is_discarded(ds, reads, damage) -> None:
    _scan(ds)
    path = cache_file(ds)
    if damage == "garbage":
        path.write_bytes(b"this is not a database" * 100)
        for suffix in ("-wal", "-shm"):
            Path(f"{path}{suffix}").unlink(missing_ok=True)
    else:
        # closing(): `with conn` only commits, and an open handle keeps
        # Windows from deleting the file the scan wants to replace.
        with closing(sqlite3.connect(path)) as conn, conn:
            if damage == "schema":
                conn.execute("PRAGMA user_version=99")
            else:
                conn.execute("UPDATE meta SET value='/somewhere/else' WHERE key='root'")
    reads.clear()
    entries, scan = _scan(ds)
    assert _summary(entries) == EXPECTED
    assert len(reads) == 3, "scanned as if new"
    assert scan.stats.dirs_listed == 2
    reads.clear()
    _scan(ds)
    assert reads == [], "rebuilt"


def test_unwritable_cache_dir_falls_back_to_a_plain_scan(ds, tmp_path, monkeypatch) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    monkeypatch.setattr(index_cache, "cache_dir", lambda: blocker / "index")
    entries, scan = _scan(ds)
    assert _summary(entries) == EXPECTED
    assert not scan.stats.cached


def test_clear_cache(ds) -> None:
    _scan(ds)
    clear_cache(ds)
    assert not has_cache(ds)


def test_cache_is_per_root(ds, make_dataset) -> None:
    other = make_dataset(train=1)
    _scan(ds)
    assert cache_file(ds) != cache_file(other)
    assert not has_cache(other)


@pytest.mark.skipif(sys.platform != "linux", reason="non-UTF-8 file names are a Linux thing")
def test_non_utf8_names(make_dataset, reads) -> None:
    root = make_dataset(train=1)
    img_dir = os.fsencode(root / "images" / "train")
    lbl_dir = os.fsencode(root / "labels" / "train")
    os.makedirs(lbl_dir)
    jpeg = (root / "images/train/img_000.jpg").read_bytes()
    with open(os.path.join(img_dir, b"caf\xe9.jpg"), "wb") as f:
        f.write(jpeg)
    with open(os.path.join(lbl_dir, b"caf\xe9.txt"), "w") as f:
        f.write(f"2 {BOX}\n")
    age_tree(root)
    entries, _ = _scan(root)
    odd = [e for e in entries if "img_000" not in e.image_path]
    assert len(odd) == 1 and odd[0].has_label and odd[0].classes == ((2, 1),)
    reads.clear()
    entries, scan = _scan(root)
    assert scan.stats.dirs_reused == 1, "the listing round-trips"
    assert len(entries) == 2
    assert reads == [os.fsdecode(b"caf\xe9.txt")], "an unstorable label is read each time"

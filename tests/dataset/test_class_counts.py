"""Per-class counts kept in the index, and the loader's GUI-thread streaming
(plan 2.1).

The stats panel used to re-read every label file 5 s after the open and after
every burst of saves. The index now keeps each image's class histogram and
running per-class totals: a save updates them through `update_entry`, and only
unknown histograms are read in the background (`fill_classes`).
"""

from __future__ import annotations

from pathlib import Path

from profannotate.core.dataset.loader import (
    NO_CLASSES,
    DatasetIndex,
    ImageEntry,
    class_histogram,
    iter_entry_chunks,
    load_dataset,
    read_dataset_config,
    read_label_classes,
)
from profannotate.core.dataset.yaml_handler import class_names_of


def _entry(name: str, split: str = "train", classes=None) -> ImageEntry:
    return ImageEntry(f"{name}.jpg", f"{name}.txt", split, has_label=bool(classes), classes=classes)


def _recount(idx: DatasetIndex) -> dict[int, tuple[int, int]]:
    """class_counts() computed the slow way, from every entry."""
    inst: dict[int, int] = {}
    imgs: dict[int, int] = {}
    for e in idx.entries:
        for cid, n in e.classes or ():
            inst[cid] = inst.get(cid, 0) + n
            imgs[cid] = imgs.get(cid, 0) + 1
    return {cid: (inst[cid], imgs[cid]) for cid in inst}


# ── Histograms ────────────────────────────────────────────────────────────────


def test_class_histogram_sorted_and_shared() -> None:
    h = class_histogram([2, 0, 2, 2])
    assert h == ((0, 1), (2, 3))
    assert class_histogram([2, 2, 0, 2]) is h, "equal histograms share one tuple"
    assert class_histogram([]) is NO_CLASSES


def test_read_label_classes(tmp_path: Path) -> None:
    lbl = tmp_path / "a.txt"
    lbl.write_text("0 .5 .5 .1 .1\n\n3 .5 .5 .1 .1 .2 .2 2\nbad line\n0 .1 .1 .1 .1\n")
    assert read_label_classes(str(lbl)) == ((0, 2), (3, 1))
    assert read_label_classes(str(tmp_path / "missing.txt")) == NO_CLASSES
    (tmp_path / "empty.txt").write_text("")
    assert read_label_classes(str(tmp_path / "empty.txt")) == NO_CLASSES


# ── Running totals ────────────────────────────────────────────────────────────


def test_extend_counts_known_histograms(tmp_path: Path) -> None:
    idx = DatasetIndex(root=tmp_path)
    idx.extend(
        [
            _entry("a", classes=((0, 3),)),
            _entry("b", classes=((0, 1), (1, 2))),
            _entry("c"),  # not read yet
            _entry("d", "val", classes=NO_CLASSES),
        ]
    )
    assert idx.class_counts() == {0: (4, 2), 1: (2, 1)}
    assert idx.classes_pending == 1


def test_update_entry_applies_the_difference(tmp_path: Path) -> None:
    idx = DatasetIndex(root=tmp_path)
    idx.extend([_entry("a", classes=((0, 3),)), _entry("b", classes=((0, 1), (1, 2)))])

    idx.update_entry(0, has_label=True, classes=((0, 1), (5, 1)))
    assert idx.class_counts() == {0: (2, 2), 1: (2, 1), 5: (1, 1)} == _recount(idx)

    idx.update_entry(1, has_label=False, classes=NO_CLASSES)
    assert idx.class_counts() == {0: (1, 1), 5: (1, 1)}, "class 1 left with its last image"
    assert idx.classes_pending == 0

    idx.update_entry(0, has_label=True)  # status only; classes untouched
    assert idx.class_counts() == {0: (1, 1), 5: (1, 1)}


def test_first_histogram_from_a_save_counts_as_known(tmp_path: Path) -> None:
    idx = DatasetIndex(root=tmp_path)
    idx.extend([_entry("a"), _entry("b")])
    assert idx.classes_pending == 2
    idx.update_entry(1, has_label=True, classes=((0, 2),))
    assert idx.classes_pending == 1
    assert idx.class_counts() == {0: (2, 1)}


def test_fill_classes_never_overrides_a_save(tmp_path: Path) -> None:
    """A background read can finish after the image was saved; the save is newer."""
    idx = DatasetIndex(root=tmp_path)
    a, b = _entry("a"), _entry("b")
    idx.extend([a, b])
    idx.update_entry(a.gidx, has_label=True, classes=((1, 1),))  # saved meanwhile

    filled = idx.fill_classes([(a, ((0, 9),)), (b, ((0, 2),))])
    assert filled == 1
    assert a.classes == ((1, 1),) and b.classes == ((0, 2),)
    assert idx.class_counts() == {0: (2, 1), 1: (1, 1)} == _recount(idx)


def test_fill_classes_ignores_entries_of_another_index(tmp_path: Path) -> None:
    """Results of a cancelled scan of a previous load must not leak in."""
    old = DatasetIndex(root=tmp_path)
    stranger = _entry("x")
    old.add(stranger)
    idx = DatasetIndex(root=tmp_path)
    idx.extend([_entry("a")])
    assert idx.fill_classes([(stranger, ((0, 1),))]) == 0
    assert idx.class_counts() == {} and idx.classes_pending == 1


def test_reindex_recomputes_class_totals(tmp_path: Path) -> None:
    idx = DatasetIndex(root=tmp_path)
    idx.extend([_entry("b", classes=((0, 1),)), _entry("a", classes=((0, 2), (3, 1)))])
    idx.entries.sort(key=lambda e: e.image_path)
    idx.reindex()
    assert idx.class_counts() == {0: (3, 2), 3: (1, 1)} == _recount(idx)
    assert idx.classes_pending == 0


# ── Class names ───────────────────────────────────────────────────────────────


def test_class_names_of_list_and_mapping() -> None:
    assert class_names_of({"names": ["person", "car"]}) == {0: "person", 1: "car"}
    assert class_names_of({"names": {0: "person", 2: "bike"}}) == {0: "person", 2: "bike"}
    assert class_names_of({"names": {"1": "car", "0": "person", "x": "?"}}) == {
        0: "person",
        1: "car",
    }
    assert class_names_of({}) == {} and class_names_of({"names": "person"}) == {}


def test_dataset_config_carries_class_names(make_dataset) -> None:
    root = make_dataset(train=1, yaml={"names": {0: "person", 1: "car"}, "kpt_shape": [0, 3]})
    cfg = read_dataset_config(root)
    assert cfg.class_names == {0: "person", 1: "car"}
    assert load_dataset(root).class_names == {0: "person", 1: "car"}


def test_sample_dataset_names(sample_dataset) -> None:
    idx = load_dataset(sample_dataset)
    assert idx.class_names == {0: "person"}
    assert idx.num_keypoints == 19


# ── Streaming for the GUI thread ──────────────────────────────────────────────


def test_iter_entry_chunks_are_fresh_and_ordered(make_dataset) -> None:
    root = make_dataset(train=5, val=3)
    chunks = list(iter_entry_chunks(root, chunk_size=3))
    assert [len(c) for c in chunks] == [3, 3, 2]
    flat = [e for c in chunks for e in c]
    assert all(e.gidx == -1 and e.split_pos == -1 for e in flat), "in no index yet"
    assert [e.image_path for e in flat] == [e.image_path for e in load_dataset(root).entries]

    idx = DatasetIndex(root=root)
    for c in chunks:
        idx.extend(c)
    assert [e.split_pos for e in idx.val_entries] == [0, 1, 2]


def test_iter_entry_chunks_empty_dataset(make_dataset) -> None:
    assert list(iter_entry_chunks(make_dataset())) == []

"""Dataset indexing (structured + flat + streaming)."""

from __future__ import annotations

import os

from profannotate.core.dataset.loader import load_dataset, load_flat_dataset, stream_dataset


def test_structured_layout(make_dataset) -> None:
    root = make_dataset(train=3, val=2, labels={"train/img_001": "0 .5 .5 .1 .1\n"})
    idx = load_dataset(root)
    assert idx.total == 5
    assert len(idx.train_entries) == 3 and len(idx.val_entries) == 2
    assert [e.split for e in idx.entries] == ["train"] * 3 + ["val"] * 2
    assert idx.annotated_count == 1
    (labelled,) = [e for e in idx.entries if e.has_label]
    assert labelled.image_path.endswith("img_001.jpg")
    assert labelled.label_path.endswith(os.path.join("labels", "train", "img_001.txt"))


def test_empty_label_file_is_not_annotated(make_dataset) -> None:
    root = make_dataset(train=2, labels={"train/img_000": ""})
    assert load_dataset(root).annotated_count == 0


def test_entries_sorted_by_name_within_split(make_dataset) -> None:
    root = make_dataset(train=12)
    names = [e.image_path.rsplit("img_", 1)[1] for e in load_dataset(root).train_entries]
    assert names == sorted(names)


def test_non_images_ignored(make_dataset) -> None:
    root = make_dataset(train=2)
    (root / "images/train/notes.md").write_text("hi")
    (root / "images/train/.hidden.txt").write_text("x")
    assert load_dataset(root).total == 2


def test_flat_layout(make_dataset) -> None:
    root = make_dataset(train=3, layout="flat", labels={"img_002": "0 .5 .5 .1 .1\n"})
    idx = load_flat_dataset(root)
    assert idx.total == 3
    assert idx.annotated_count == 1
    assert all(e.split == "train" for e in idx.entries)


def test_stream_matches_full_load(make_dataset) -> None:
    root = make_dataset(train=7, val=4, labels={"val/img_000": "0 .5 .5 .1 .1\n"})
    full = load_dataset(root)
    chunks = list(stream_dataset(root, chunk_size=3))
    assert chunks[-1][1] is True, "last yield is final"
    assert all(final is False for _, final in chunks[:-1])
    streamed = chunks[-1][0]
    assert [e.image_path for e in streamed.entries] == [e.image_path for e in full.entries]
    assert streamed.annotated_count == full.annotated_count == 1


def test_kpt_config_read_from_yaml(make_dataset) -> None:
    root = make_dataset(train=1, yaml={"nc": 1, "names": ["p"], "kpt_shape": [3, 3], "keypoint_names": ["a", "b", "c"]})
    idx = load_dataset(root)
    assert idx.num_keypoints == 3
    assert idx.active_keypoint_names == ["a", "b", "c"]


def test_kpt_free_dataset_declared_by_shape(make_dataset) -> None:
    root = make_dataset(train=1, yaml={"nc": 1, "names": ["p"], "kpt_shape": [0, 3]})
    assert load_dataset(root).num_keypoints == 0


# ── O(1) positions and lookups (plan 1.5) ──────────────────────────────────────


def _assert_consistent(idx) -> None:
    """Every entry knows where it sits; the path map and split lists agree."""
    assert len(idx.path_to_gidx) == idx.total
    for g, e in enumerate(idx.entries):
        assert e.gidx == g
        assert idx.path_to_gidx[e.image_path] == g
        assert idx.split_entries(e.split)[e.split_pos] is e
    for split in ("train", "val"):
        assert idx.split_entries(split) == [e for e in idx.entries if e.split == split]
    assert idx.annotated_count == sum(e.has_label for e in idx.entries)


def test_entries_know_their_positions(make_dataset) -> None:
    root = make_dataset(train=4, val=3, labels={"val/img_001": "0 .5 .5 .1 .1\n"})
    idx = load_dataset(root)
    _assert_consistent(idx)
    assert [e.split_pos for e in idx.val_entries] == [0, 1, 2]
    assert [e.gidx for e in idx.val_entries] == [4, 5, 6]


def test_flat_positions_follow_sorted_order(make_dataset) -> None:
    root = make_dataset(train=5, layout="flat")
    idx = load_flat_dataset(root)
    _assert_consistent(idx)
    assert [e.image_path for e in idx.entries] == sorted(e.image_path for e in idx.entries)


def test_entries_compare_by_identity() -> None:
    """Value equality made every list.index() an O(N) walk of tuple compares."""
    from profannotate.core.dataset.loader import ImageEntry

    a = ImageEntry("i.jpg", "i.txt", "train")
    b = ImageEntry("i.jpg", "i.txt", "train")
    assert a != b and a == a
    assert len({a, b}) == 2


def test_lookup_by_path_and_entry(make_dataset) -> None:
    from profannotate.core.dataset.loader import ImageEntry

    idx = load_dataset(make_dataset(train=3, val=2))
    e = idx.val_entries[1]
    assert idx.entry_for_path(e.image_path) is e
    assert idx.entry_for_path("/nope.jpg") is None
    assert idx.gidx_of(e) == e.gidx == 4
    # An entry object from an older index of the same dataset (e.g. a click
    # queued before a reload) resolves by path.
    stale = ImageEntry(e.image_path, e.label_path, e.split)
    assert idx.gidx_of(stale) == 4
    assert idx.gidx_of(ImageEntry("/elsewhere.jpg", "/elsewhere.txt", "train")) is None


def test_step_wraps_within_split(make_dataset) -> None:
    idx = load_dataset(make_dataset(train=3, val=2))
    t, v = idx.train_entries, idx.val_entries
    assert idx.step(t[0], 1) is t[1]
    assert idx.step(t[2], 1) is t[0], "wraps to the split start, never into val"
    assert idx.step(t[0], -1) is t[2]
    assert idx.step(v[1], 1) is v[0]
    assert idx.step(v[0], -3) is v[1]
    split, pos = idx.split_position(v[1])
    assert split is v and pos == 1


def test_update_entry_keeps_counts(make_dataset) -> None:
    idx = load_dataset(make_dataset(train=3, labels={"train/img_000": "0 .5 .5 .1 .1\n"}))
    assert idx.annotated_count == 1
    idx.update_entry(2, has_label=True)
    idx.update_entry(2, has_label=True)  # no change → no double count
    assert idx.entries[2].has_label and idx.annotated_count == 2
    idx.update_entry(0, has_label=False)
    assert idx.annotated_count == 1
    idx.update_entry(1, is_corrupted=True)
    assert idx.corrupted_count == 1


def test_add_and_reindex(tmp_path) -> None:
    from profannotate.core.dataset.loader import DatasetIndex, ImageEntry

    idx = DatasetIndex(root=tmp_path)
    idx.add(ImageEntry("b.jpg", "b.txt", "val", has_label=True))
    idx.add(ImageEntry("a.jpg", "a.txt", "train"))
    _assert_consistent(idx)
    assert idx.val_entries[0].gidx == 0 and idx.train_entries[0].gidx == 1

    # Direct edits to `entries` are picked up by reindex().
    idx.entries.sort(key=lambda e: e.image_path)
    idx.reindex()
    _assert_consistent(idx)
    assert idx.entries[0].image_path == "a.jpg" and idx.entries[0].gidx == 0

    # Entries passed to the constructor are indexed too.
    built = DatasetIndex(root=tmp_path, entries=[ImageEntry("c.jpg", "c.txt", "train")])
    _assert_consistent(built)


def test_stream_partials_have_live_split_lists(make_dataset) -> None:
    """Split lists used to be cached on first access and went stale while the
    stream kept appending."""
    root = make_dataset(train=5, val=4)
    seen = 0
    for idx, _final in stream_dataset(root, chunk_size=2):
        _ = idx.train_entries  # first access used to freeze a stale copy
        _assert_consistent(idx)
        assert len(idx.train_entries) + len(idx.val_entries) == idx.total
        seen += 1
    assert seen >= 4 and idx.total == 9

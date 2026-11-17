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

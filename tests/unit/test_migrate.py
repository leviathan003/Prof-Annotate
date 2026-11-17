"""One-time YOLO-seg import normalization (bare polygon → bbox + polygon)."""

from __future__ import annotations

import pytest

from profannotate.core.annotation.parser import parse_label_file
from profannotate.core.dataset.migrate import looks_like_yolo_seg, normalize_seg_labels
from profannotate.core.dataset.yaml_handler import load_yaml

BARE = "0 0.1 0.1 0.3 0.1 0.3 0.5\n"


def test_detects_bare_polygon_dataset(make_dataset) -> None:
    root = make_dataset(train=1, labels={"train/img_000": BARE})
    assert looks_like_yolo_seg(root)


def test_declared_dataset_is_not_second_guessed(make_dataset) -> None:
    root = make_dataset(train=1, labels={"train/img_000": BARE}, yaml={"nc": 1, "names": ["p"], "kpt_shape": [0, 3]})
    assert not looks_like_yolo_seg(root)


def test_normalize_rewrites_and_declares_kpt_free(make_dataset) -> None:
    root = make_dataset(train=1, labels={"train/img_000": BARE})
    assert normalize_seg_labels(root) == 1
    line = (root / "labels/train/img_000.txt").read_text().strip().split()
    assert len(line) == 1 + 4 + 6  # class + bbox + 3 points
    assert load_yaml(root)["kpt_shape"] == [0, 3]

    (ann,) = parse_label_file(root / "images/train/img_000.jpg", root / "labels/train/img_000.txt", 0).instances
    assert (ann.bbox.cx, ann.bbox.cy, ann.bbox.w, ann.bbox.h) == pytest.approx((0.2, 0.3, 0.2, 0.4))
    assert len(ann.mask.points) == 3


def test_normalize_is_idempotent(make_dataset) -> None:
    root = make_dataset(train=1, labels={"train/img_000": BARE})
    normalize_seg_labels(root)
    after_first = (root / "labels/train/img_000.txt").read_bytes()
    assert normalize_seg_labels(root) == 0
    assert (root / "labels/train/img_000.txt").read_bytes() == after_first

"""Instance matching by bbox IoU (plan 3.3: diff overlay pairs instances by
overlap, not by their position in the label file)."""

from __future__ import annotations

import pytest

from profannotate.core.annotation.matching import bbox_iou, match_instances
from profannotate.core.annotation.models import Annotation, BBox


def box(cx: float, cy: float, w: float = 0.2, h: float = 0.2) -> Annotation:
    return Annotation(class_id=0, bbox=BBox(cx, cy, w, h))


def test_iou_values() -> None:
    a = BBox(0.5, 0.5, 0.2, 0.2)
    assert bbox_iou(a, a) == pytest.approx(1.0)
    assert bbox_iou(a, BBox(0.9, 0.9, 0.1, 0.1)) == 0.0
    # Half overlap along x: inter 0.1*0.2, union 2*0.04 - 0.02
    assert bbox_iou(a, BBox(0.6, 0.5, 0.2, 0.2)) == pytest.approx(0.02 / 0.06)
    assert bbox_iou(BBox(0.5, 0.5, 0, 0), BBox(0.5, 0.5, 0, 0)) == 0.0


def test_reordered_instances_match_by_overlap() -> None:
    old = [box(0.2, 0.2), box(0.8, 0.8), box(0.5, 0.5)]
    new = [box(0.51, 0.5), box(0.21, 0.2), box(0.79, 0.8)]
    pairs, lost, added = match_instances(old, new)
    assert pairs == [(0, 1), (1, 2), (2, 0)]
    assert lost == [] and added == []


def test_added_removed_and_threshold() -> None:
    old = [box(0.2, 0.2), box(0.8, 0.2)]
    new = [box(0.2, 0.21), box(0.5, 0.9)]
    pairs, lost, added = match_instances(old, new)
    assert pairs == [(0, 0)] and lost == [1] and added == [1]
    # A barely overlapping box only matches when the threshold allows it.
    far = [box(0.38, 0.2)]  # IoU 0.053
    assert match_instances([box(0.2, 0.2)], far)[0] == []
    assert match_instances([box(0.2, 0.2)], far, min_iou=0.01)[0] == [(0, 0)]


def test_greedy_takes_the_best_overlap_first() -> None:
    old = [box(0.5, 0.5), box(0.56, 0.5)]
    new = [box(0.55, 0.5)]
    pairs, lost, added = match_instances(old, new)
    assert pairs == [(1, 0)] and lost == [0] and added == []


def test_instances_without_bbox_never_match() -> None:
    old = [Annotation(class_id=0), box(0.5, 0.5)]
    new = [Annotation(class_id=0)]
    pairs, lost, added = match_instances(old, new)
    assert pairs == [] and lost == [0, 1] and added == [0]
    assert match_instances([], []) == ([], [], [])

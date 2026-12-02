"""Auto-annotations pass the canvas's save check (points inside the box)."""

from __future__ import annotations

from profannotate.core.annotation.models import Annotation, BBox, Keypoint, Modality, SegmentationMask
from profannotate.core.inference.filter import conform_to_box, filter_by_modality

ALL = {Modality.BBOX, Modality.KEYPOINTS, Modality.SEGMENTATION}


def _inside(ann: Annotation) -> bool:
    b = ann.bbox
    x0, y0, x1, y1 = b.cx - b.w / 2, b.cy - b.h / 2, b.cx + b.w / 2, b.cy + b.h / 2
    pts = [(k.x, k.y) for k in ann.keypoints or () if k and not (k.x == 0 and k.y == 0 and k.visibility == 0)]
    pts += list(ann.mask.points) if ann.mask else []
    return all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in pts)


def _box() -> BBox:
    return BBox(0.5, 0.5, 0.2, 0.2)  # 0.4 .. 0.6


def test_uncertain_keypoints_outside_become_absent() -> None:
    ann = Annotation(0, bbox=_box(), keypoints=[Keypoint(0.45, 0.5, 1), Keypoint(0.9, 0.9, 1), None])
    out = conform_to_box(ann)
    assert out.keypoints[0] == Keypoint(0.45, 0.5, 1)
    assert out.keypoints[1] == Keypoint(0.0, 0.0, 0)
    assert out.keypoints[2] is None
    assert out.bbox == ann.bbox  # nothing confident outside: the box stays
    assert _inside(out)


def test_visible_keypoints_outside_widen_the_box() -> None:
    ann = Annotation(0, bbox=_box(), keypoints=[Keypoint(0.7, 0.3, 2), Keypoint(0.5, 0.5, 2)])
    out = conform_to_box(ann)
    assert out.keypoints == ann.keypoints
    assert _inside(out) and out.bbox.w > ann.bbox.w and out.bbox.h > ann.bbox.h


def test_absent_keypoints_keep_no_coordinates() -> None:
    ann = Annotation(0, bbox=_box(), keypoints=[Keypoint(0.95, 0.05, 0)])
    assert conform_to_box(ann).keypoints == [Keypoint(0.0, 0.0, 0)]


def test_mask_points_widen_the_box_and_stay_in_the_image() -> None:
    ann = Annotation(0, bbox=_box(), mask=SegmentationMask(points=[(0.3, 0.5), (0.5, 1.0), (0.6, 0.6)]))
    out = conform_to_box(ann)
    assert _inside(out)
    b = out.bbox
    assert b.cy + b.h / 2 <= 1.0 + 1e-12 and b.cx - b.w / 2 >= 0.0


def test_edges_survive_six_decimals() -> None:
    from profannotate.core.annotation.writer import _f

    ann = Annotation(0, bbox=_box(), keypoints=[Keypoint(0.712345678, 0.287654321, 2)])
    out = conform_to_box(ann)
    rounded = BBox(*(float(_f(v)) for v in (out.bbox.cx, out.bbox.cy, out.bbox.w, out.bbox.h)))
    kp = Keypoint(float(_f(out.keypoints[0].x)), float(_f(out.keypoints[0].y)), 2)
    assert _inside(Annotation(0, bbox=rounded, keypoints=[kp]))


def test_filter_conforms_and_drops_unrequested_modalities() -> None:
    ann = Annotation(0, bbox=_box(), keypoints=[Keypoint(0.9, 0.9, 1)], mask=SegmentationMask([(0.5, 0.5)]))
    (out,) = filter_by_modality([ann], {Modality.BBOX, Modality.KEYPOINTS})
    assert out.mask is None and out.keypoints == [Keypoint(0.0, 0.0, 0)]
    assert ann.keypoints == [Keypoint(0.9, 0.9, 1)]  # the input is not changed
    assert filter_by_modality([Annotation(0)], ALL) == []

"""
profannotate/core/inference/filter.py
Turns the model's raw detections into annotations the app accepts: only the
requested modalities, and every point inside its instance's box (the rule
the canvas enforces on save).
"""

from __future__ import annotations

from profannotate.core.annotation.models import Annotation, BBox, Keypoint, Modality

_ABSENT = Keypoint(0.0, 0.0, 0)
_EDGE = 1e-5  # normalized; 0.01 px on a 1000 px image


def filter_by_modality(
    annotations: list[Annotation],
    modalities: set[Modality],
) -> list[Annotation]:
    """
    Return new Annotation objects containing only the requested modalities.
    Original list is not mutated.
    """
    result = []
    for ann in annotations:
        new = Annotation(class_id=ann.class_id)
        if Modality.BBOX in modalities and ann.has_bbox():
            new.bbox = ann.bbox
        if Modality.KEYPOINTS in modalities and ann.has_keypoints():
            new.keypoints = ann.keypoints
        if Modality.SEGMENTATION in modalities and ann.has_mask():
            new.mask = ann.mask
        # Only include if at least one modality survived
        if new.bbox or new.keypoints or new.mask:
            result.append(conform_to_box(new))
    return result


def conform_to_box(ann: Annotation) -> Annotation:
    """Make `ann` pass the canvas's save check (keypoints and mask points lie
    in the box) the way an annotator would:

    - an uncertain keypoint (visibility 1) outside the box becomes absent:
      the model gives every keypoint some confidence, and the faint ones
      land anywhere;
    - a visible keypoint (2) or a mask point outside it widens the box;
    - an absent keypoint (0) keeps no coordinates.

    Returns a new Annotation; `ann` is not changed."""
    if ann.bbox is None:
        return ann
    x0, y0 = ann.bbox.cx - ann.bbox.w / 2, ann.bbox.cy - ann.bbox.h / 2
    x1, y1 = ann.bbox.cx + ann.bbox.w / 2, ann.bbox.cy + ann.bbox.h / 2

    def inside(x: float, y: float) -> bool:
        return x0 <= x <= x1 and y0 <= y <= y1

    keypoints = None
    if ann.keypoints is not None:
        keypoints = []
        for kp in ann.keypoints:
            if kp is None or kp.visibility == 0:
                keypoints.append(_ABSENT if kp is not None else None)
            elif kp.visibility == 1 and not inside(kp.x, kp.y):
                keypoints.append(_ABSENT)
            else:
                keypoints.append(kp)
    grow = [(kp.x, kp.y) for kp in keypoints or () if kp is not None and kp.visibility == 2]
    if ann.mask is not None:
        grow += list(ann.mask.points)
    outside = [(x, y) for x, y in grow if not inside(x, y)]
    if not outside:
        return Annotation(class_id=ann.class_id, bbox=ann.bbox, keypoints=keypoints, mask=ann.mask)
    for x, y in outside:
        # A sub-pixel margin: labels are written with 6 decimals, and a
        # point exactly on the edge must still be inside after a reload.
        x0, y0 = min(x0, x - _EDGE), min(y0, y - _EDGE)
        x1, y1 = max(x1, x + _EDGE), max(y1, y + _EDGE)
    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1)
    box = BBox((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)
    return Annotation(class_id=ann.class_id, bbox=box, keypoints=keypoints, mask=ann.mask)

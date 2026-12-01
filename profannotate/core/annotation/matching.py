"""
profannotate/core/annotation/matching.py
Pairs the instances of two versions of one image's annotations by bbox
overlap, so a diff shows "this person moved" instead of comparing instance 3
with instance 3 (the order of lines in a label file means nothing).

Greedy matching on IoU, highest first, is enough here: instances of the same
image rarely overlap so much that the optimal (Hungarian) assignment differs.
"""

from __future__ import annotations

from profannotate.core.annotation.models import Annotation, BBox


def bbox_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a.cx - a.w / 2, a.cy - a.h / 2, a.cx + a.w / 2, a.cy + a.h / 2
    bx1, by1, bx2, by2 = b.cx - b.w / 2, b.cy - b.h / 2, b.cx + b.w / 2, b.cy + b.h / 2
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def match_instances(
    old: list[Annotation],
    new: list[Annotation],
    min_iou: float = 0.1,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """`(pairs, unmatched_old, unmatched_new)`: pairs `(old_i, new_j)` sorted
    by old_i, matched greedily by bbox IoU (at least `min_iou`, highest first,
    ties by index). Instances without a bbox are never matched."""
    candidates: list[tuple[float, int, int]] = []
    for i, a in enumerate(old):
        if a.bbox is None:
            continue
        for j, b in enumerate(new):
            if b.bbox is None:
                continue
            iou = bbox_iou(a.bbox, b.bbox)
            if iou >= min_iou:
                candidates.append((-iou, i, j))
    candidates.sort()
    used_old: set[int] = set()
    used_new: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _neg, i, j in candidates:
        if i in used_old or j in used_new:
            continue
        used_old.add(i)
        used_new.add(j)
        pairs.append((i, j))
    pairs.sort()
    unmatched_old = [i for i in range(len(old)) if i not in used_old]
    unmatched_new = [j for j in range(len(new)) if j not in used_new]
    return pairs, unmatched_old, unmatched_new

"""Postprocess (plan 4.2): the vectorised path with cv2 NMS gives the same
results as the frozen per-detection reference (postprocess_reference.py),
value for value, on generated model outputs with crowds of overlapping
candidates. The generator is tools/bench_inference.py's, so the benchmark
and the tests exercise the same tensors."""

from __future__ import annotations

import numpy as np
import pytest

from profannotate.config.constants import KEYPOINT_VIS_THRESHOLD
from profannotate.core.inference import postprocess as pp
from tests.inference import postprocess_reference as ref

SIZES = [(1280, 853), (853, 1280), (640, 640), (1024, 535), (300, 1200), (37, 25)]


def _assert_same(new, old) -> None:
    assert len(new) == len(old)
    for a, b in zip(new, old):
        assert a.class_id == b.class_id
        assert a.bbox == b.bbox
        assert a.keypoints == b.keypoints
        assert (a.mask is None) == (b.mask is None)
        if a.mask is not None:
            assert a.mask.points == b.mask.points


@pytest.mark.parametrize("people", [0, 1, 3, 10, 40])
@pytest.mark.parametrize("size", SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_matches_reference(bench_tool, people, size) -> None:
    w, h = size
    out = bench_tool.synthetic_output(people, w, h, seed=people * 7 + w)
    new = pp.postprocess(out, w, h)
    _assert_same(new, ref.postprocess(out, w, h))
    if people:
        assert any(a.mask is not None for a in new), "masks were exercised"


def test_matches_reference_with_several_classes(bench_tool) -> None:
    out = bench_tool.synthetic_output(12, 1024, 768, nc=3, seed=5)
    new = pp.postprocess(out, 1024, 768)
    _assert_same(new, ref.postprocess(out, 1024, 768))
    assert {a.class_id for a in new} <= {0, 1, 2}


@pytest.mark.parametrize("conf,iou", [(0.25, 0.45), (0.5, 0.3), (0.3, 0.7)])
def test_matches_reference_at_other_thresholds(bench_tool, conf, iou) -> None:
    out = bench_tool.synthetic_output(15, 1280, 720, seed=11)
    _assert_same(
        pp.postprocess(out, 1280, 720, conf, iou), ref.postprocess(out, 1280, 720, conf, iou)
    )


def test_without_masks_keeps_everything_else(bench_tool) -> None:
    out = bench_tool.synthetic_output(8, 1280, 853, seed=3)
    full = pp.postprocess(out, 1280, 853)
    lean = pp.postprocess(out, 1280, 853, with_masks=False)
    assert all(a.mask is None for a in lean)
    assert [(a.bbox, a.keypoints) for a in lean] == [(a.bbox, a.keypoints) for a in full]


def test_anchors_first_layout_gives_the_same_result(bench_tool) -> None:
    out = bench_tool.synthetic_output(6, 800, 600, seed=9)
    flipped = dict(out, raw=[np.ascontiguousarray(out["raw"][0].transpose(0, 2, 1)), out["raw"][1]])
    _assert_same(pp.postprocess(flipped, 800, 600), pp.postprocess(out, 800, 600))


def test_contract_keypoint_count_orients_a_small_head(bench_tool) -> None:
    """A head with fewer anchors than channels is read channels-first when
    the engine says how many keypoints the model has."""
    out = bench_tool.synthetic_output(
        1, 640, 640, k=19, anchors=40, per_person=3, clutter=0, seed=2
    )
    assert out["raw"][0].shape[1] > out["raw"][0].shape[2]
    anns = pp.postprocess(dict(out, kpts=19), 640, 640)
    assert len(anns) == 1 and len(anns[0].keypoints) == 19


def test_no_candidates(bench_tool) -> None:
    out = bench_tool.synthetic_output(0, 640, 480, clutter=0, seed=1)
    assert pp.postprocess(out, 640, 480) == []


def test_visibility_buckets(bench_tool) -> None:
    out = bench_tool.synthetic_output(1, 640, 640, k=4, per_person=1, clutter=0, seed=4)
    combined = out["raw"][0]
    off = 4 + 1 + 32
    row = int(np.argmax(combined[0, 4]))
    for i, c in enumerate((0.0, 1e-6, KEYPOINT_VIS_THRESHOLD, 0.99)):
        combined[0, off + 3 * i + 2, row] = c
    (ann,) = pp.postprocess(out, 640, 640)
    assert [k.visibility for k in ann.keypoints] == [0, 1, 2, 2]


def test_extreme_aspect_image_does_not_crash(bench_tool) -> None:
    out = bench_tool.synthetic_output(2, 10000, 1, seed=6)
    anns = pp.postprocess(out, 10000, 1)
    assert all(a.mask is None for a in anns)
    assert all(0.0 <= a.bbox.cx <= 1.0 for a in anns)


# ── NMS ──


def _random_boxes(rng, n):
    xy = rng.uniform(0, 600, (n, 2))
    wh = rng.uniform(5, 150, (n, 2))
    boxes = np.concatenate([xy, xy + wh], axis=1).astype(np.float32)
    scores = rng.permutation(n).astype(np.float32) / n + 0.25  # distinct
    return boxes, scores


@pytest.mark.parametrize("seed", range(20))
def test_nms_parity_with_greedy_reference(seed) -> None:
    rng = np.random.default_rng(seed)
    boxes, scores = _random_boxes(rng, int(rng.integers(1, 400)))
    for iou in (0.3, 0.45, 0.7):
        np.testing.assert_array_equal(pp._nms(boxes, scores, iou), ref._nms(boxes, scores, iou))


def test_nms_keeps_best_first_and_breaks_ties_by_index() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.5, 0.5, 0.9], dtype=np.float32)
    assert pp._nms(boxes, scores, 0.45).tolist() == [2, 0]


def test_nms_empty() -> None:
    assert pp._nms(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), 0.45).size == 0

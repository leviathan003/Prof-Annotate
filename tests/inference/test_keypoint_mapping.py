"""Model keypoints mapped onto a dataset's keypoints keep their slots
(found on the real 19-keypoint dataset: an auto-annotated label with a mask
was written with 17 keypoints, and its mask points were read back as the
last two keypoints)."""

from __future__ import annotations

from profannotate.config.skeleton import BODY_19, WHOLEBODY_133
from profannotate.core.annotation.models import Annotation, BBox, Keypoint, SegmentationMask
from profannotate.core.annotation.parser import parse_label_file
from profannotate.core.annotation.writer import write_label_file
from profannotate.core.annotation.models import ImageAnnotations
from profannotate.ui.dialogs.dataset_wizard import _reindex_keypoints_for_selection

BODY = BODY_19.names_in_order()


def _model_instance(with_mask: bool = True) -> Annotation:
    """A WholeBody-133 detection: keypoint i sits at x = i/1000 so we can
    tell which model keypoint landed in which dataset slot."""
    kps = [Keypoint(0.3 + i / 1000, 0.5, 2) for i in range(WHOLEBODY_133.count)]
    mask = SegmentationMask(points=[(0.31, 0.2), (0.6, 0.2), (0.6, 0.9), (0.31, 0.9)]) if with_mask else None
    return Annotation(0, bbox=BBox(0.45, 0.55, 0.4, 0.8), keypoints=kps, mask=mask)


def _model_index(kp: Keypoint) -> int:
    return round((kp.x - 0.3) * 1000)


def test_every_dataset_name_keeps_its_slot() -> None:
    (out,) = _reindex_keypoints_for_selection([_model_instance()], BODY)
    assert len(out.keypoints) == 19
    w = {v: k for k, v in WHOLEBODY_133.keypoint_names.items()}
    assert _model_index(out.keypoints[BODY.index("left_mouth")]) == w["face-54"]
    assert _model_index(out.keypoints[BODY.index("right_mouth")]) == w["face-48"]
    assert _model_index(out.keypoints[BODY.index("left_ankle")]) == w["left_ankle"]


def test_an_unknown_name_is_absent_in_place() -> None:
    names = ["nose", "third_eye", "left_ankle"]
    (out,) = _reindex_keypoints_for_selection([_model_instance(False)], names)
    assert len(out.keypoints) == 3
    assert out.keypoints[1] is None
    assert _model_index(out.keypoints[2]) == 15  # left_ankle, not shifted left


def test_auto_annotated_label_with_a_mask_round_trips(tmp_path) -> None:
    (inst,) = _reindex_keypoints_for_selection([_model_instance()], BODY)
    img, lbl = tmp_path / "a.jpg", tmp_path / "a.txt"
    assert write_label_file(ImageAnnotations(str(img), str(lbl), [inst]), 19)
    (back,) = parse_label_file(img, lbl, 19).instances
    assert len(back.keypoints) == 19 and back.mask is not None
    assert [(round(k.x, 6), k.visibility) for k in back.keypoints] == [
        (round(k.x, 6), k.visibility) for k in inst.keypoints
    ]
    assert back.mask.points == [(round(x, 6), round(y, 6)) for x, y in inst.mask.points]


def test_writer_always_writes_k_keypoints(tmp_path) -> None:
    short = Annotation(
        0,
        bbox=BBox(0.5, 0.5, 0.4, 0.4),
        keypoints=[Keypoint(0.5, 0.5, 2)] * 17,
        mask=SegmentationMask(points=[(0.4, 0.4), (0.6, 0.4), (0.6, 0.6)]),
    )
    img, lbl = tmp_path / "b.jpg", tmp_path / "b.txt"
    assert write_label_file(ImageAnnotations(str(img), str(lbl), [short]), 19)
    assert len(lbl.read_text().split()) == 1 + 4 + 19 * 3 + 6
    (back,) = parse_label_file(img, lbl, 19).instances
    assert back.mask.points == [(0.4, 0.4), (0.6, 0.4), (0.6, 0.6)]

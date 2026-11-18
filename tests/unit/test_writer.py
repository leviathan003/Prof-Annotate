"""YOLO label writing: canonical serialization, round-trips, atomic replace."""

from __future__ import annotations

from pathlib import Path

import pytest

from profannotate.core.annotation.models import (
    Annotation,
    BBox,
    ImageAnnotations,
    Keypoint,
    SegmentationMask,
)
from profannotate.core.annotation.parser import parse_label_file
from profannotate.core.annotation.writer import _f, label_path_for_image, write_label_file


def _kpts(k: int) -> list[Keypoint]:
    return [Keypoint(0.1 + i * 0.01, 0.2 + i * 0.01, 2 if i % 3 else 1) for i in range(k)]


def _write_and_read(tmp_path: Path, instances: list[Annotation], k: int) -> list[Annotation]:
    lbl = tmp_path / "labels" / "train" / "x.txt"
    ia = ImageAnnotations(
        image_path=str(tmp_path / "x.jpg"), label_path=str(lbl), instances=instances
    )
    assert write_label_file(ia, num_keypoints=k)
    return parse_label_file(ia.image_path, lbl, num_keypoints=k).instances


def _flat(points) -> list[float]:
    return [c for pt in points for c in pt]


def _approx_bbox(a: BBox, b: BBox) -> None:
    assert (a.cx, a.cy, a.w, a.h) == pytest.approx((b.cx, b.cy, b.w, b.h), abs=1e-6)


@pytest.mark.parametrize("k", [0, 17, 133])
def test_roundtrip_bbox_only(tmp_path: Path, k: int) -> None:
    src = [Annotation(0, bbox=BBox(0.5, 0.5, 0.25, 0.125))]
    (out,) = _write_and_read(tmp_path, src, k)
    _approx_bbox(out.bbox, src[0].bbox)
    assert out.mask is None


@pytest.mark.parametrize("k", [4, 17, 133])
def test_roundtrip_pose(tmp_path: Path, k: int) -> None:
    src = [Annotation(2, bbox=BBox(0.5, 0.5, 0.4, 0.8), keypoints=_kpts(k))]
    (out,) = _write_and_read(tmp_path, src, k)
    assert out.class_id == 2
    assert len(out.keypoints) == k
    for a, b in zip(out.keypoints, src[0].keypoints):
        assert (a.x, a.y, a.visibility) == pytest.approx((b.x, b.y, b.visibility), abs=1e-6)


@pytest.mark.parametrize("k", [4, 17, 133])
def test_roundtrip_combined(tmp_path: Path, k: int) -> None:
    poly = SegmentationMask([(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)])
    src = [Annotation(0, bbox=BBox(0.5, 0.5, 0.2, 0.2), keypoints=_kpts(k), mask=poly)]
    (out,) = _write_and_read(tmp_path, src, k)
    assert len(out.keypoints) == k
    assert _flat(out.mask.points) == pytest.approx(_flat(poly.points))


def test_bbox_plus_mask_without_kpts_is_padded_and_unambiguous(tmp_path: Path) -> None:
    k = 17
    poly = SegmentationMask([(0.4, 0.4), (0.6, 0.4), (0.5, 0.6)])
    src = [Annotation(0, bbox=BBox(0.5, 0.5, 0.2, 0.2), mask=poly)]
    (out,) = _write_and_read(tmp_path, src, k)
    _approx_bbox(out.bbox, src[0].bbox)  # bbox NOT mis-read as polygon vertices
    assert _flat(out.mask.points) == pytest.approx(_flat(poly.points))


def test_seg_dataset_k0_bbox_plus_polygon(tmp_path: Path) -> None:
    poly = SegmentationMask([(0.4, 0.4), (0.6, 0.4), (0.5, 0.6)])
    src = [Annotation(1, bbox=BBox(0.5, 0.5, 0.2, 0.2), mask=poly)]
    (out,) = _write_and_read(tmp_path, src, 0)
    _approx_bbox(out.bbox, src[0].bbox)
    assert _flat(out.mask.points) == pytest.approx(_flat(poly.points))


def test_mask_without_bbox_gets_derived_bbox(tmp_path: Path) -> None:
    poly = SegmentationMask([(0.2, 0.2), (0.4, 0.2), (0.4, 0.6)])
    (out,) = _write_and_read(tmp_path, [Annotation(0, mask=poly)], 0)
    assert out.bbox is not None
    _approx_bbox(out.bbox, BBox(0.3, 0.4, 0.2, 0.4))


def test_kpts_without_bbox_get_synthesized_bbox(tmp_path: Path) -> None:
    kp = [Keypoint(0.2, 0.2, 2), Keypoint(0.4, 0.6, 2)]
    (out,) = _write_and_read(tmp_path, [Annotation(0, keypoints=kp)], 2)
    assert out.bbox is not None
    assert len(out.keypoints) == 2


def test_none_keypoint_slots_serialize_as_zeros(tmp_path: Path) -> None:
    kp = [Keypoint(0.2, 0.2, 2), None, Keypoint(0.4, 0.6, 1)]
    (out,) = _write_and_read(
        tmp_path, [Annotation(0, bbox=BBox(0.3, 0.4, 0.2, 0.4), keypoints=kp)], 3
    )
    assert (out.keypoints[1].x, out.keypoints[1].y, out.keypoints[1].visibility) == (0, 0, 0)


def test_output_is_deterministic_and_canonical(tmp_path: Path) -> None:
    src = [
        Annotation(0, bbox=BBox(0.5, 0.25, 0.1, 0.2)),
        Annotation(1, bbox=BBox(0.1, 0.1, 0.1, 0.1)),
    ]
    lbl = tmp_path / "x.txt"
    ia = ImageAnnotations(str(tmp_path / "x.jpg"), str(lbl), src)
    write_label_file(ia, 0)
    first = lbl.read_bytes()
    write_label_file(ia, 0)
    assert lbl.read_bytes() == first
    assert first == b"0 0.5 0.25 0.1 0.2\n1 0.1 0.1 0.1 0.1\n"


def test_empty_instances_writes_empty_file(tmp_path: Path) -> None:
    lbl = tmp_path / "x.txt"
    lbl.write_text("0 0.5 0.5 0.1 0.1\n")
    assert write_label_file(ImageAnnotations(str(tmp_path / "x.jpg"), str(lbl), []), 17)
    assert lbl.read_bytes() == b""


def test_no_temp_files_left_behind(tmp_path: Path) -> None:
    _write_and_read(tmp_path, [Annotation(0, bbox=BBox(0.5, 0.5, 0.1, 0.1))], 0)
    leftovers = list((tmp_path / "labels" / "train").glob(".profannotate_*"))
    assert leftovers == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.5, "0.5"), (1.0, "1"), (0.0, "0"), (0.1234567, "0.123457"), (0.100000, "0.1")],
)
def test_float_format(value: float, expected: str) -> None:
    assert _f(value) == expected


def test_label_path_for_image_structured() -> None:
    root = Path("/data/proj")
    assert label_path_for_image(root, root / "images" / "train" / "x.jpg") == (
        root / "labels" / "train" / "x.txt"
    )


def test_label_path_for_image_ancestor_named_images_regression() -> None:
    root = Path("/srv/images/dataset")
    assert label_path_for_image(root, root / "images" / "val" / "y.png") == (
        root / "labels" / "val" / "y.txt"
    )


def test_label_path_for_image_out_of_root_falls_back() -> None:
    assert label_path_for_image(Path("/a/b"), Path("/c/images/train/z.jpg")) == Path(
        "/c/labels/train/z.txt"
    )


@pytest.mark.skipif(__import__("sys").platform == "win32", reason="POSIX permission bits")
def test_label_file_is_not_private(tmp_path: Path) -> None:
    """Regression: labels were saved 0600 (mkstemp's mode), unreadable by other
    users of a shared dataset. New labels must get the umask default (0644)."""
    import stat

    from profannotate.utils.fs import default_file_mode

    _write_and_read(tmp_path, [Annotation(0, bbox=BBox(0.5, 0.5, 0.1, 0.1))], 0)
    lbl = tmp_path / "labels" / "train" / "x.txt"
    assert stat.S_IMODE(lbl.stat().st_mode) == default_file_mode()


def test_failed_write_returns_false_and_keeps_old_label(tmp_path: Path, monkeypatch) -> None:
    from profannotate.utils import fs

    lbl = tmp_path / "x.txt"
    lbl.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    monkeypatch.setattr(fs.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("ro")))
    ia = ImageAnnotations(
        str(tmp_path / "x.jpg"), str(lbl), [Annotation(1, bbox=BBox(0.2, 0.2, 0.1, 0.1))]
    )
    assert write_label_file(ia, 0) is False
    assert lbl.read_text(encoding="utf-8") == "0 0.5 0.5 0.1 0.1\n"
    assert list(tmp_path.glob(".profannotate_*")) == []

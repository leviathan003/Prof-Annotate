"""YOLO label parsing: every line shape the app reads, plus malformed input."""

from __future__ import annotations

from pathlib import Path

import pytest

from profannotate.core.annotation.parser import parse_label_file


def _parse(tmp_path: Path, text: str, k: int):
    lbl = tmp_path / "x.txt"
    lbl.write_text(text, encoding="utf-8")
    return parse_label_file(tmp_path / "x.jpg", lbl, num_keypoints=k)


def _kpts(k: int, start: float = 0.1) -> list[str]:
    out: list[str] = []
    for i in range(k):
        out += [f"{start + i * 0.01:.2f}", f"{start + i * 0.02:.2f}", "2"]
    return out


def test_missing_label_file_is_empty_not_error(tmp_path: Path) -> None:
    res = parse_label_file(tmp_path / "a.jpg", tmp_path / "a.txt", num_keypoints=17)
    assert res.instances == []
    assert not res.is_corrupted


def test_empty_file(tmp_path: Path) -> None:
    assert _parse(tmp_path, "", 17).instances == []
    assert _parse(tmp_path, "\n\n   \n", 17).instances == []


def test_bbox_only(tmp_path: Path) -> None:
    (ann,) = _parse(tmp_path, "3 0.5 0.4 0.2 0.1\n", 17).instances
    assert ann.class_id == 3
    assert (ann.bbox.cx, ann.bbox.cy, ann.bbox.w, ann.bbox.h) == (0.5, 0.4, 0.2, 0.1)
    assert ann.keypoints is None and ann.mask is None


def test_pose_line(tmp_path: Path) -> None:
    k = 17
    line = " ".join(["0", "0.5", "0.5", "0.3", "0.6", *_kpts(k)])
    (ann,) = _parse(tmp_path, line, k).instances
    assert len(ann.keypoints) == k
    assert ann.keypoints[0].x == pytest.approx(0.1)
    assert ann.keypoints[0].visibility == 2
    assert ann.mask is None


def test_combined_bbox_kpts_polygon(tmp_path: Path) -> None:
    k = 4  # even K: the case that used to be mis-read as seg-only
    poly = ["0.4", "0.4", "0.6", "0.4", "0.6", "0.6", "0.4", "0.6"]
    line = " ".join(["1", "0.5", "0.5", "0.2", "0.2", *_kpts(k), *poly])
    (ann,) = _parse(tmp_path, line, k).instances
    assert len(ann.keypoints) == k
    assert ann.mask is not None and len(ann.mask.points) == 4
    assert ann.bbox.w == pytest.approx(0.2)


def test_bare_polygon_gets_derived_bbox(tmp_path: Path) -> None:
    # In a pose dataset (K=17) a 6-value line can only be a bare polygon.
    (ann,) = _parse(tmp_path, "0 0.1 0.1 0.3 0.1 0.3 0.5\n", 17).instances
    assert ann.mask is not None and len(ann.mask.points) == 3
    # bbox derived from polygon extent
    assert ann.bbox.cx == pytest.approx(0.2)
    assert ann.bbox.cy == pytest.approx(0.3)
    assert ann.bbox.w == pytest.approx(0.2)
    assert ann.bbox.h == pytest.approx(0.4)


def test_k0_polygon_line_is_canonical_bbox_plus_polygon(tmp_path: Path) -> None:
    # Keypoint-free datasets store `class bbox <polygon>`; bare polygons are
    # rewritten on import by core.dataset.migrate, so K=0 reads bbox first.
    line = "0 0.5 0.5 0.2 0.2 0.4 0.4 0.6 0.4 0.5 0.6\n"
    (ann,) = _parse(tmp_path, line, 0).instances
    assert (ann.bbox.cx, ann.bbox.w) == (0.5, 0.2)
    assert len(ann.mask.points) == 3


def test_multiple_instances_keep_order(tmp_path: Path) -> None:
    text = "0 0.1 0.1 0.1 0.1\n2 0.2 0.2 0.1 0.1\n1 0.3 0.3 0.1 0.1\n"
    assert [a.class_id for a in _parse(tmp_path, text, 17).instances] == [0, 2, 1]


def test_file_kpt_count_detected_when_dataset_default_differs(tmp_path: Path) -> None:
    # Dataset default says 133 kpts, but this file was written with 17.
    line = " ".join(["0", "0.5", "0.5", "0.3", "0.6", *_kpts(17)])
    (ann,) = _parse(tmp_path, line, 133).instances
    assert len(ann.keypoints) == 17


@pytest.mark.parametrize(
    "bad",
    [
        "x 0.5 0.5 0.1 0.1",  # non-int class
        "0 0.5 0.5 0.1",  # too few fields
        "0 0.5 abc 0.1 0.1",  # non-float value
    ],
)
def test_malformed_lines_are_skipped_not_fatal(tmp_path: Path, bad: str) -> None:
    text = f"{bad}\n0 0.5 0.5 0.2 0.2\n"
    res = _parse(tmp_path, text, 17)
    assert len(res.instances) == 1
    assert res.instances[0].bbox.w == 0.2


def test_crlf_and_trailing_whitespace(tmp_path: Path) -> None:
    lbl = tmp_path / "x.txt"
    lbl.write_bytes(b"0 0.5 0.5 0.2 0.2  \r\n1 0.1 0.1 0.1 0.1\r\n")
    res = parse_label_file(tmp_path / "x.jpg", lbl, num_keypoints=17)
    assert [a.class_id for a in res.instances] == [0, 1]

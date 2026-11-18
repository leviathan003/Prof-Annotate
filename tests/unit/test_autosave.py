"""Crash-session store: round-trip, per-dataset keys, atomic write."""

from __future__ import annotations

from pathlib import Path

from profannotate.core.annotation.models import (
    Annotation,
    BBox,
    ImageAnnotations,
    Keypoint,
    SegmentationMask,
)
from profannotate.core.recovery import autosave
from profannotate.core.recovery.autosave import clear_session, load_session, save_session


def _ann(tmp_path: Path, name: str = "a") -> ImageAnnotations:
    inst = Annotation(
        1,
        bbox=BBox(0.5, 0.5, 0.4, 0.4),
        keypoints=[Keypoint(0.4, 0.4, 2), None, Keypoint(0.6, 0.6, 1)],
        mask=SegmentationMask([(0.4, 0.4), (0.6, 0.4), (0.6, 0.6)]),
    )
    return ImageAnnotations(str(tmp_path / f"{name}.jpg"), str(tmp_path / f"{name}.txt"), [inst])


def test_roundtrip(tmp_path: Path) -> None:
    ann = _ann(tmp_path)
    assert save_session(tmp_path, {ann.image_path: ann})
    got = load_session(tmp_path)
    assert got is not None and list(got) == [ann.image_path]
    (inst,) = got[ann.image_path].instances
    src = ann.instances[0]
    assert inst.class_id == 1
    assert (inst.bbox.cx, inst.bbox.cy, inst.bbox.w, inst.bbox.h) == (0.5, 0.5, 0.4, 0.4)
    assert inst.keypoints[1] is None
    assert (inst.keypoints[2].x, inst.keypoints[2].visibility) == (0.6, 1)
    assert inst.mask.points == src.mask.points
    assert got[ann.image_path].label_path == ann.label_path


def test_sessions_are_per_dataset(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    ann = _ann(a)
    save_session(a, {ann.image_path: ann})
    assert load_session(b) is None
    assert load_session(a) is not None


def test_clear(tmp_path: Path) -> None:
    ann = _ann(tmp_path)
    save_session(tmp_path, {ann.image_path: ann})
    clear_session(tmp_path)
    assert load_session(tmp_path) is None
    clear_session(tmp_path)  # idempotent


def test_corrupt_session_is_ignored(tmp_path: Path) -> None:
    ann = _ann(tmp_path)
    save_session(tmp_path, {ann.image_path: ann})
    autosave._path(tmp_path).write_text("{not json", encoding="utf-8")
    assert load_session(tmp_path) is None


def test_failed_save_keeps_previous_session(tmp_path: Path, monkeypatch) -> None:
    from profannotate.utils import fs

    first = _ann(tmp_path, "first")
    save_session(tmp_path, {first.image_path: first})
    monkeypatch.setattr(fs.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("full")))
    second = _ann(tmp_path, "second")
    assert save_session(tmp_path, {second.image_path: second}) is False
    monkeypatch.undo()
    assert list(load_session(tmp_path)) == [first.image_path]

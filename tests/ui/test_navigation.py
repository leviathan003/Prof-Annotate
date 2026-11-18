"""Autosave on navigation (plan 1.3).

- Autosave marks the image whose annotations were written, not `_current_entry`.
- Navigation runs the same bbox validation as Ctrl+S and never writes invalid
  labels; quitting with invalid edits parks them in the crash session.
- A failed write keeps the edits as unsaved instead of dropping them.
- Switching datasets flushes the old dataset's work into its own session.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from profannotate.core.annotation.models import Annotation, BBox, SegmentationMask
from profannotate.core.recovery.autosave import load_session

from .conftest import BBOX_YAML

pytestmark = pytest.mark.gui

GOOD = Annotation(0, bbox=BBox(0.5, 0.5, 0.4, 0.4))
# Mask point (0.05, 0.05) lies outside the box → fails the Ctrl+S check.
BAD = Annotation(
    0,
    bbox=BBox(0.5, 0.5, 0.2, 0.2),
    mask=SegmentationMask([(0.05, 0.05), (0.55, 0.45), (0.55, 0.55)]),
)


def _edit(win, inst: Annotation) -> None:
    canvas = win._canvas
    canvas._undo.push(canvas._annotations)
    canvas._annotations.add_instance(inst)
    canvas._rebuild_overlays()
    canvas._mark_dirty()


def _label(root: Path, i: int) -> Path:
    return root / "labels" / "train" / f"img_{i:03d}.txt"


def _image(root: Path, i: int) -> str:
    return str(root / "images" / "train" / f"img_{i:03d}.jpg")


@pytest.fixture
def ds(make_dataset):
    return make_dataset(train=3, yaml=BBOX_YAML)


def test_navigate_autosaves_valid_edits(main_window, open_dataset, ds) -> None:
    win = main_window
    open_dataset(win, ds)
    _edit(win, GOOD)
    win._navigate_next()
    assert _label(ds, 0).read_text(encoding="utf-8").startswith("0 0.5")
    assert win._current_entry.image_path == _image(ds, 1)
    assert _image(ds, 0) not in win._dirty_map
    assert _image(ds, 0) not in win._file_explorer._model._unsaved


def test_autosave_marks_the_canvas_image_not_current_entry(
    main_window, open_dataset, ds, stalled_canvas_loads
) -> None:
    """While B is still loading the canvas shows A. Edits made then belong to
    A, and saving them must mark A saved — the old code marked B."""
    win = main_window
    open_dataset(win, ds)
    stalled_canvas_loads(win._canvas)
    win._navigate_next()  # B requested, decode never completes
    assert win._current_entry.image_path == _image(ds, 1)
    assert win._canvas.image_path == _image(ds, 0)

    _edit(win, GOOD)
    model = win._file_explorer._model
    assert _image(ds, 0) in model._unsaved

    win._navigate_next()  # → C; autosaves the canvas's A edits
    assert _label(ds, 0).read_text(encoding="utf-8").strip()
    assert _image(ds, 0) not in model._unsaved
    assert _image(ds, 0) not in win._dirty_map
    entries = {e.image_path: e for e in win._dataset_index.entries}
    assert entries[_image(ds, 0)].has_label is True
    assert entries[_image(ds, 1)].has_label is False, "B was never edited"


def test_navigation_blocked_by_bbox_violation(main_window, open_dataset, ds, dialogs) -> None:
    win = main_window
    open_dataset(win, ds)
    before = _label(ds, 0).read_text(encoding="utf-8") if _label(ds, 0).exists() else ""
    _edit(win, BAD)
    win._navigate_next()
    assert dialogs.errors, "the violation warning was shown"
    assert win._current_entry.image_path == _image(ds, 0), "stayed on the image"
    assert win._canvas.is_dirty()
    after = _label(ds, 0).read_text(encoding="utf-8") if _label(ds, 0).exists() else ""
    assert after == before, "invalid edits were written to disk"
    assert _image(ds, 0) in win._dirty_map


def test_ctrl_s_and_navigation_share_the_check(main_window, open_dataset, ds, dialogs) -> None:
    win = main_window
    open_dataset(win, ds)
    _edit(win, BAD)
    win._canvas._save()
    assert len(dialogs.errors) == 1
    assert win._canvas.is_dirty()
    win._navigate_next()
    assert len(dialogs.errors) == 2


def test_close_with_violation_parks_edits_in_session(main_window, open_dataset, ds) -> None:
    win = main_window
    open_dataset(win, ds)
    _edit(win, BAD)
    win.close()
    session = load_session(ds)
    assert session is not None and _image(ds, 0) in session
    assert not _label(ds, 0).exists() or not _label(ds, 0).read_text(encoding="utf-8").strip()


def test_failed_write_keeps_edits_unsaved(
    main_window, open_dataset, ds, monkeypatch, qtbot
) -> None:
    from profannotate.core.annotation import writer

    win = main_window
    open_dataset(win, ds)
    _edit(win, GOOD)
    monkeypatch.setattr(writer, "write_label_file", lambda *a, **k: False)
    win._navigate_next()
    assert win._current_entry.image_path == _image(ds, 1), "a read-only dataset stays browsable"
    assert _image(ds, 0) in win._dirty_map
    assert _image(ds, 0) in win._file_explorer._model._unsaved

    win._navigate_prev()  # back to A: the edits are shown, still dirty
    qtbot.waitUntil(lambda: win._canvas.image_path == _image(ds, 0), timeout=3000)
    assert win._canvas.is_dirty()
    assert len(win._canvas._annotations.instances) == 1


def test_switching_dataset_flushes_old_work(main_window, open_dataset, make_dataset) -> None:
    win = main_window
    first = make_dataset(train=2, yaml=BBOX_YAML)
    second = make_dataset(train=2, yaml=BBOX_YAML)
    open_dataset(win, first)
    _edit(win, GOOD)
    open_dataset(win, second)
    assert _label(first, 0).read_text(encoding="utf-8").strip(), "edits written before switching"
    assert load_session(second) is None, "old dataset's edits leaked into the new session"
    assert win._dirty_map == {}


def test_switching_dataset_with_invalid_edits_keeps_them_in_old_session(
    main_window, open_dataset, make_dataset
) -> None:
    win = main_window
    first = make_dataset(train=2, yaml=BBOX_YAML)
    second = make_dataset(train=2, yaml=BBOX_YAML)
    open_dataset(win, first)
    _edit(win, BAD)
    open_dataset(win, second)
    session = load_session(first)
    assert session is not None and _image(first, 0) in session
    assert win._dirty_map == {}

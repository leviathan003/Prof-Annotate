"""MainWindow driven on the committed 19-keypoint sample dataset through the
real open path (`_open_dataset`)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.gui


def _lines(label: str | Path) -> list[str]:
    return [ln for ln in Path(label).read_text(encoding="utf-8").splitlines() if ln.strip()]


@pytest.fixture
def opened(main_window, sample_dataset, qtbot, dialogs):
    win = main_window
    win._open_dataset(sample_dataset)
    qtbot.waitUntil(
        lambda: (
            getattr(win, "_progress_dlg", None) is None
            and win._canvas.image_path is not None
            and win._dataset_index is not None
        ),
        timeout=5000,
    )
    return win


def _wait_shown(win, qtbot) -> None:
    qtbot.waitUntil(lambda: win._canvas.image_path == win._current_entry.image_path, timeout=3000)


def test_opens_without_prompts(opened, dialogs) -> None:
    assert dialogs.errors == [] and dialogs.confirms == []
    assert opened._dataset_index.num_keypoints == 19


def test_walk_every_image(opened, qtbot) -> None:
    win = opened
    seen = []
    for _ in range(len(win._dataset_index.train_entries)):
        _wait_shown(win, qtbot)
        ann = win._canvas._annotations
        assert len(ann.instances) == len(_lines(win._current_entry.label_path))
        assert all(len(i.keypoints) == 19 and i.mask is None for i in ann.instances)
        seen.append(Path(ann.image_path).name)
        win._navigate_next()
    assert seen == [f"train_{i:03d}.jpg" for i in range(1, 9)]
    _wait_shown(win, qtbot)
    assert Path(win._canvas.image_path).name == "train_001.jpg", "wraps within the split"


def test_class_distribution_reaches_stats_panel(opened, qtbot) -> None:
    qtbot.waitUntil(lambda: bool(opened._stats_panel._class_counts), timeout=8000)
    assert opened._stats_panel._class_counts == {0: 99}


def test_keypoint_edit_autosaves_only_that_point(opened, qtbot) -> None:
    win = opened
    _wait_shown(win, qtbot)
    canvas = win._canvas
    ann = canvas._annotations
    label = Path(ann.label_path)
    before = [[float(v) for v in ln.split()] for ln in _lines(label)]
    inst = ann.instances[0]
    k = next(i for i, kp in enumerate(inst.keypoints) if kp and kp.visibility > 0)
    canvas._undo.push(ann)
    inst.keypoints[k].x += 0.001
    canvas._mark_dirty()
    win._navigate_next()
    after = [[float(v) for v in ln.split()] for ln in _lines(label)]
    expected = [row[:] for row in before]
    expected[0][5 + 3 * k] += 0.001
    for a, e in zip(after, expected):
        assert a == pytest.approx(e, abs=2e-6)


def test_bulk_kpt_removal_undo_restores_files_and_layout(opened, qtbot) -> None:
    """Regression: Signal(dict) emptied the undo payload, so Ctrl+Z restored
    nothing; once restored, the index kept K=14 and parsed 19-kpt lines as
    13 kpts + a polygon."""
    from profannotate.ui.dialogs.kpt_bulk_edit_dialog import _BulkKptWorker

    win = opened
    root = win._dataset_root
    snapshot = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    got: list = []
    worker = _BulkKptWorker(root, {0, 1, 2, 3, 4}, win._dataset_index.active_keypoint_names)
    worker.finished.connect(win._on_bulk_kpt_done)
    worker.finished.connect(got.append)
    worker.run()
    assert len(got[0]) == 11, "10 labels + data.yaml backed up"
    qtbot.waitUntil(
        lambda: win._dataset_index is not None and win._dataset_index.num_keypoints == 14,
        timeout=5000,
    )
    _wait_shown(win, qtbot)

    win._on_global_undo()
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == snapshot
    qtbot.waitUntil(
        lambda: win._dataset_index is not None and win._dataset_index.num_keypoints == 19,
        timeout=5000,
    )
    for _ in range(3):
        _wait_shown(win, qtbot)
        assert win._canvas._num_keypoints == 19
        assert all(
            len(i.keypoints) == 19 and i.mask is None for i in win._canvas._annotations.instances
        )
        win._navigate_next()

"""Fixtures for widget-level tests (pytest-qt, offscreen).

Modal dialogs would block a headless run, so `dialogs` replaces `exec` on the
Professor's error and confirm dialogs with recorders that return a scripted
answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from PySide6.QtWidgets import QDialog

ACCEPT = int(QDialog.DialogCode.Accepted.value)
REJECT = int(QDialog.DialogCode.Rejected.value)

# A keypoint-free dataset (kpt_shape [0, 3]) opens without the keypoint
# selection prompts, so tests drive the window with no dialogs at all.
BBOX_YAML = {"nc": 1, "names": ["person"], "kpt_shape": [0, 3]}


@dataclass
class DialogRecorder:
    errors: list[str] = field(default_factory=list)
    confirms: list[str] = field(default_factory=list)
    confirm_answer: int = REJECT


@pytest.fixture
def dialogs(monkeypatch) -> DialogRecorder:
    from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog
    from profannotate.ui.dialogs.error_dialog import ErrorDialog

    rec = DialogRecorder()

    def _error_exec(self) -> int:
        rec.errors.append(type(self).__name__)
        return ACCEPT

    def _confirm_exec(self) -> int:
        rec.confirms.append(self.windowTitle() or type(self).__name__)
        return rec.confirm_answer

    monkeypatch.setattr(ErrorDialog, "exec", _error_exec)
    monkeypatch.setattr(ConfirmDialog, "exec", _confirm_exec)
    return rec


@pytest.fixture
def main_window(qtbot, dialogs):
    from profannotate.ui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    win.show()
    return win


@pytest.fixture
def open_dataset(qtbot):
    """open_dataset(win, root) → streams the index and waits for the first image."""

    def _open(win, root: Path) -> None:
        win._start_index_load(Path(root), flat=False, gen_yaml=False)
        qtbot.waitUntil(
            lambda: (
                getattr(win, "_progress_dlg", None) is None
                and win._canvas.image_path is not None
                and win._canvas.image_path.startswith(str(root))
            ),
            timeout=5000,
        )

    return _open


class FakePool:
    """Stands in for the canvas QThreadPool: records tasks, never runs them,
    so tests decide exactly when (and in which order) each decode completes."""

    def __init__(self) -> None:
        self.tasks: list = []

    def start(self, task, priority: int = 0) -> None:  # noqa: ARG002
        self.tasks.append(task)

    def clear(self) -> None:
        self.tasks.clear()

    def waitForDone(self, msecs: int = -1) -> bool:  # noqa: ARG002, N802
        return True


@pytest.fixture
def stalled_canvas_loads():
    """stalled_canvas_loads(canvas) → FakePool; image decodes stay in flight."""

    def _stall(canvas) -> FakePool:
        canvas._ensure_loader()
        pool = FakePool()
        canvas._pool = pool
        canvas._rgb_cache.clear()
        canvas._inflight.clear()
        return pool

    return _stall

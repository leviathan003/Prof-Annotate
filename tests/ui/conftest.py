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
        win.dataset.start_index_load(Path(root), flat=False, gen_yaml=False)
        qtbot.waitUntil(
            lambda: (
                win.progress.dialog is None
                and win.canvas.image_path is not None
                and win.canvas.image_path.startswith(str(root))
            ),
            timeout=5000,
        )

    return _open


class StalledLoads:
    """Stands in for the prefetcher's thread pool: jobs stay queued until a
    test runs them (`deliver`), so tests decide exactly when, and in which
    order, each decode completes."""

    def __init__(self, prefetcher) -> None:
        from PySide6.QtCore import QCoreApplication

        self.p = prefetcher
        if prefetcher._pool is not None:  # let real decodes finish and land
            prefetcher._queue.clear()
            prefetcher._pool.waitForDone(5000)
            QCoreApplication.processEvents()
        prefetcher.clear()
        prefetcher._pool = self
        with prefetcher._drain_lock:
            prefetcher._drain_count[0] = 0
        self.started = 0

    # QThreadPool surface the prefetcher uses
    def start(self, task, priority: int = 0) -> None:  # noqa: ARG002
        self.started += 1  # the drain task never runs

    def waitForDone(self, msecs: int = -1) -> bool:  # noqa: ARG002, N802
        return True

    def queued(self) -> list[str]:
        """Queued paths, next to run first."""
        return self.p._queue.order()

    def take(self, path: str):
        """Start `path`'s job without finishing it (it is "running")."""
        job = self.p._queue.take(path)
        assert job is not None, f"nothing queued for {path}"
        return job

    def finish(self, job, *, fail: bool = False) -> None:
        from profannotate.ui.widgets.image_prefetcher import _run_job

        res = _run_job(job)
        if fail:  # the image is unreadable; its label is still parsed
            res.image, res.image_failed = None, job.want_image
        self.p._on_result(res)

    def deliver(self, path: str, *, fail: bool = False) -> None:
        self.finish(self.take(path), fail=fail)


@pytest.fixture
def stalled_canvas_loads():
    """stalled_canvas_loads(canvas) -> StalledLoads; decodes stay queued."""

    def _stall(canvas) -> StalledLoads:
        return StalledLoads(canvas.prefetcher)

    return _stall

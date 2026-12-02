"""End-to-end release scenario (1.2.0 RC): one annotator's whole day through
the real window, the real model and real git, as the manual RC matrix walks
it — open, draw with the tool strip and the mouse, save, auto-annotate,
mark done, share and push, a second annotator's conflicting change, resolve,
quit and resume, then a crash and its recovery.

Each step asserts what the annotator would see (canvas, Instances tab,
navigation strip, status chips, files on disk, the other clone)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QPointF, Qt

from profannotate.core.annotation.models import Annotation, BBox
from profannotate.utils import settings

from ..collab.conftest import bare_remote, clone, git_env  # noqa: F401 (fixtures)
from .conftest import ACCEPT, BBOX_YAML

pytestmark = [pytest.mark.gui, pytest.mark.git, pytest.mark.slow]

LABEL = "labels/train/img_000.txt"
ONE = "0 0.5 0.5 0.2 0.2\n"
BOBS = "0 0.25 0.25 0.1 0.1\n0 0.75 0.75 0.1 0.1\n0 0.5 0.2 0.1 0.1\n"


@pytest.fixture(autouse=True)
def alice(monkeypatch):
    monkeypatch.setattr(settings, "annotator", lambda: ("Alice", "alice@lab.org"))


def _open(win, root: Path, qtbot) -> None:
    win.dataset.open_dataset(root)
    qtbot.waitUntil(
        lambda: (
            win.progress.dialog is None
            and win.canvas.image_path is not None
            and win.canvas.image_path.startswith(str(root.resolve()))
            and win.collab.active
            and not win.collab._loading
        ),
        timeout=8000,
    )


def _name(win) -> str:
    return Path(win.canvas.image_path).name


def _drag_box(win, qtbot, x0: float, y0: float, x1: float, y1: float) -> None:
    """Press-drag-release on the canvas, in image fractions."""
    view = win.canvas._view
    vp = view.viewport()
    w, h = win.canvas._img_w, win.canvas._img_h
    p0 = view.mapFromScene(QPointF(x0 * w, y0 * h))
    p1 = view.mapFromScene(QPointF(x1 * w, y1 * h))
    mid = (p0 + p1) / 2
    qtbot.mousePress(vp, Qt.MouseButton.LeftButton, pos=p0)
    qtbot.mouseMove(vp, pos=mid)
    qtbot.mouseMove(vp, pos=p1)
    qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=p1)


def _idle(qtbot, win) -> None:
    qtbot.waitUntil(lambda: not win.scm._busy, timeout=20000)


def test_an_annotators_day(
    main_window, make_dataset, dialogs, qtbot, bare_remote, clone, tmp_path, monkeypatch  # noqa: F811
) -> None:
    from profannotate.ui.dialogs.autoannotate_prompt import AutoAnnotatePrompt
    from profannotate.ui.main_window import MainWindow

    win = main_window
    canvas = win.canvas
    root = make_dataset(train=3, val=1, labels={"train/img_000": ONE}, yaml=BBOX_YAML, name="alice")

    # ── 1. Open: the empty states give way to the dataset ────────────────────
    assert canvas.empty_state.isVisibleTo(canvas)
    _open(win, root, qtbot)
    assert not canvas.empty_state.isVisibleTo(canvas)
    assert win.nav_strip.counter.text() == "1 / 4"
    qtbot.waitUntil(lambda: win.instances_panel.count() == 1, timeout=2000)

    # ── 2. Draw a second box: tool strip, then the mouse ─────────────────────
    win.tool_strip.tool_buttons["bbox"].click()
    assert canvas.draw_mode() == "bbox" and win.tool_strip.tool_buttons["bbox"].isChecked()
    _drag_box(win, qtbot, 0.1, 0.1, 0.35, 0.4)
    assert len(canvas.annotations().instances) == 2
    assert canvas.is_dirty()
    qtbot.waitUntil(lambda: win.instances_panel.count() == 2, timeout=2000)

    # ── 3. Save from the tool strip ──────────────────────────────────────────
    win.tool_strip.save_btn.click()
    assert not canvas.is_dirty()
    lines = (root / LABEL).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[0].startswith("0 ")

    # ── 4. Auto-annotate with the real model: its result is drawn as a diff ──
    #     (the stand-in pixels hold nobody, so Prof. proposes no one; Esc keeps
    #     the annotator's own boxes)
    asked: list[str] = []
    monkeypatch.setattr(AutoAnnotatePrompt, "exec", lambda self: asked.append("auto") or ACCEPT)
    win.tool_strip.auto_btn.click()
    qtbot.waitUntil(canvas.has_diff, timeout=90000)
    assert asked == ["auto"] and dialogs.errors == []
    canvas.reject_diff()
    assert len(canvas.annotations().instances) == 2 and not canvas.is_dirty()

    # ── 5. Mark done: on to the next todo; progress everywhere ──────────────
    win.collab.mark_done()
    qtbot.waitUntil(lambda: _name(win) != "img_000.jpg", timeout=3000)
    win.stats_panel.refresh()
    assert win.nav_strip.progress_label.text().startswith("1 / 4 done")
    assert win.file_explorer._status_chips.chips["done"].text() == "Done 1"

    # ── 6. Share through git and push ───────────────────────────────────────
    qtbot.waitUntil(lambda: not win.scm_panel.init_btn.isHidden(), timeout=5000)
    dialogs.confirm_answer = ACCEPT
    win.scm.share_dataset()
    qtbot.waitUntil(lambda: win.scm.repo is not None and not win.scm._busy, timeout=20000)
    win.scm.add_remote(str(bare_remote))
    win.scm.sync()
    _idle(qtbot, win)
    assert win.nav_strip.todo_btn.isVisibleTo(win.nav_strip)

    # ── 7. Bob clones: Alice's boxes and mark arrive; he redraws img_000 ────
    bob = clone(bare_remote, tmp_path / "bob", name="Bob", email="bob@lab.org")
    assert (bob.root / LABEL).read_text(encoding="utf-8").count("\n") == 2
    assert '"v":"done"' in (bob.root / ".profannotate/log/alice-at-lab.org.jsonl").read_text()
    assert not (bob.root / "images").exists()  # images never go into git
    (bob.root / LABEL).write_text(BOBS)
    bob.commit("bob redraws img_000", paths=[LABEL])
    bob.push()

    # ── 8. Alice changes img_000 too; the sync stops on the conflict ────────
    win.nav.show_index(0)
    qtbot.waitUntil(lambda: _name(win) == "img_000.jpg", timeout=3000)
    ann = canvas.annotations()
    ann.add_instance(Annotation(0, bbox=BBox(0.8, 0.2, 0.1, 0.1)))
    canvas.set_annotations(ann)
    assert canvas.save()
    win.scm.sync()
    _idle(qtbot, win)
    assert win.scm._conflicts == [LABEL]
    win.scm.open_conflict(LABEL)
    qtbot.waitUntil(canvas.has_diff, timeout=5000)
    win.scm._resolve(LABEL, mine=False)  # take Bob's
    win.scm.continue_sync()
    _idle(qtbot, win)
    assert win.scm._conflicts == []
    assert (root / LABEL).read_text(encoding="utf-8") == BOBS
    qtbot.waitUntil(lambda: len(canvas.annotations().instances) == 3, timeout=5000)
    bob.pull_rebase()
    assert (bob.root / LABEL).read_text(encoding="utf-8") == BOBS

    # ── 9. Quit and resume where she stopped ────────────────────────────────
    win.nav.show_index(2)
    qtbot.waitUntil(lambda: _name(win) == "img_002.jpg", timeout=3000)
    win.close()
    again = MainWindow()
    qtbot.addWidget(again)
    again.show()
    _open(again, root, qtbot)
    qtbot.waitUntil(lambda: _name(again) == "img_002.jpg", timeout=5000)

    # ── 10. A crash with unsaved work, and its recovery ─────────────────────
    ann = again.canvas.annotations()
    ann.add_instance(Annotation(0, bbox=BBox(0.5, 0.5, 0.3, 0.3)))
    again.canvas.set_annotations(ann)
    again.session.flush()  # what the autosave timer does while she works
    label_002 = root / "labels/train/img_002.txt"
    on_disk = label_002.read_text(encoding="utf-8") if label_002.exists() else ""
    # …and the process dies: no closeEvent, nothing saved.
    third = MainWindow()
    qtbot.addWidget(third)
    third.show()
    dialogs.confirms.clear()
    dialogs.confirm_answer = ACCEPT
    _open(third, root, qtbot)
    assert len(dialogs.confirms) == 1  # Prof. offers the lost work back
    qtbot.waitUntil(lambda: third.canvas.is_dirty(), timeout=5000)
    assert _name(third) == "img_002.jpg"
    assert len(third.canvas.annotations().instances) == len(ann.instances)
    assert (label_002.read_text(encoding="utf-8") if label_002.exists() else "") == on_disk
    assert third.canvas.save()
    assert label_002.read_text(encoding="utf-8").count("\n") == len(ann.instances)

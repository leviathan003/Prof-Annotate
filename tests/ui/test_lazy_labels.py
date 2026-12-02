"""Lazy label files (plan 2.1).

Opening a dataset used to create an empty label file for every image (about
40k files on a 100k-image first open). Now a label is written when its image
is first saved; "Create Empty Label Files" (Ctrl+Shift+M) makes the rest on
request, for tools that want one file per image.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from profannotate.core.annotation.models import Annotation, BBox

from .conftest import ACCEPT, BBOX_YAML, REJECT

pytestmark = pytest.mark.gui


def _labels(root: Path) -> list[str]:
    d = root / "labels"
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*.txt")) if d.is_dir() else []


def _idle(win, qtbot) -> None:
    qtbot.waitUntil(lambda: not win.dataset._loaders and win.progress.dialog is None, timeout=5000)


def test_open_creates_no_label_files(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=3, val=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    _idle(win, qtbot)
    assert not (root / "labels").exists()
    assert win.dataset.index.total == 5 and win.dataset.index.annotated_count == 0


def test_browsing_writes_nothing(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=3, yaml=BBOX_YAML, labels={"train/img_001": "0 .5 .5 .2 .2\n"})
    win = main_window
    open_dataset(win, root)
    for _ in range(4):
        win.nav.next()
    _idle(win, qtbot)
    assert _labels(root) == ["train/img_001.txt"]


def test_first_save_writes_the_label(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    canvas = win.canvas
    canvas._undo.push(canvas._annotations)
    canvas._annotations.add_instance(Annotation(0, bbox=BBox(0.5, 0.5, 0.4, 0.4)))
    canvas._mark_dirty()
    win.nav.next()  # autosave
    assert _labels(root) == ["train/img_000.txt"]
    assert (root / "labels/train/img_000.txt").read_text().startswith("0 ")
    assert win.dataset.index.annotated_count == 1


def test_materialize_on_request(main_window, open_dataset, make_dataset, dialogs, qtbot) -> None:
    root = make_dataset(train=3, val=2, yaml=BBOX_YAML, labels={"val/img_000": "0 .5 .5 .2 .2\n"})
    win = main_window
    open_dataset(win, root)
    dialogs.confirm_answer = ACCEPT
    win.dataset.materialize_labels()
    assert len(dialogs.confirms) == 1, "asks first"
    qtbot.waitUntil(lambda: len(_labels(root)) == 5, timeout=5000)
    qtbot.waitUntil(lambda: "Created 4 empty label files" in win.status_bar.currentMessage())
    assert (root / "labels/val/img_000.txt").read_text() == "0 .5 .5 .2 .2\n", "untouched"
    assert (root / "labels/train/img_002.txt").stat().st_size == 0


def test_materialize_declined(main_window, open_dataset, make_dataset, dialogs, qtbot) -> None:
    root = make_dataset(train=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    dialogs.confirm_answer = REJECT
    win.dataset.materialize_labels()
    qtbot.wait(50)
    assert _labels(root) == []


def test_materialize_needs_a_dataset(main_window, dialogs) -> None:
    main_window.dataset.materialize_labels()
    assert dialogs.confirms == []
    assert "No dataset loaded" in main_window.status_bar.currentMessage()


def test_no_annotations_prompt_only_on_first_open(
    main_window, make_dataset, monkeypatch, qtbot
) -> None:
    """Without empty label files, a dataset nobody has saved a label in yet
    looks unannotated on every open. The modality / auto-annotate prompt is
    shown on its first open on this machine only, as before."""
    from profannotate.ui.dialogs.modality_prompt import ModalityPrompt

    prompts: list[str] = []
    monkeypatch.setattr(ModalityPrompt, "exec", lambda self: prompts.append("m") or REJECT)
    root = make_dataset(train=2, val=1, yaml=BBOX_YAML)
    win = main_window

    win.dataset.open_dataset(root)
    assert prompts == ["m"]
    _idle(win, qtbot)
    assert win.dataset.index.total == 3

    win.dataset.open_dataset(root)
    assert prompts == ["m"], "not asked again"
    _idle(win, qtbot)
    assert win.dataset.index.total == 3
    assert _labels(root) == []

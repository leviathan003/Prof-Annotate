"""Progress marks, claims, resume and the opener (plan 3.4, 3.1, 3.3).

- Mark done writes an empty label when there is none ("annotated, empty"),
  records the mark in .profannotate/log/<me>.jsonl and moves on; the
  explorer shows the glyph, the stats count it.
- Claims: a batch is claimed in explorer order, N walks it, a claim by
  someone else warns on edit.
- The explorer filters by mark and by claim.
- Reopening a dataset returns to the last image and filter.
- Datasets with .git / .profannotate in their root open; a shared dataset
  without its images asks to link them.
- Saving over a label that changed on disk asks; a changed label with no
  unsaved edits reloads.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent

from profannotate.core.annotation.models import Annotation, BBox
from profannotate.ui.widgets.file_explorer import CLAIM_MINE, ExplorerFilter
from profannotate.utils import settings

from .conftest import ACCEPT, BBOX_YAML, REJECT

pytestmark = pytest.mark.gui

ME = "alice-at-lab.org"


@pytest.fixture(autouse=True)
def annotator(monkeypatch):
    monkeypatch.setattr(settings, "annotator", lambda: ("Alice", "alice@lab.org"))


def _ready(qtbot, win) -> None:
    """Wait until the progress logs have been replayed."""
    qtbot.waitUntil(lambda: win.collab.active and not win.collab._loading, timeout=5000)


def _row_text(win, entry) -> str:
    model = win.file_explorer._model
    return model.data(model.index_for_path(entry.image_path), Qt.ItemDataRole.DisplayRole)


def _log_lines(root: Path, who: str = ME) -> list[dict]:
    path = root / ".profannotate" / "log" / f"{who}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _name(entry) -> str:
    return Path(entry.image_path).name


def test_mark_done_writes_empty_label_records_and_moves_on(
    main_window, open_dataset, make_dataset, qtbot
) -> None:
    root = make_dataset(train=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    _ready(qtbot, win)
    first = win.nav.current_entry
    assert not Path(first.label_path).exists()  # labels are lazy

    win.collab.mark_done()

    assert Path(first.label_path).read_text() == ""  # annotated, no instances
    (ev,) = _log_lines(root)
    assert (ev["ev"], ev["v"], ev["img"], ev["by"]) == ("status", "done", "train/img_000.jpg", ME)
    assert _name(win.nav.current_entry) == "img_001.jpg"  # the next todo
    assert _row_text(win, first) == "├─ ✓ img_000.jpg"
    assert win.stats_panel._rows["Done"].text().startswith("1")
    assert win.collab.state.status_of("train/img_000.jpg") == "done"


def test_review_stays_and_todo_clears(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    _ready(qtbot, win)
    first = win.nav.current_entry
    win.collab.mark_review()
    assert win.nav.current_entry is first
    assert _row_text(win, first) == "├─ ? img_000.jpg"
    win.collab.mark_todo()
    assert _row_text(win, first) == "├─ img_000.jpg"
    assert [e["v"] for e in _log_lines(root)] == ["review", "todo"]


def test_claim_batch_and_walk_it_with_n(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=5, yaml=BBOX_YAML)
    win = main_window
    settings.set("general/claim_batch", 2)
    try:
        open_dataset(win, root)
        _ready(qtbot, win)
        win.collab.claim_batch()
    finally:
        settings.reset("general/claim_batch")
    state = win.collab.state
    assert state.claimed_by("train/img_000.jpg") == ME
    assert state.claimed_by("train/img_001.jpg") == ME
    assert state.claimed_by("train/img_002.jpg") == ""
    assert _row_text(win, win.nav.current_entry) == "├─ img_000.jpg  @me"

    # N (canvas key) goes to the next image of my batch.
    win.canvas._handle_key(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_N, Qt.KeyboardModifier.NoModifier))
    assert _name(win.nav.current_entry) == "img_001.jpg"
    # Done moves on within the batch: back to img_000, still todo.
    win.collab.mark_done()
    assert _name(win.nav.current_entry) == "img_000.jpg"

    win.collab.release_unfinished()
    assert state.claimed_by("train/img_000.jpg") == ""
    assert state.claimed_by("train/img_001.jpg") == ME  # done: kept


def test_filters_by_mark_and_claim(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=4, val=1, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    _ready(qtbot, win)
    win.collab.mark_done()  # img_000 → moves to img_001
    win.collab.mark("needs_fix")  # img_001

    explorer = win.file_explorer
    explorer.set_filter(ExplorerFilter(status="done"))
    assert [_name(e) for e in explorer.visible_entries()] == ["img_000.jpg"]
    explorer.set_filter(ExplorerFilter(status="todo"))
    assert [_name(e) for e in explorer.visible_entries()] == [
        "img_002.jpg",
        "img_003.jpg",
        "img_000.jpg",  # val
    ]
    explorer.set_filter(ExplorerFilter(claim=CLAIM_MINE))
    assert explorer.visible_entries() == []
    win.collab.claim_batch()  # the claim filter follows the new claims
    assert [_name(e) for e in explorer.visible_entries()] == [
        "img_002.jpg",
        "img_003.jpg",
        "img_000.jpg",
    ]


def test_reopening_returns_to_the_last_image_and_filter(
    main_window, open_dataset, make_dataset, qtbot
) -> None:
    win = main_window
    first = make_dataset(train=4, yaml=BBOX_YAML)
    other = make_dataset(train=1, yaml=BBOX_YAML)
    open_dataset(win, first)
    _ready(qtbot, win)
    win.nav.show_index(2)
    win.file_explorer.set_filter(ExplorerFilter(text="img_00"))

    open_dataset(win, other)  # leaving `first` writes its resume point
    assert win.file_explorer.filter.text == ""

    win.dataset.start_index_load(first, flat=False, gen_yaml=False)
    qtbot.waitUntil(
        lambda: win.nav.current_entry is not None
        and win.nav.current_entry.image_path.startswith(str(first.resolve()))
        and _name(win.nav.current_entry) == "img_002.jpg",
        timeout=5000,
    )
    assert win.file_explorer.filter.text == "img_00"


def test_editing_someone_elses_claim_warns(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=2, yaml=BBOX_YAML)
    log = root / ".profannotate" / "log"
    log.mkdir(parents=True)
    (log / "bob-at-lab.org.jsonl").write_text(
        '{"t":1.0,"img":"train/img_000.jpg","ev":"claim","by":"bob-at-lab.org"}\n'
    )
    win = main_window
    open_dataset(win, root)
    _ready(qtbot, win)
    assert _row_text(win, win.nav.current_entry) == "├─ img_000.jpg  @bob"

    ann = win.canvas.annotations()
    ann.instances.append(Annotation(0, bbox=BBox(0.5, 0.5, 0.2, 0.2)))
    win.canvas.set_annotations(ann)
    assert "claimed by bob" in win.status_bar.currentMessage()


def test_opens_a_dataset_with_git_and_project_folders(
    main_window, make_dataset, dialogs, qtbot
) -> None:
    root = make_dataset(train=2, val=1, labels={"train/img_000": "0 .5 .5 .2 .2\n"}, yaml=BBOX_YAML)
    (root / ".git").mkdir()  # not a valid repository: just a hidden folder
    (root / ".profannotate" / "log").mkdir(parents=True)
    win = main_window
    win.dataset.open_dataset(root)
    qtbot.waitUntil(lambda: win.dataset.index is not None and win.dataset.index.total == 3)
    assert dialogs.errors == []


def test_shared_dataset_without_images_asks_to_link(
    main_window, make_dataset, dialogs, qtbot, tmp_path, monkeypatch
) -> None:
    from profannotate.core.collab.project import init_project
    from profannotate.ui.controllers import scm_controller

    root = make_dataset(train=2, val=1, labels={"train/img_000": "0 .5 .5 .2 .2\n"}, yaml=BBOX_YAML)
    init_project(root)
    shared = tmp_path / "shared_images"
    shutil.move(root / "images", shared)
    win = main_window

    dialogs.confirm_answer = REJECT
    win.dataset.open_dataset(root)
    assert dialogs.confirms == ["Link the Images?"]
    assert win.dataset.index is None

    dialogs.confirm_answer = ACCEPT
    monkeypatch.setattr(
        scm_controller.QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *a, **k: str(shared)),
    )
    win.dataset.open_dataset(root)
    qtbot.waitUntil(lambda: win.dataset.index is not None and win.dataset.index.total == 3)
    assert (root / "images").resolve() == shared.resolve()


# ── the label on disk ─────────────────────────────────────────────────────────


def _rewrite(path: Path, text: str) -> None:
    """Change a label the way another program would, with a new mtime."""
    path.write_text(text, encoding="utf-8")
    t = time.time() + 5
    os.utime(path, (t, t))


def test_saving_over_a_label_changed_on_disk_asks(
    main_window, open_dataset, make_dataset, dialogs
) -> None:
    root = make_dataset(train=1, labels={"train/img_000": "0 0.5 0.5 0.2 0.2\n"}, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    label = Path(win.nav.current_entry.label_path)
    theirs = "0 0.3 0.3 0.1 0.1\n0 0.7 0.7 0.1 0.1\n"
    _rewrite(label, theirs)

    ann = win.canvas.annotations()
    ann.instances.append(Annotation(0, bbox=BBox(0.5, 0.5, 0.4, 0.4)))
    win.canvas.set_annotations(ann)

    dialogs.confirm_answer = REJECT
    assert win.canvas.save() is False
    assert "Label Changed on Disk" in dialogs.confirms
    assert label.read_text() == theirs

    dialogs.confirm_answer = ACCEPT
    assert win.canvas.save() is True
    assert len(label.read_text().splitlines()) == 2  # mine: the original + the new one


def test_a_label_changed_on_disk_reloads(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=1, labels={"train/img_000": "0 0.5 0.5 0.2 0.2\n"}, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    assert len(win.canvas.annotations().instances) == 1
    _rewrite(Path(win.nav.current_entry.label_path), "0 0.3 0.3 0.1 0.1\n0 0.7 0.7 0.1 0.1\n")
    # The file watcher (inotify / ReadDirectoryChangesW) notices on its own.
    qtbot.waitUntil(lambda: len(win.canvas.annotations().instances) == 2, timeout=5000)
    assert not win.canvas.is_dirty()
    assert "reloaded" in win.status_bar.currentMessage()

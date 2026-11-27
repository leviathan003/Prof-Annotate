"""Crash recovery is offered and applied on open (plan 1.3).

The old code loaded the session into the dirty map but never showed it: the
canvas read labels from disk, so recovered work was invisible and overwritten.
"""

from __future__ import annotations

import pytest

from profannotate.core.annotation.models import Annotation, BBox, ImageAnnotations
from profannotate.core.recovery.autosave import load_session, save_session

from .conftest import ACCEPT, BBOX_YAML, REJECT

pytestmark = pytest.mark.gui

DISK_LABEL = "0 0.500000 0.500000 0.100000 0.100000\n"


@pytest.fixture
def ds_with_session(make_dataset):
    root = make_dataset(train=3, labels={"train/img_000": DISK_LABEL}, yaml=BBOX_YAML)
    img = str(root / "images" / "train" / "img_000.jpg")
    lbl = str(root / "labels" / "train" / "img_000.txt")
    recovered = ImageAnnotations(
        img,
        lbl,
        [
            Annotation(0, bbox=BBox(0.3, 0.3, 0.2, 0.2)),
            Annotation(0, bbox=BBox(0.7, 0.7, 0.2, 0.2)),
        ],
    )
    gone = ImageAnnotations(str(root / "images" / "train" / "deleted.jpg"), str(root / "x.txt"), [])
    assert save_session(root, {img: recovered, gone.image_path: gone})
    return root, img


def test_accept_restores_edits_on_canvas(
    main_window, open_dataset, dialogs, ds_with_session, qtbot
):
    root, img = ds_with_session
    dialogs.confirm_answer = ACCEPT
    win = main_window
    open_dataset(win, root)
    assert len(dialogs.confirms) == 1
    qtbot.waitUntil(lambda: win.canvas.is_dirty(), timeout=3000)
    assert win.canvas.image_path == img
    assert len(win.canvas._annotations.instances) == 2
    assert img in win.session.dirty_map
    assert img in win.file_explorer._model._unsaved
    assert (root / "labels" / "train" / "img_000.txt").read_text(encoding="utf-8") == DISK_LABEL
    # Images that no longer exist are not offered back.
    assert set(win.session.dirty_map) == {img}


def test_recovered_edits_are_saved_on_navigation(
    main_window, open_dataset, dialogs, ds_with_session, qtbot
):
    root, img = ds_with_session
    dialogs.confirm_answer = ACCEPT
    win = main_window
    open_dataset(win, root)
    qtbot.waitUntil(lambda: win.canvas.is_dirty(), timeout=3000)
    win.nav.next()
    text = (root / "labels" / "train" / "img_000.txt").read_text(encoding="utf-8")
    assert len(text.splitlines()) == 2
    assert load_session(root) is None, "session cleared once everything is saved"


def test_reject_discards_session(main_window, open_dataset, dialogs, ds_with_session):
    root, img = ds_with_session
    dialogs.confirm_answer = REJECT
    win = main_window
    open_dataset(win, root)
    assert len(dialogs.confirms) == 1
    assert load_session(root) is None
    assert img not in win.session.dirty_map
    assert not win.canvas.is_dirty()
    assert len(win.canvas._annotations.instances) == 1  # the label on disk


def test_no_prompt_without_session(main_window, open_dataset, dialogs, make_dataset):
    root = make_dataset(train=2, yaml=BBOX_YAML)
    open_dataset(main_window, root)
    assert dialogs.confirms == []

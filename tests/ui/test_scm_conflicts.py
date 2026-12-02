"""Conflict flows through the window's Git tab (1.2.0 RC), against real git.

Complements tests/ui/test_scm.py (take theirs, merge on the canvas): keep
mine, abort, unsaved canvas edits during a sync, a data.yaml clash, a
partial resolution, an unreachable remote, and the app killed mid-conflict.
"""

from __future__ import annotations

import pytest

from profannotate.core.dataset.yaml_handler import load_yaml, save_yaml

from ..collab.conftest import bare_remote, clone, git, git_env  # noqa: F401 (fixtures)
from .conftest import ACCEPT
from .test_scm import LABEL, TWO, _conflicting_sync, _dataset, _idle, _shared, alice  # noqa: F401

pytestmark = [pytest.mark.gui, pytest.mark.git]

ALICES = "0 0.4 0.4 0.3 0.3\n"  # what _conflicting_sync leaves on Alice's side


def test_keep_mine(main_window, make_dataset, dialogs, qtbot, bare_remote, clone, tmp_path) -> None:  # noqa: F811
    win = main_window
    root, bob = _conflicting_sync(win, qtbot, dialogs, make_dataset, bare_remote, clone, tmp_path)
    assert win.scm._conflicts == [LABEL]
    win.scm._resolve(LABEL, mine=True)
    win.scm.continue_sync()
    _idle(qtbot, win)
    assert win.scm._conflicts == []
    assert (root / LABEL).read_text() == ALICES
    bob.pull_rebase()
    assert (bob.root / LABEL).read_text() == ALICES


def test_abort_undoes_the_pull(main_window, make_dataset, dialogs, qtbot, bare_remote, clone, tmp_path) -> None:  # noqa: F811
    win = main_window
    root, _bob = _conflicting_sync(win, qtbot, dialogs, make_dataset, bare_remote, clone, tmp_path)
    win.scm.abort_sync()
    _idle(qtbot, win)
    assert not win.scm.repo.rebase_in_progress() and not win.scm.repo.merge_in_progress()
    assert win.scm._conflicts == []
    assert win.scm_panel.conflict_box.isHidden()
    assert (root / LABEL).read_text() == ALICES  # her edit is still there
    win.scm.sync()  # a later sync meets the clash again, cleanly
    _idle(qtbot, win)
    assert win.scm._conflicts == [LABEL]


def test_unsaved_canvas_edits_are_saved_before_the_pull(
    main_window, make_dataset, dialogs, qtbot, bare_remote, clone, tmp_path  # noqa: F811
) -> None:
    from profannotate.core.annotation.models import Annotation, BBox

    win = main_window
    root = _dataset(make_dataset)
    _shared(win, qtbot, dialogs, root, bare_remote)
    win.scm.sync()
    _idle(qtbot, win)
    bob = clone(bare_remote, tmp_path / "bob", name="Bob", email="bob@lab.org")
    (bob.root / LABEL).write_text(TWO)
    bob.commit("bob's boxes", paths=[LABEL])
    bob.push()

    ann = win.canvas.annotations()  # img_000 is on the canvas
    ann.add_instance(Annotation(0, bbox=BBox(0.8, 0.8, 0.1, 0.1)))
    win.canvas.set_annotations(ann)
    win.canvas._mark_dirty()  # what a drag or a drawn box does: edited, not saved
    assert win.canvas.is_dirty()
    win.scm.sync()
    _idle(qtbot, win)
    assert win.scm._conflicts == [LABEL]
    assert "0.8" in win.scm.repo.mine_text(LABEL)  # the edit went into her commit
    win.scm._resolve(LABEL, mine=False)
    win.scm.continue_sync()
    _idle(qtbot, win)
    qtbot.waitUntil(lambda: len(win.canvas.annotations().instances) == 2, timeout=5000)
    assert (root / LABEL).read_text() == TWO


def test_a_data_yaml_clash(main_window, make_dataset, dialogs, qtbot, bare_remote, clone, tmp_path) -> None:  # noqa: F811
    win = main_window
    root = _dataset(make_dataset)
    _shared(win, qtbot, dialogs, root, bare_remote)
    win.scm.sync()
    _idle(qtbot, win)
    bob = clone(bare_remote, tmp_path / "bob", name="Bob", email="bob@lab.org")
    data = load_yaml(bob.root)
    data["names"] = ["pedestrian"]
    save_yaml(bob.root, data)
    bob.commit("rename the class", paths=["data.yaml"])
    bob.push()
    mine = load_yaml(root)
    mine["names"] = ["walker"]
    save_yaml(root, mine)
    win.scm.sync()
    _idle(qtbot, win)
    assert win.scm._conflicts == ["data.yaml"]
    # Not reloaded from a data.yaml full of conflict markers: the dataset
    # keeps its keypoint count (a reload fell back to 133) and its repository.
    assert win.scm.repo is not None
    assert win.dataset.index is not None and win.dataset.index.num_keypoints == 0
    win.scm.open_conflict("data.yaml")  # not a label: told to pick a side
    assert "not a label" in win.status_bar.currentMessage()
    win.scm._resolve("data.yaml", mine=False)
    win.scm.continue_sync()
    _idle(qtbot, win)
    assert load_yaml(root)["names"] == ["pedestrian"]
    qtbot.waitUntil(lambda: "pedestrian" in win.yaml_editor._editor.toPlainText(), timeout=5000)


def test_continue_with_files_left_keeps_the_conflict_open(
    main_window, make_dataset, dialogs, qtbot, bare_remote, clone, tmp_path  # noqa: F811
) -> None:
    win = main_window
    other = "labels/train/img_001.txt"
    root = _dataset(make_dataset, **{"train/img_001": "0 0.5 0.5 0.1 0.1\n"})
    _shared(win, qtbot, dialogs, root, bare_remote)
    win.scm.sync()
    _idle(qtbot, win)
    bob = clone(bare_remote, tmp_path / "bob", name="Bob", email="bob@lab.org")
    for p in (LABEL, other):
        (bob.root / p).write_text(TWO)
    bob.commit("bob", paths=[LABEL, other])
    bob.push()
    for p in (LABEL, other):
        (root / p).write_text(ALICES)
    win.scm.sync()
    _idle(qtbot, win)
    assert sorted(win.scm._conflicts) == [LABEL, other]
    win.scm._resolve(LABEL, mine=False)
    win.scm.continue_sync()
    _idle(qtbot, win)
    assert win.scm._conflicts == [other]  # refused: one still holds both versions
    assert not win.scm_panel.conflict_box.isHidden()
    win.scm._resolve(other, mine=True)
    win.scm.continue_sync()
    _idle(qtbot, win)
    assert win.scm._conflicts == [] and win.scm_panel.conflict_box.isHidden()


def test_an_unreachable_remote_is_reported_and_nothing_is_lost(
    main_window, make_dataset, dialogs, qtbot, tmp_path
) -> None:
    win = main_window
    root = _dataset(make_dataset)
    repo = _shared(win, qtbot, dialogs, root)
    win.scm.add_remote(str(tmp_path / "no-such-remote.git"))
    (root / LABEL).write_text(ALICES)
    before = len(repo.log())
    win.scm.sync()
    _idle(qtbot, win)
    assert len(repo.log()) == before + 1  # her work is committed locally
    assert not repo.rebase_in_progress()
    assert dialogs.errors or any(
        "error" in str(win.scm_panel.log_list.item(i).data(0x0100) or "")
        or "fail" in win.scm_panel.log_list.item(i).text().lower()
        for i in range(win.scm_panel.log_list.count())
    ), "the annotator is told the push failed"


def test_reopening_after_a_crash_mid_conflict_offers_to_finish(
    main_window, make_dataset, dialogs, qtbot, bare_remote, clone, tmp_path  # noqa: F811
) -> None:
    from profannotate.ui.main_window import MainWindow

    win = main_window
    root, _bob = _conflicting_sync(win, qtbot, dialogs, make_dataset, bare_remote, clone, tmp_path)
    assert win.scm.repo.rebase_in_progress()
    # The process dies here: no abort, no continue.
    again = MainWindow()
    qtbot.addWidget(again)
    again.show()
    dialogs.confirm_answer = ACCEPT
    again.dataset.start_index_load(root, flat=False, gen_yaml=False)
    qtbot.waitUntil(lambda: again.scm._conflicts == [LABEL], timeout=15000)
    assert not again.scm_panel.conflict_box.isHidden()
    again.scm._resolve(LABEL, mine=True)
    again.scm.continue_sync()
    qtbot.waitUntil(lambda: not again.scm._busy, timeout=20000)
    assert again.scm._conflicts == [] and not again.scm.repo.rebase_in_progress()

"""Source control in the window (plan 3.3), against real git in tmp_path.

- Share: git init, .profannotate/, .gitignore without images, data.yaml
  without a machine path, images manifest, first commit.
- Sync: commits labels and marks as the annotator, pulls, pushes; a broken
  label blocks the commit.
- Conflicts: listed, opened on the canvas as mine vs theirs, settled (take
  theirs, or a merge saved from the canvas), then the sync finishes.
- History: a committed version is drawn over the canvas and restored as one
  undo step.
- A pull made outside the app (terminal) updates the open dataset.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from profannotate.core.git.repo import GitRepo
from profannotate.utils import settings

from ..collab.conftest import bare_remote, clone, git, git_env  # noqa: F401 (fixtures)
from .conftest import ACCEPT, BBOX_YAML

pytestmark = [pytest.mark.gui, pytest.mark.git]

LABEL = "labels/train/img_000.txt"
ONE = "0 0.5 0.5 0.2 0.2\n"
TWO = "0 0.3 0.3 0.1 0.1\n0 0.7 0.7 0.1 0.1\n"


@pytest.fixture(autouse=True)
def alice(monkeypatch):
    monkeypatch.setattr(settings, "annotator", lambda: ("Alice", "alice@lab.org"))


def _idle(qtbot, win) -> None:
    qtbot.waitUntil(lambda: not win.scm._busy, timeout=15000)


def _shared(win, qtbot, dialogs, root: Path, remote: Path | None = None) -> GitRepo:
    """Open `root` and share it from the Source Control tab."""
    win.dataset.start_index_load(root, flat=False, gen_yaml=False)
    qtbot.waitUntil(lambda: not win.scm_panel.init_btn.isHidden(), timeout=5000)
    dialogs.confirm_answer = ACCEPT
    win.scm.share_dataset()
    qtbot.waitUntil(lambda: win.scm.repo is not None and not win.scm._busy, timeout=15000)
    qtbot.waitUntil(lambda: win.scm._last_status is not None, timeout=5000)
    if remote is not None:
        win.scm.add_remote(str(remote))
    return win.scm.repo


def _dataset(make_dataset, **labels) -> Path:
    return make_dataset(
        train=3,
        val=1,
        labels={"train/img_000": ONE, **labels},
        yaml=BBOX_YAML,
        name="alice",
    )


def test_share_makes_a_repository_without_images(
    main_window, make_dataset, dialogs, qtbot
) -> None:
    root = _dataset(make_dataset)
    repo = _shared(main_window, qtbot, dialogs, root)

    assert repo.root == root.resolve()
    assert "/images" in (root / ".gitignore").read_text().splitlines()
    assert "merge=union" in (root / ".gitattributes").read_text()
    assert "path:" not in (root / "data.yaml").read_text()
    assert (root / ".profannotate" / "images.manifest").read_text().count("\n") == 1 + 4
    tracked = git(root, "ls-files").split()
    assert LABEL in tracked and "data.yaml" in tracked
    assert not [p for p in tracked if p.startswith("images/")]
    (commit,) = repo.log()
    assert commit.author == "Alice" and commit.subject.startswith("init: share the dataset")
    assert main_window.scm_panel.conflict_box.isHidden()


def test_sync_pushes_labels_and_marks(
    main_window, make_dataset, dialogs, qtbot, bare_remote, clone, tmp_path  # noqa: F811
) -> None:
    win = main_window
    root = _dataset(make_dataset)
    _shared(win, qtbot, dialogs, root, bare_remote)
    win.collab.mark_done()  # img_000 → empty? no: it has a label; just the mark
    (root / "labels" / "train" / "img_001.txt").write_text(TWO)
    win.scm.sync()
    _idle(qtbot, win)

    bob = clone(bare_remote, tmp_path / "bob", name="Bob", email="bob@lab.org")
    assert (bob.root / "labels/train/img_001.txt").read_text() == TWO
    log = bob.root / ".profannotate/log/alice-at-lab.org.jsonl"
    assert '"v":"done"' in log.read_text()
    assert not (bob.root / "images").exists()  # never committed
    assert bob.log()[0].author == "Alice"
    assert bob.log()[0].subject.startswith("annotate: 1 done")


def test_a_broken_label_blocks_the_commit(
    main_window, make_dataset, dialogs, qtbot
) -> None:
    win = main_window
    root = _dataset(make_dataset)
    repo = _shared(win, qtbot, dialogs, root)
    (root / "labels" / "train" / "img_002.txt").write_text("0 0.5 nope 0.2 0.2\n")
    before = len(repo.log())
    win.scm.sync(commit_only=True)
    _idle(qtbot, win)
    assert dialogs.errors == ["ErrorDialog"]
    assert len(repo.log()) == before


def _conflicting_sync(win, qtbot, dialogs, make_dataset, bare_remote, clone, tmp_path):  # noqa: F811
    """Alice shares and pushes; Bob changes img_000's label and pushes; Alice
    changes it too and syncs: the pull stops on it."""
    root = _dataset(make_dataset)
    _shared(win, qtbot, dialogs, root, bare_remote)
    win.scm.sync()
    _idle(qtbot, win)
    bob = clone(bare_remote, tmp_path / "bob", name="Bob", email="bob@lab.org")
    (bob.root / LABEL).write_text(TWO)
    bob.commit("bob's boxes", paths=[LABEL])
    bob.push()
    (root / LABEL).write_text("0 0.4 0.4 0.3 0.3\n")
    win.scm.sync()
    _idle(qtbot, win)
    return root, bob


def test_conflict_take_theirs_then_continue(
    main_window, make_dataset, dialogs, qtbot, bare_remote, clone, tmp_path  # noqa: F811
) -> None:
    win = main_window
    root, bob = _conflicting_sync(win, qtbot, dialogs, make_dataset, bare_remote, clone, tmp_path)
    assert win.scm._conflicts == [LABEL]
    assert not win.scm_panel.conflict_box.isHidden()

    win.scm.open_conflict(LABEL)
    qtbot.waitUntil(lambda: win.canvas.has_diff(), timeout=5000)
    mine_tags, theirs_tags = win.canvas._diff_item.tags()
    assert mine_tags[0].startswith("MINE") and all(t.startswith("THEIRS") for t in theirs_tags)

    win.scm._resolve(LABEL, mine=False)
    win.scm.continue_sync()
    _idle(qtbot, win)
    assert win.scm._conflicts == []
    assert (root / LABEL).read_text() == TWO
    assert len(win.canvas.annotations().instances) == 2  # reloaded from disk
    bob.pull_rebase()
    assert (bob.root / LABEL).read_text() == TWO


def test_conflict_merged_on_the_canvas(
    main_window, make_dataset, dialogs, qtbot, bare_remote, clone, tmp_path  # noqa: F811
) -> None:
    win = main_window
    root, bob = _conflicting_sync(win, qtbot, dialogs, make_dataset, bare_remote, clone, tmp_path)
    win.scm.open_conflict(LABEL)
    qtbot.waitUntil(lambda: win.canvas.has_diff(), timeout=5000)
    win.canvas.accept_diff()  # Enter: theirs onto the canvas…
    ann = win.canvas.annotations()
    del ann.instances[1]  # …then keep only one of their boxes
    win.canvas.set_annotations(ann)
    assert win.canvas.save()
    win.scm.continue_sync()
    _idle(qtbot, win)
    assert win.scm._conflicts == []
    bob.pull_rebase()
    assert (bob.root / LABEL).read_text() == "0 0.3 0.3 0.1 0.1\n"


def test_history_restores_a_version_as_one_undo_step(
    main_window, make_dataset, dialogs, qtbot
) -> None:
    win = main_window
    root = _dataset(make_dataset)
    repo = _shared(win, qtbot, dialogs, root)
    (root / LABEL).write_text(TWO)
    repo.commit("two boxes", paths=[LABEL])
    win.canvas.reload_label()

    win.inspector.setCurrentWidget(win.history_panel)
    qtbot.waitUntil(lambda: len(win.history_panel.commits()) == 2, timeout=5000)
    first = win.history_panel.commits()[-1]  # the shared version: one box
    win.scm.show_version(first)
    assert win.canvas.has_diff()
    win.canvas.accept_diff()
    assert len(win.canvas.annotations().instances) == 1
    assert win.canvas.is_dirty()
    win.canvas.undo()
    assert len(win.canvas.annotations().instances) == 2


def test_a_pull_in_a_terminal_updates_the_dataset(
    main_window, make_dataset, dialogs, qtbot, bare_remote, clone, tmp_path  # noqa: F811
) -> None:
    win = main_window
    root = _dataset(make_dataset)
    _shared(win, qtbot, dialogs, root, bare_remote)
    win.scm.sync()
    _idle(qtbot, win)
    entry = win.dataset.index.entries[1]  # img_001: no label yet
    assert not entry.has_label

    bob = clone(bare_remote, tmp_path / "bob", name="Bob", email="bob@lab.org")
    (bob.root / "labels/train/img_001.txt").write_text(TWO)
    (bob.root / LABEL).write_text(TWO)
    bob.commit("bob's work", paths=["labels/train/img_001.txt", LABEL])
    bob.push()

    git(root, "pull", "--quiet")  # outside the app
    win.scm._on_repo_moved()  # what the .git watcher triggers
    assert entry.has_label
    assert len(win.canvas.annotations().instances) == 2  # img_000 reloaded

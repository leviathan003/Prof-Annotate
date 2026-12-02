"""
profannotate/ui/controllers/scm_controller.py
Source control for a shared dataset (plan 3.2-3.3), on core.git.repo (the
`git` CLI) and core.collab. All git work runs off the GUI thread
(ui.workers); this controller fills the Source Control and History tabs.

- **Status**: branch, ahead/behind, changed labels and a generated commit
  message (from the annotator's new progress marks), refreshed after every
  save (debounced), sync and change under .git.
- **Sync** (Ctrl+Shift+S): save the canvas, check every changed label (it
  parses, its keypoint count matches data.yaml; a failure blocks the commit
  and is listed), commit the dataset's labels, marks and data.yaml as the
  annotator, `pull --rebase`, push. Images are never committed.
- **Conflicts**: a pull that stops on a label lists it. Keep mine / take
  theirs settle it with git; Open shows mine on the canvas with theirs drawn
  over it (Enter takes theirs, Esc keeps mine, Ctrl+S saves a merge). Continue
  stages the settled files and finishes the rebase, then pushes. The progress
  logs never conflict (one file per annotator, merge=union).
- **After a pull** (here or in a terminal): the labels it changed update the
  index, the explorer and the stats; the canvas reloads its label when it
  has no unsaved edits; other annotators' marks are read; a changed data.yaml
  reloads the dataset.
- **History**: the git log of the canvas image's label; a picked version is
  drawn over the canvas and Enter restores it (one undo step).
- **External changes**: a QFileSystemWatcher on the canvas image's label
  reloads it when it changes on disk (asking first if there are unsaved
  edits); saving over a changed label asks (canvas.confirm_overwrite).
- **Sharing**: start a repository (git init, .profannotate/, images
  manifest, first commit), add a remote, link the images folder, verify the
  images against the manifest, rebuild the manifest.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from PySide6.QtCore import QFileSystemWatcher, QObject, QTimer
from PySide6.QtWidgets import QFileDialog

from profannotate.core.collab.scope import dataset_paths
from profannotate.core.collab.scope import is_label_path as _is_label
from profannotate.core.git.repo import Commit, GitError, GitRepo, RepoStatus, git_available
from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog
from profannotate.ui.dialogs.error_dialog import ErrorDialog

if TYPE_CHECKING:
    from profannotate.ui.main_window import MainWindow

logger = logging.getLogger(__name__)

_REFRESH_DELAY_MS = 800  # status refresh after a save or a change under .git
_CONFLICT_BANNER = "[ CONFLICT ]  Enter = take theirs  ·  Esc = keep mine  ·  Ctrl+S = save merge"


def _has_markers(text: str) -> bool:
    from profannotate.core.collab.precommit import CONFLICT_MARKERS

    return any(line.startswith(CONFLICT_MARKERS) for line in text.splitlines())


class ScmController(QObject):
    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._w = window
        self.repo: Optional[GitRepo] = None
        self._root: Optional[Path] = None
        self._prefix = ""  # the dataset root relative to the repo root
        self._gen = 0
        self._busy = False
        self._head: Optional[str] = None  # HEAD as last seen
        self._sync_base: Optional[str] = None  # HEAD before the pull of a sync
        self._conflicts: list[str] = []
        self._pending_diff: dict[str, tuple] = {}  # image path -> (mine, theirs)
        self._history_gen = 0
        self._history_path: Optional[str] = None
        self._last_status: Optional[dict] = None
        self._label_map: tuple[tuple, dict] = ((), {})

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(_REFRESH_DELAY_MS)
        self._refresh_timer.timeout.connect(self.refresh)

        self._watcher = QFileSystemWatcher(self)
        self._watcher.fileChanged.connect(self._on_file_changed)
        self._watched_label: Optional[str] = None
        self._git_files: list[str] = []

        panel = window.scm_panel
        panel.sync_requested.connect(self.sync)
        panel.commit_requested.connect(lambda: self.sync(commit_only=True))
        panel.refresh_requested.connect(self.refresh)
        panel.init_requested.connect(self.share_dataset)
        panel.remote_requested.connect(self.add_remote)
        panel.link_requested.connect(lambda: self.link_images())
        panel.verify_requested.connect(lambda: self.verify_images(full=True))
        panel.manifest_requested.connect(self.rebuild_manifest)
        panel.export_requested.connect(window.dataset.export_for_training)
        panel.take_mine_requested.connect(lambda p: self._resolve(p, mine=True))
        panel.take_theirs_requested.connect(lambda p: self._resolve(p, mine=False))
        panel.show_conflict_requested.connect(self.open_conflict)
        panel.continue_requested.connect(self.continue_sync)
        panel.abort_requested.connect(self.abort_sync)
        window.history_panel.version_selected.connect(self.show_version)
        window.inspector.currentChanged.connect(lambda _i: self._load_history_if_visible())

    # ── lifecycle ──

    def open(self, root: Path) -> None:
        """A dataset finished loading: find its repository (off the GUI thread)."""
        self.close()
        self._root = Path(root)
        self._show_images_info()
        if not git_available():
            self._w.scm_panel.show_state("nogit")
            self._w.history_panel.show_message("Git is not installed.")
            return
        from profannotate.ui.workers import run_in_pool

        gen = self._gen
        run_in_pool(
            lambda: GitRepo.discover(root),
            lambda repo: self._on_discovered(gen, repo),
            owner=self._w,
        )

    def close(self) -> None:
        self._gen += 1
        self.repo = None
        self._root = None
        self._prefix = ""
        self._head = None
        self._conflicts = []
        self._pending_diff.clear()
        self._last_status = None
        self._refresh_timer.stop()
        self._unwatch_all()
        self._w.scm_panel.show_state("closed")
        self._w.history_panel.show_message("No dataset open.")

    def _on_discovered(self, gen: int, repo: Optional[GitRepo]) -> None:
        if gen != self._gen or self._root is None:
            return
        self.repo = repo
        # The status bar's "Last commit" follows (sharing makes a repository).
        self._w.dataset.is_git_repo = repo is not None
        self._w.dataset.git_root = repo.root if repo is not None else None
        if repo is None:
            self._w.scm_panel.show_state(
                "norepo",
                "This dataset is not in a git repository. Progress marks are kept in "
                ".profannotate/ all the same; share the dataset to sync them.",
            )
            self._w.history_panel.show_message("This dataset is not in a git repository.")
            return
        try:
            rel = self._root.resolve().relative_to(repo.root.resolve()).as_posix()
        except ValueError:
            rel = "."
        self._prefix = "" if rel == "." else rel + "/"
        self._watch_git()
        self.refresh()
        self._load_history_if_visible()

    # ── status ──

    def schedule_refresh(self) -> None:
        if self.repo is not None:
            self._refresh_timer.start()

    def refresh(self) -> None:
        """Read the status (and the generated commit message) off-thread."""
        self._refresh_timer.stop()
        repo = self.repo
        if repo is None or self._busy:
            return
        from profannotate.ui.workers import run_in_pool

        gen, prefix, me = self._gen, self._prefix, self._w.collab.me
        run_in_pool(
            lambda: _status_job(repo, prefix, me),
            lambda result: self._show_status(gen, result),
            lambda msg: self._w.scm_panel.log(f"Status failed: {msg}", "error"),
            owner=self._w,
        )

    def _show_status(self, gen: int, result: dict) -> None:
        if gen != self._gen or self.repo is None:
            return
        self._last_status = result
        st: RepoStatus = result["status"]
        panel = self._w.scm_panel
        branch = st.branch or "detached HEAD"
        if st.upstream:
            branch += f"   ↑{st.ahead} ↓{st.behind}   → {st.upstream}"
        elif result["remotes"]:
            branch += "   (not pushed yet)"
        labels, others = len(result["labels"]), len(result["paths"]) - len(result["labels"])
        changes = f"{labels} changed label{'s' if labels != 1 else ''}"
        if others:
            changes += f" · {others} other file{'s' if others != 1 else ''}"
        panel.show_status(branch, changes, result["message"], has_remote=bool(result["remotes"]))
        self._head = result["head"]
        conflicts = result["conflicts"]
        if conflicts or st.rebase_in_progress or st.merge_in_progress:
            self._enter_conflicts(conflicts)
        else:
            self._conflicts = []
            panel.show_state("repo")

    # ── sync ──

    def sync(self, commit_only: bool = False) -> None:
        w = self._w
        if self.repo is None:
            w.status_bar.showMessage(
                "This dataset is not shared yet: use Source Control → Share.", 4000
            )
            self._show_scm_tab()
            return
        if self._busy:
            return
        if self._conflicts:
            self._show_scm_tab()
            w.status_bar.showMessage("Settle the conflicts first, then Continue sync.", 4000)
            return
        # What is on screen and in the yaml panel goes in too.
        w.session.autosave_current(block_on_invalid=False)
        w.yaml_editor.flush_if_dirty()
        index = w.dataset.index
        n_kpts = index.num_keypoints if index is not None else 0
        unsaved = len(w.session.dirty_map)
        message = w.scm_panel.custom_message()  # "" → generated by the job
        author = _author()
        repo, prefix, me = self.repo, self._prefix, w.collab.me
        repo.identity = author  # the pull's rebase commits as the annotator too
        self._show_scm_tab()
        panel = w.scm_panel
        if unsaved:
            panel.log(f"{unsaved} image(s) have unsaved edits that can't be saved yet; skipped", "info")
        panel.log("Committing…" if commit_only else "Syncing…", "active")
        self._set_busy(True)
        from profannotate.ui.workers import run_in_thread

        run_in_thread(
            lambda worker: _sync_job(
                worker, repo, prefix, me, author, message, n_kpts, commit_only
            ),
            self._on_sync_done,
            self._on_sync_failed,
            lambda line: panel.log(*line),
            owner=w,
        )

    def _on_sync_failed(self, msg: str) -> None:
        self._set_busy(False)
        self._w.scm_panel.log(msg, "error")
        ErrorDialog(f"The sync did not go through, Annotator:\n\n{msg}", self._w).exec()
        self.refresh()

    def _on_sync_done(self, result: dict) -> None:
        self._set_busy(False)
        w, panel = self._w, self._w.scm_panel
        kind = result["result"]
        self._sync_base = result.get("base")  # None: nothing was pulled
        if kind == "invalid":
            problems: dict[str, list[str]] = result["problems"]
            lines = []
            for path, issues in list(problems.items())[:12]:
                lines.append(f"{path}: {issues[0]}" + (f" (+{len(issues) - 1})" if len(issues) > 1 else ""))
            panel.log(f"Commit blocked: {len(problems)} label file(s) fail the check", "error")
            ErrorDialog(
                "I will not commit labels that would break training, Annotator. "
                f"These {len(problems)} file(s) need fixing first:\n\n" + "\n".join(lines),
                w,
            ).exec()
        elif kind == "conflict":
            panel.log(f"Pull stopped on {len(result['conflicts'])} conflicting file(s)", "error")
            self._enter_conflicts(result["conflicts"])
            self._after_pull()
            return
        else:
            panel.log(result.get("note") or "Sync complete", "done")
            panel.reset_message()
            w.status_bar.showMessage(f"✓  {result.get('note') or 'Synced'}", 4000)
            self._after_pull()
        self.refresh()

    def _after_pull(self) -> None:
        """Bring the pulled changes into the open dataset."""
        repo, base = self.repo, self._sync_base
        if repo is None:
            return
        head = repo.head()
        if base and head and base != head:
            self._apply_changes(base, head)
        self._head = head
        self._w.collab.reload()

    # ── conflicts ──

    def _enter_conflicts(self, paths: list[str]) -> None:
        self._conflicts = list(paths)
        panel = self._w.scm_panel
        panel.show_state("conflict")
        panel.set_conflicts(self._conflicts)
        self._show_scm_tab()

    def _resolve(self, path: str, mine: bool) -> None:
        repo = self.repo
        if repo is None:
            return
        try:
            (repo.take_mine if mine else repo.take_theirs)(path)
        except GitError as exc:
            self._w.scm_panel.log(str(exc), "error")
            return
        self._w.scm_panel.log(f"{path}: kept {'mine' if mine else 'theirs'}", "done")
        self._conflicts = [p for p in self._conflicts if p != path]
        self._w.scm_panel.set_conflicts(self._conflicts)
        self._label_settled(path)

    def _label_settled(self, path: str) -> None:
        """A conflicted label was settled on disk: the canvas shows it again."""
        if self.repo is None:
            return
        abs_label = str(self.repo.root / path)
        entry = self._entry_for_label(abs_label)
        if entry is None:
            return
        w = self._w
        w.session.dirty_map.pop(entry.image_path, None)
        self._pending_diff.pop(entry.image_path, None)
        self._refresh_entry(entry)
        if w.nav.current_entry is entry:
            w.canvas.reload_label()

    def open_conflict(self, path: str) -> None:
        """Show mine on the canvas with theirs drawn over it."""
        repo, w = self.repo, self._w
        if repo is None or w.dataset.index is None:
            return
        if not _is_label(path, self._prefix):
            w.status_bar.showMessage(
                f"{path} is not a label: keep mine or take theirs for it.", 5000
            )
            return
        entry = self._entry_for_label(str(repo.root / path))
        if entry is None:
            w.status_bar.showMessage(f"No image in this dataset uses {path}.", 4000)
            return
        from profannotate.core.annotation.parser import parse_label_text

        n = w.dataset.index.num_keypoints
        mine = parse_label_text(repo.mine_text(path) or "", entry.image_path, entry.label_path, n)
        theirs = parse_label_text(
            repo.theirs_text(path) or "", entry.image_path, entry.label_path, n
        )
        # Mine stands in for the file on disk (it holds conflict markers) and
        # counts as unsaved, so a save or a move writes the merge.
        w.session.dirty_map[entry.image_path] = mine
        w.file_explorer.mark_unsaved(entry.image_path)
        self._pending_diff[entry.image_path] = ([*mine.instances], theirs.instances)
        if w.nav.current_entry is entry:
            w.nav.reload_current(unsaved=mine)
        else:
            w.nav.show_index(entry.gidx)

    def continue_sync(self) -> None:
        """Stage every settled conflict, finish the rebase (or merge), push."""
        repo, w = self.repo, self._w
        if repo is None or self._busy:
            return
        w.session.autosave_current(block_on_invalid=False)
        repo.identity = _author()
        self._set_busy(True)
        w.scm_panel.log("Continuing…", "active")
        from profannotate.ui.workers import run_in_thread

        run_in_thread(
            lambda worker: _continue_job(worker, repo),
            self._on_continue_done,
            self._on_sync_failed,
            lambda line: w.scm_panel.log(*line),
            owner=w,
        )

    def _on_continue_done(self, result: dict) -> None:
        self._set_busy(False)
        panel = self._w.scm_panel
        if result["result"] == "unsettled":
            left = result["conflicts"]
            panel.log(f"{len(left)} file(s) still hold both versions", "error")
            panel.set_conflicts(left)
            self._conflicts = left
            return
        if result["result"] == "conflict":
            self._enter_conflicts(result["conflicts"])
            self._after_pull()
            return
        self._conflicts = []
        panel.show_state("repo")
        panel.log(result.get("note") or "Sync complete", "done")
        for path in result.get("settled", []):
            self._label_settled(path)
        self._after_pull()
        self.refresh()

    def abort_sync(self) -> None:
        repo = self.repo
        if repo is None:
            return
        try:
            repo.abort_operation()
        except GitError as exc:
            self._w.scm_panel.log(str(exc), "error")
            return
        for img in list(self._pending_diff):
            self._w.session.dirty_map.pop(img, None)
        self._pending_diff.clear()
        self._conflicts = []
        self._w.scm_panel.log("Pull undone; your commits are kept. Sync again when ready.", "info")
        self._w.scm_panel.show_state("repo")
        self._after_pull()
        self.refresh()

    # ── the canvas image ──

    def on_image_loaded(self, image_path: str) -> None:
        w = self._w
        pending = self._pending_diff.pop(image_path, None)
        if pending is not None and w.canvas.image_path == image_path:
            mine, theirs = pending
            w.canvas.show_diff(
                mine, theirs, old_tag="MINE", new_tag="THEIRS", banner=_CONFLICT_BANNER
            )
        self._watch_label(w.nav.current_entry.label_path if w.nav.current_entry else None)
        self._load_history_if_visible()

    def on_saved(self) -> None:
        self.schedule_refresh()

    # ── history ──

    def _load_history_if_visible(self) -> None:
        w = self._w
        if w.inspector.currentWidget() is not w.history_panel:
            return
        entry = w.nav.current_entry
        repo = self.repo
        if entry is None:
            w.history_panel.show_message("No image open.")
            return
        if repo is None:
            w.history_panel.show_message("This dataset is not in a git repository.")
            return
        path = repo.rel(entry.label_path)
        if path == self._history_path and w.history_panel.commits():
            return
        self._history_path = path
        self._history_gen += 1
        gen = self._history_gen
        w.history_panel.show_message("Reading the history…", path)
        from profannotate.ui.workers import run_in_pool

        def _done(commits: list[Commit]) -> None:
            if gen == self._history_gen:
                w.history_panel.show_commits(path, commits)

        run_in_pool(
            lambda: repo.log(path, 100),
            _done,
            lambda msg: w.history_panel.show_message(f"git log failed: {msg}", path),
            owner=w,
        )

    def show_version(self, commit: Commit) -> None:
        w, repo = self._w, self.repo
        entry = w.nav.current_entry
        current = w.canvas.annotations()
        if repo is None or entry is None or current is None or w.dataset.index is None:
            return
        from profannotate.core.annotation.parser import parse_label_text

        text = repo.show(commit.hash, repo.rel(entry.label_path))
        version = parse_label_text(
            text or "", entry.image_path, entry.label_path, w.dataset.index.num_keypoints
        )
        w.canvas.show_diff(
            list(current.instances),
            version.instances,
            old_tag="NOW",
            new_tag=commit.short,
            banner=f"[ {commit.short} · {commit.date[:10]} ]  Enter = restore this version  ·  Esc = close",
        )

    # ── watching files ──

    def _watch_label(self, label_path: Optional[str]) -> None:
        if label_path == self._watched_label and (
            label_path is None or label_path in self._watcher.files()
        ):
            return
        if self._watched_label and self._watched_label in self._watcher.files():
            self._watcher.removePath(self._watched_label)
        self._watched_label = label_path
        if label_path and os.path.exists(label_path):
            self._watcher.addPath(label_path)

    def _watch_git(self) -> None:
        repo = self.repo
        if repo is None:
            return
        try:
            out = repo.run(
                "rev-parse", "--git-path", "HEAD", "--git-path", "FETCH_HEAD",
                "--git-path", "ORIG_HEAD", "--symbolic-full-name", "HEAD", check=False,
            ).stdout.split("\n")
        except GitError:
            return
        files = [p for p in out[:3] if p]
        ref = out[3].strip() if len(out) > 3 else ""
        if ref.startswith("refs/"):
            try:
                files.append(repo.run("rev-parse", "--git-path", ref).stdout.strip())
            except GitError:
                pass
        self._git_files = [str(repo.root / f) if not os.path.isabs(f) else f for f in files]
        existing = [f for f in self._git_files if os.path.exists(f)]
        if existing:
            self._watcher.addPaths(existing)

    def _unwatch_all(self) -> None:
        files = self._watcher.files()
        if files:
            self._watcher.removePaths(files)
        self._watched_label = None
        self._git_files = []

    def _on_file_changed(self, path: str) -> None:
        # An atomic replace (os.replace, git checkout) drops the watch.
        if os.path.exists(path) and path not in self._watcher.files():
            self._watcher.addPath(path)
        if path == self._watched_label:
            QTimer.singleShot(150, self._check_current_label)
        elif path in self._git_files and not self._busy:
            QTimer.singleShot(400, self._on_repo_moved)

    def _check_current_label(self) -> None:
        w = self._w
        canvas = w.canvas
        entry = w.nav.current_entry
        if entry is None or canvas.image_path != entry.image_path:
            return
        if not canvas.label_changed_on_disk():
            return  # our own save
        name = Path(entry.label_path).name
        if canvas.is_dirty() or canvas.has_diff():
            dlg = ConfirmDialog(
                "Label Changed on Disk",
                f"Annotator, {name} was just changed by something else (a sync, "
                "another program).\n\nReload it? Your unsaved edits on this image "
                "would be dropped. Keep editing, and saving will ask before it "
                "overwrites the new version.",
                "> Reload it",
                "Keep editing",
                w,
            )
            if dlg.exec() != dlg.DialogCode.Accepted:
                return
            w.session.dirty_map.pop(entry.image_path, None)
        canvas.reload_label()
        self._refresh_entry(entry)
        w.status_bar.showMessage(f"⟳  {name} changed on disk; reloaded", 4000)

    def _on_repo_moved(self) -> None:
        """Something under .git changed outside a sync (a pull or checkout in
        a terminal): bring in what HEAD's move changed."""
        repo = self.repo
        if repo is None or self._busy:
            return
        head = repo.head()
        old, self._head = self._head, head
        if old and head and old != head:
            self._apply_changes(old, head)
            self._w.collab.reload()
        self.refresh()

    # ── applying pulled changes ──

    def _apply_changes(self, old: str, new: str) -> None:
        repo, w = self.repo, self._w
        index = w.dataset.index
        if repo is None or index is None:
            return
        try:
            out = repo.run("diff", "--name-only", "-z", old, new).stdout
        except GitError as exc:
            logger.warning("git diff %s %s failed: %s", old, new, exc)
            return
        names = [n for n in out.split("\0") if n.startswith(self._prefix)]
        rels = [n[len(self._prefix) :] for n in names]
        if "data.yaml" in rels:
            if self._prefix + "data.yaml" in self._conflicts:
                # It holds both versions (conflict markers) until settled:
                # reading the dataset now would lose its classes and keypoint
                # count. Continue reloads it once it is settled.
                w.scm_panel.log("data.yaml changed on both sides; settle it to reload the dataset", "info")
                return
            # Keypoints or classes may have changed: read the dataset again,
            # returning to the same image.
            w.collab.save_resume()
            w.scm_panel.log("data.yaml changed upstream; reloading the dataset", "info")
            w.dataset.start_index_load(Path(w.dataset.root), flat=False, gen_yaml=False)
            return
        changed = 0
        for name in names:
            # A conflicted label holds both versions until it is settled.
            if not _is_label(name, self._prefix) or name in self._conflicts:
                continue
            entry = self._entry_for_label(str(repo.root / name))
            if entry is None:
                continue
            self._refresh_entry(entry)
            changed += 1
            if w.nav.current_entry is entry and not w.canvas.is_dirty():
                w.canvas.reload_label()
        if changed:
            w.scm_panel.log(f"{changed} label(s) updated from the others", "done")
        w.stats_panel.refresh()

    def _refresh_entry(self, entry) -> None:
        """Re-read one label's state into the index and repaint its row."""
        from profannotate.core.dataset.loader import NO_CLASSES, read_label_classes

        index = self._w.dataset.index
        if index is None:
            return
        try:
            has = os.path.getsize(entry.label_path) > 0
        except OSError:
            has = False
        classes = read_label_classes(entry.label_path) if has else NO_CLASSES
        gidx = index.gidx_of(entry)
        if gidx is not None:
            index.update_entry(gidx, has_label=has, classes=classes)
        self._w.file_explorer.refresh_marks([entry.image_path])
        self._w.stats_panel.refresh_soon()

    def _entry_for_label(self, label_path: str):
        """The image whose label is `label_path`. The map is built once per
        index (a pull may bring in thousands of labels)."""
        index = self._w.dataset.index
        if index is None:
            return None
        sig = (id(index), index.total)
        if self._label_map[0] != sig:
            norm = os.path.normcase
            self._label_map = (sig, {norm(e.label_path): e for e in index.entries})
        return self._label_map[1].get(os.path.normcase(os.path.abspath(label_path)))

    # ── sharing ──

    def share_dataset(self) -> None:
        w, root = self._w, self._root
        if root is None:
            return
        dlg = ConfirmDialog(
            "Share This Dataset?",
            "I will make this dataset a git repository, Annotator: labels, data.yaml "
            "and everyone's progress marks are committed; the images stay out of git "
            "(each machine links its own copy of the shared image folder).\n\n"
            "I will also fingerprint every image into .profannotate/images.manifest, "
            "so the others can check their copy. On a large dataset that takes a while.",
            "> Share it",
            "Not now",
            w,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        author = _author()
        self._set_busy(True)
        self._show_scm_tab()
        w.scm_panel.log("Starting the repository…", "active")
        from profannotate.ui.workers import run_in_thread

        run_in_thread(
            lambda worker: _share_job(worker, root, author),
            self._on_shared,
            self._on_sync_failed,
            lambda line: w.scm_panel.log(*line),
            owner=w,
        )

    def _on_shared(self, _repo) -> None:
        self._set_busy(False)
        self._w.scm_panel.log("Dataset shared. Add a remote to sync with the others.", "done")
        if self._root is not None:
            # data.yaml lost its machine path; the yaml panel shows the file.
            self._w.yaml_editor.load(self._root / "data.yaml")
            self.open(self._root)

    def add_remote(self, url: str) -> None:
        repo = self.repo
        if repo is None:
            return
        try:
            repo.run("remote", "add", "origin", url)
        except GitError as exc:
            self._w.scm_panel.log(str(exc), "error")
            return
        self._w.scm_panel.log(f"Remote origin → {url}", "done")
        self.refresh()

    def link_images(self, root: Optional[Path] = None, then: Optional[Callable[[], None]] = None) -> None:
        """Point root/images at the shared image folder, then check it."""
        w = self._w
        root = Path(root) if root is not None else self._root
        if root is None:
            w.status_bar.showMessage("Open a dataset first.", 3000)
            return
        from profannotate.core.collab.project import LinkError, link_images

        folder = QFileDialog.getExistingDirectory(w, "Select the Shared Images Folder", str(Path.home()))
        if not folder:
            return
        try:
            kind = link_images(root, Path(folder))
        except (LinkError, OSError) as exc:
            ErrorDialog(f"I could not link the images, Annotator:\n\n{exc}", w).exec()
            return
        w.status_bar.showMessage(f"✓  images → {folder} ({kind})", 5000)
        w.scm_panel.log(f"Linked images → {folder} ({kind})", "done")
        self._show_images_info(root)
        self.verify_images(root=root, then=then)

    def verify_images(
        self,
        *,
        root: Optional[Path] = None,
        full: bool = False,
        then: Optional[Callable[[], None]] = None,
    ) -> None:
        """Check the linked images against images.manifest (a sample of the
        fingerprints, all with `full`). Problems are reported, never fatal."""
        w = self._w
        root = Path(root) if root is not None else self._root
        if root is None:
            return
        from profannotate.core.collab.manifest import read_manifest, verify_images
        from profannotate.core.collab.project import images_dir
        from profannotate.ui.workers import run_in_pool

        entries = read_manifest(root)
        if entries is None:
            w.scm_panel.log("No images.manifest yet: nothing to verify against", "info")
            if then is not None:
                then()
            return
        w.scm_panel.log("Checking the images against the manifest…", "active")

        def _done(report) -> None:
            ok = report.ok
            w.scm_panel.log(report.summary(), "done" if ok else "error")
            if not ok:
                lines = [f"missing: {p}" for p in report.missing[:8]]
                lines += [f"changed: {p}" for p in (report.size_mismatch + report.hash_mismatch)[:8]]
                ErrorDialog(
                    "Annotator, this copy of the images does not match the shared "
                    f"manifest: {report.summary()}.\n\n" + "\n".join(lines) + "\n\n"
                    "You can still annotate; labels of missing images can't be shown.",
                    w,
                ).exec()
            if then is not None:
                then()

        run_in_pool(
            lambda: verify_images(images_dir(root), entries, full=full),
            _done,
            w.report_error,
            owner=w,
        )

    def rebuild_manifest(self) -> None:
        w, root = self._w, self._root
        if root is None:
            return
        from profannotate.core.collab.manifest import build_manifest, write_manifest
        from profannotate.core.collab.project import images_dir
        from profannotate.ui.workers import run_in_thread

        def _job(worker):
            def progress(i: int, n: int) -> None:
                if i % 1000 == 0 or i == n:
                    worker.report((f"Fingerprinting images {i}/{n}…", "active"))

            entries = build_manifest(images_dir(root), progress, lambda: worker.stopped)
            return write_manifest(root, entries), len(entries)

        w.scm_panel.log("Rebuilding images.manifest…", "active")

        def _done(result) -> None:
            w.scm_panel.log(f"images.manifest: {result[1]} image(s)", "done")
            self.schedule_refresh()

        run_in_thread(_job, _done, w.report_error, lambda line: w.scm_panel.log(*line), owner=w)

    def _show_images_info(self, root: Optional[Path] = None) -> None:
        root = root or self._root
        if root is None:
            return
        from profannotate.core.collab.project import images_link_target, is_project

        target = images_link_target(root)
        if target is not None:
            text = f"images → {target}"
        elif is_project(root):
            text = "images/ is a folder inside the dataset (not linked)"
        else:
            text = "Not a shared dataset yet."
        self._w.scm_panel.show_images(text)

    # ── helpers ──

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._w.scm_panel.set_busy(busy)

    def _show_scm_tab(self) -> None:
        self._w.inspector.setCurrentWidget(self._w.scm_panel)


def _author() -> Optional[tuple[str, str]]:
    from profannotate.utils import settings

    name, email = settings.annotator()
    return (name, email) if name and email else None


# ── worker jobs (off the GUI thread) ──────────────────────────────────────────


def _generated_message(repo: GitRepo, paths: list[str], labels: list[str], prefix, me) -> str:
    """"annotate: 34 done, 3 review (train) [me]", from my new marks."""
    from profannotate.core.collab.events import Event
    from profannotate.core.collab.summary import commit_message

    own_log = f"{prefix}.profannotate/log/{me}.jsonl"
    events = []
    if me and own_log in paths:
        for line in repo.added_lines(own_log):
            ev = Event.from_json(line, me)
            if ev is not None:
                events.append(ev)
    return commit_message(labels, events, me)


def _status_job(repo: GitRepo, prefix: str, me: str) -> dict:
    st = repo.status()
    paths = dataset_paths(st, prefix)
    labels = [p for p in paths if _is_label(p, prefix)]
    return {
        "status": st,
        "paths": paths,
        "labels": labels,
        "message": _generated_message(repo, paths, labels, prefix, me),
        "remotes": repo.remotes(),
        "head": repo.head(),
        "conflicts": st.conflicted,
    }


def _sync_job(worker, repo: GitRepo, prefix, me, author, message, n_kpts, commit_only) -> dict:
    from profannotate.core.collab.precommit import check_label_files

    report = worker.report
    st = repo.status()
    if st.rebase_in_progress or st.merge_in_progress or st.conflicted:
        return {"result": "conflict", "conflicts": repo.conflicts()}
    paths = dataset_paths(st, prefix)
    labels = [p for p in paths if _is_label(p, prefix)]
    problems = check_label_files([repo.root / p for p in labels], n_kpts)
    if problems:
        return {"result": "invalid", "problems": problems}
    if paths:
        report((f"Committing {len(paths)} file(s)…", "active"))
        message = message or _generated_message(repo, paths, labels, prefix, me)
        sha = repo.commit(message, paths=paths, author=author)
        report((f"Committed {sha[:7]}" if sha else "Nothing new to commit", "done"))
    else:
        report(("Nothing new to commit", "info"))
    if commit_only:
        return {"result": "ok", "note": "Committed locally"}
    if not repo.remotes():
        return {"result": "ok", "note": "Committed; add a remote to share it"}
    base = repo.head()
    report(("Pulling the others' work…", "active"))
    pulled = repo.pull_rebase()
    if not pulled.ok:
        return {"result": "conflict", "conflicts": pulled.conflicts, "base": base}
    report(("Pushing…", "active"))
    repo.push()
    return {"result": "ok", "base": base}


def _continue_job(worker, repo: GitRepo) -> dict:
    """Stage the conflicted files that no longer hold both versions, then
    continue the rebase (or merge) and push."""
    left, settled = [], []
    for path in repo.conflicts():
        try:
            text = (repo.root / path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = None  # deleted on purpose: settled
        if text is not None and _has_markers(text):
            left.append(path)
        else:
            repo.mark_resolved(path)
            settled.append(path)
    if left:
        return {"result": "unsettled", "conflicts": left}
    worker.report(("Finishing the pull…", "active"))
    res = repo.continue_operation()
    if not res.ok:
        return {"result": "conflict", "conflicts": res.conflicts}
    if repo.remotes():
        worker.report(("Pushing…", "active"))
        repo.push()
    return {"result": "ok", "settled": settled}


def _share_job(worker, root: Path, author) -> GitRepo:
    from profannotate.core.collab.manifest import build_manifest, write_manifest
    from profannotate.core.collab.project import images_dir, init_project

    report = worker.report
    repo = GitRepo.discover(root)
    if repo is None:
        repo = GitRepo.init(root)
        report(("git init", "done"))
    repo.identity = author
    init_project(root)
    report(("Created .profannotate/, .gitignore and .gitattributes", "done"))

    def progress(i: int, n: int) -> None:
        if i % 1000 == 0 or i == n:
            report((f"Fingerprinting images {i}/{n}…", "active"))

    entries = build_manifest(images_dir(root), progress, lambda: worker.stopped)
    write_manifest(root, entries)
    report((f"images.manifest: {len(entries)} image(s)", "done"))
    try:
        rel = Path(root).resolve().relative_to(repo.root.resolve()).as_posix()
    except ValueError:
        rel = "."
    prefix = "" if rel == "." else rel + "/"
    paths = dataset_paths(repo.status(), prefix)
    from profannotate.utils import settings
    from profannotate.core.collab.project import annotator_id

    me = annotator_id(*settings.annotator())
    sha = repo.commit(f"init: share the dataset [{me}]", paths=paths, author=author)
    report((f"First commit {sha[:7]}" if sha else "Nothing to commit", "done"))
    return repo

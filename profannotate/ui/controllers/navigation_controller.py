"""
profannotate/ui/controllers/navigation_controller.py
Which image is on the canvas, and how the annotator moves between images:
arrow keys / A / D step through the split (or the explorer's filtered rows),
an explorer click jumps. Every move autosaves the image being left first and
then tells the prefetcher which neighbours to decode, biased toward the
direction of travel.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import QObject

from profannotate.core.dataset.loader import ImageEntry

if TYPE_CHECKING:
    from profannotate.ui.main_window import MainWindow


class NavigationController(QObject):
    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._w = window
        self.current_entry: Optional[ImageEntry] = None
        self.current_idx: int = 0
        self.direction: int = 0  # last step: +1 next, -1 previous, 0 jump
        self._git_gen = 0

    def reset(self) -> None:
        """A new dataset is loading: nothing is shown yet."""
        self.current_entry = None
        self.current_idx = 0
        self.direction = 0

    # ── moving ──

    def select_entry(self, entry: ImageEntry) -> None:
        """Explorer click (or Enter in the filter)."""
        index = self._w.dataset.index
        if index is None:
            return
        gidx = index.gidx_of(entry)
        if gidx is not None:
            self._w.collab.cancel_resume()
            self.show_index(gidx)

    def show_index(self, idx: int, direction: int = 0) -> None:
        """Show the image at global position `idx`, after autosaving the
        current one. Stays put (and returns) when its edits fail the bbox
        check, so they can be fixed."""
        w = self._w
        index = w.dataset.index
        if index is None or not index.entries:
            return
        entries = index.entries
        idx = max(0, min(idx, len(entries) - 1))
        if idx == self.current_idx and self.current_entry is entries[idx]:
            return
        if not w.session.autosave_current():
            # Violations shown; stay on the image so they can be fixed. A
            # click in the explorer already moved its highlight: put it back.
            w.file_explorer.set_current(self.current_entry)
            return
        self.direction = direction
        self.current_idx = idx
        self.current_entry = entries[idx]
        w.file_explorer.set_current(self.current_entry)
        w.canvas.set_nav_label(idx + 1, len(entries))
        w.canvas.load_entry(
            self.current_entry,
            num_keypoints=index.num_keypoints,
            active_kpt_names=index.active_keypoint_names or None,
            unsaved=w.session.dirty_map.get(self.current_entry.image_path),
        )
        w.collab.note_position(self.current_entry)
        self.schedule_prefetch()

    def reload_current(self, unsaved=None) -> None:
        """Show the current image again (e.g. with recovered edits)."""
        cur, index = self.current_entry, self._w.dataset.index
        if cur is None or index is None:
            return
        self._w.canvas.load_entry(
            cur,
            num_keypoints=index.num_keypoints,
            active_kpt_names=index.active_keypoint_names or None,
            unsaved=unsaved,
        )

    def nav_list(self, entry: ImageEntry) -> tuple[list[ImageEntry], int, bool] | None:
        """The list the arrow keys and the prefetch window move through, and
        `entry`'s place in it: `(rows, pos, exact)`.

        While the explorer is filtered, that is the filter's rows of the
        entry's split, so stepping visits only the images listed; otherwise
        the whole split. If the filter hides `entry`, `exact` is False and
        `pos` is where it would sit (the first listed image after it)."""
        found = self._w.file_explorer.visible_position(entry)
        if found is not None:
            return found
        index = self._w.dataset.index
        if index is None:
            return None
        sp = index.split_position(entry)
        return None if sp is None else (sp[0], sp[1], True)

    def step(self, delta: int) -> None:
        if self._w.dataset.index is None or self.current_entry is None:
            return
        nav = self.nav_list(self.current_entry)
        if nav is None or not nav[0]:
            return
        rows, pos, exact = nav
        self._w.collab.cancel_resume()
        move = delta
        if not exact and move > 0:
            move -= 1  # rows[pos] already lies after the hidden current image
        nxt = rows[(pos + move) % len(rows)]
        if nxt is not self.current_entry:
            self.show_index(nxt.gidx, direction=1 if delta > 0 else -1)

    def next(self) -> None:
        self.step(1)

    def prev(self) -> None:
        self.step(-1)

    def refresh_position(self) -> None:
        """Show the current position against the index as it stands now
        (the total grows while a large dataset streams in)."""
        index = self._w.dataset.index
        if index is not None and self.current_entry is not None:
            self._w.canvas.set_nav_label(self.current_idx + 1, len(index.entries))

    def schedule_prefetch(self) -> None:
        """Tell the prefetcher where the canvas is in the rows the arrow keys
        walk (see nav_list); it decodes the neighbours, wrapping at the ends."""
        if self._w.dataset.index is None or self.current_entry is None:
            return
        nav = self.nav_list(self.current_entry)
        if nav is None or not nav[0]:
            return
        rows, pos, exact = nav
        if not exact:
            # The filter hides the image on the canvas: its neighbours are
            # rows[pos - 1] and rows[pos]. Rare, so a copy is fine.
            rows = [*rows[:pos], self.current_entry, *rows[pos:]]
        self._w.canvas.prefetch_window(rows, pos, self.direction)

    # ── canvas callback ──

    def on_image_loaded(self, path: str, w: int, h: int, corrupted: bool, annotated: bool) -> None:
        status = self._w.status_bar
        status.update_image_info(Path(path).name, w, h, corrupted, annotated)
        status.update_git_info(None)
        self._w.scm.on_image_loaded(path)
        dataset = self._w.dataset
        if not (dataset.is_git_repo and self.current_entry):
            return
        from profannotate.core.git.reader import get_last_annotation_commit
        from profannotate.ui.workers import run_in_pool

        self._git_gen += 1
        gen = self._git_gen
        label, repo = self.current_entry.label_path, dataset.git_root

        def _done(commit) -> None:
            if gen == self._git_gen:  # the annotator may have moved on
                status.update_git_info(commit)

        # git log for one label file can take seconds on a big repo.
        run_in_pool(lambda: get_last_annotation_commit(label, repo), _done, owner=self._w)

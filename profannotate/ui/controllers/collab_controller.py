"""
profannotate/ui/controllers/collab_controller.py
Progress marks, claims and "resume where you left off" (plan 3.4).

Every open dataset (git or not) keeps its marks in `.profannotate/log/`, one
append-only file per annotator (core.collab.events). This controller:

- replays the logs when a dataset opens (on the pool: a big log takes a
  moment) and hands the folded state to the explorer and the stats panel;
- marks the canvas image done / review / skip / needs fix / todo. "Done"
  writes an empty label file when the image has none, so "annotated, no
  instances" differs from "not started"; done and skip move on to the next
  todo image;
- claims the next batch of todo images, releases unfinished claims, and
  finds the next todo image in the annotator's batch (N);
- warns, once per image, when the annotator edits an image someone else has
  claimed (claims are soft: nothing is blocked);
- remembers, per machine and annotator, the last image and the explorer
  filter, and returns to them when the dataset is opened again.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from profannotate.core.collab.claims import (
    claim_next,
    claimed_by_other,
    my_batch,
    next_todo,
    release,
)
from profannotate.core.collab.events import (
    EV_STATUS,
    CollabState,
    Event,
    EventLog,
    key_prefix,
)
from profannotate.core.collab.resume import load_resume, save_resume
from profannotate.ui.widgets.file_explorer import CollabView, ExplorerFilter, short_annotator
from profannotate.utils import settings

if TYPE_CHECKING:
    from profannotate.core.dataset.loader import ImageEntry
    from profannotate.ui.main_window import MainWindow

logger = logging.getLogger(__name__)

_RESUME_DELAY_MS = 1500  # the resume file is written this long after the last move
_ADVANCING = {"done", "skip"}  # marks that move on to the next todo image
_STATUS_TEXT = {
    "done": "done",
    "review": "for review",
    "skip": "skipped",
    "needs_fix": "as needing a fix",
    "todo": "back to todo",
}


class CollabController(QObject):
    #: the marks or claims changed (stats, SCM panel listen)
    state_changed = Signal()

    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._w = window
        self.me = ""
        self.log: Optional[EventLog] = None
        self.state = CollabState()
        self.view: Optional[CollabView] = None
        self._root: Optional[Path] = None
        self._gen = 0  # bumps per dataset; a replay for an older one is dropped
        self._loading = False
        self._pending: list[Event] = []  # appended while the replay runs
        self._resume_key: Optional[str] = None
        self._last_key: Optional[str] = None
        self._warned: set[str] = set()
        self._keys_cache: tuple[tuple, list[str]] = ((), [])
        self._resume_timer = QTimer(self)
        self._resume_timer.setSingleShot(True)
        self._resume_timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._resume_timer.setInterval(_RESUME_DELAY_MS)
        self._resume_timer.timeout.connect(self.save_resume)

    # ── dataset lifecycle ──

    def open(self, root: Path, flat: bool = False) -> None:
        """A dataset (its index root, resolved) is being opened: read who the
        annotator is, start replaying the logs, restore the resume point."""
        self.close()
        name, email = settings.annotator()
        from profannotate.core.collab.project import annotator_id

        self.me = annotator_id(name, email)
        self._root = Path(root)
        self.log = EventLog(self._root, self.me)
        self.state = CollabState()
        self.view = CollabView(self.state, key_prefix(self._root, flat), self.me)
        self._attach()

        resume = load_resume(self._root, self.me)
        image = resume.get("image")
        self._resume_key = image if isinstance(image, str) and image else None
        self._last_key = self._resume_key
        filt = _filter_from(resume.get("filter"))
        if filt is not None and filt.active:
            self._w.file_explorer.set_filter(filt)
        self._replay()

    def close(self) -> None:
        """Leaving the dataset (another opens, a single image, quitting)."""
        if self._resume_timer.isActive() or self._last_key:
            self.save_resume()
        self._gen += 1
        self._loading = False
        self._pending = []
        self.log = None
        self.view = None
        self.state = CollabState()
        self._root = None
        self._resume_key = self._last_key = None
        self._warned.clear()
        self._keys_cache = ((), [])
        self._w.file_explorer.set_collab(None)
        self._w.nav_strip.set_collab(False)
        self._w.stats_panel.set_collab(None)

    @property
    def active(self) -> bool:
        return self.log is not None

    def _attach(self) -> None:
        self._w.file_explorer.set_collab(self.view)
        self._w.nav_strip.set_collab(True)
        self._w.stats_panel.set_collab(self.state, self.me)

    def _replay(self) -> None:
        from profannotate.ui.workers import run_in_pool

        log, gen = self.log, self._gen
        self._loading = True

        def _done(state: CollabState) -> None:
            if gen != self._gen or self.log is not log:
                return  # another dataset opened meanwhile
            self._loading = False
            state.apply_all(self._pending)  # marks made while it ran
            self._pending = []
            self._set_state(state)

        def _failed(msg: str) -> None:
            if gen == self._gen:
                self._loading = False
                logger.warning("Reading the progress logs failed: %s", msg)

        run_in_pool(log.replay, _done, _failed, owner=self._w)

    def _set_state(self, state: CollabState) -> None:
        self.state = state
        if self.view is not None:
            self.view = dataclasses.replace(self.view, state=state)
        self._keys_cache = ((), [])
        self._attach()
        self.state_changed.emit()

    def reload(self) -> None:
        """The logs changed on disk (a sync brought in other annotators'
        lines): apply what is new."""
        if self.log is None or self._loading:
            return
        try:
            events = self.log.read_new()
        except OSError as exc:
            logger.warning("Reading the progress logs failed: %s", exc)
            return
        if events:
            self._apply(events)

    # ── keys and paths ──

    def key(self, entry: "ImageEntry") -> str:
        return self.view.key(entry.image_path) if self.view is not None else ""

    def path_of(self, key: str) -> str:
        assert self.view is not None
        return self.view.prefix + (key.replace("/", os.sep) if os.sep != "/" else key)

    def _ordered_keys(self) -> list[str]:
        """Keys of the images the arrow keys walk: the explorer's listed rows
        while it is filtered, else the whole dataset (train, then val)."""
        w = self._w
        index = w.dataset.index
        if index is None or self.view is None:
            return []
        filt = w.file_explorer.filter
        sig = (id(index), index.total, filt, self.state.version if filt.active else 0)
        if self._keys_cache[0] == sig:
            return self._keys_cache[1]
        entries = w.file_explorer.visible_entries() if filt.active else index.entries
        key = self.view.key
        keys = [key(e.image_path) for e in entries]
        self._keys_cache = (sig, keys)
        return keys

    def _claim_keys(self) -> list[str]:
        """What a claim walks: the dataset in order, only the split the
        explorer shows when it is filtered to one. Name and mark filters
        don't narrow it: "claimed by me" listing nothing must not stop a
        claim."""
        index = self._w.dataset.index
        if index is None or self.view is None:
            return []
        split = self._w.file_explorer.filter.split
        entries = index.split_entries(split) if split else index.entries
        key = self.view.key
        return [key(e.image_path) for e in entries]

    # ── appending events ──

    def _append(self, events: list[Event]) -> list[Event]:
        """Write `events` to my log; [] (and a message) when that fails."""
        if self.log is None or not events:
            return []
        try:
            stamped = self.log.append(events)
        except OSError as exc:
            self._w.status_bar.showMessage(f"✗  Could not record that: {exc}", 5000)
            return []
        if self._loading:
            self._pending.extend(stamped)
        return stamped

    def _apply(self, events: list[Event]) -> None:
        if not events:
            return
        self.state.apply_all(events)
        self._keys_cache = ((), [])
        self._w.file_explorer.refresh_marks(self.path_of(e.img) for e in events)
        self._w.stats_panel.refresh()
        self.state_changed.emit()

    # ── marks ──

    def mark(self, status: str) -> None:
        """Mark the canvas image (after saving its edits)."""
        w = self._w
        entry = w.nav.current_entry
        if self.log is None or entry is None:
            w.status_bar.showMessage("Open a dataset to mark progress.", 3000)
            return
        if not w.session.autosave_current():
            return  # edits with points outside their box: shown, not saved
        if status == "done":
            from profannotate.core.annotation.writer import ensure_label_file

            existed = Path(entry.label_path).exists()
            if not ensure_label_file(entry.label_path):
                w.status_bar.showMessage("✗  Could not write the label file.", 4000)
                return
            if not existed:
                w.file_explorer.mark_saved(entry.image_path, has_label=False, classes=())
        key = self.key(entry)
        stamped = self._append([Event(0.0, key, EV_STATUS, status)])
        if not stamped:
            return
        self._apply(stamped)
        name = Path(entry.image_path).name
        w.status_bar.showMessage(f"✓  {name} marked {_STATUS_TEXT.get(status, status)}", 3000)
        if status in _ADVANCING:
            self.next_todo(quiet=True)

    def mark_done(self) -> None:
        self.mark("done")

    def mark_review(self) -> None:
        self.mark("review")

    def mark_skip(self) -> None:
        self.mark("skip")

    def mark_needs_fix(self) -> None:
        self.mark("needs_fix")

    def mark_todo(self) -> None:
        self.mark("todo")

    # ── claims ──

    def claim_batch(self) -> None:
        w = self._w
        if self.log is None:
            w.status_bar.showMessage("Open a dataset to claim images.", 3000)
            return
        n = max(1, settings.get("general/claim_batch"))
        stamped = self._append(claim_next(self.state, self._claim_keys(), self.me, n))
        if not stamped:
            if self.log is not None:
                w.status_bar.showMessage("No unclaimed todo images left to claim.", 4000)
            return
        self._apply(stamped)
        self._refilter_claims()
        w.status_bar.showMessage(
            f"✓  Claimed {len(stamped)} image(s). N walks through them; sync to tell the others.",
            5000,
        )
        cur = w.nav.current_entry
        if cur is None or self.state.claimed_by(self.key(cur)) != self.me:
            self.next_todo(quiet=True)

    def release_unfinished(self) -> None:
        w = self._w
        if self.log is None:
            return
        keys = my_batch(self.state, self._ordered_keys(), self.me)
        stamped = self._append(release(keys, self.me))
        self._apply(stamped)
        self._refilter_claims()
        w.status_bar.showMessage(f"Released {len(stamped)} unfinished claim(s).", 4000)

    def _refilter_claims(self) -> None:
        """A claim or release is a deliberate change of "my" list: under a
        claim filter the rows follow it (a mark leaves rows put, as a save
        does)."""
        from profannotate.ui.widgets.file_explorer import CLAIM_ANY

        if self._w.file_explorer.filter.claim != CLAIM_ANY:
            self._w.file_explorer.reapply_filter()
            self._keys_cache = ((), [])

    def next_todo(self, quiet: bool = False) -> None:
        """Go to the next todo image of my batch (any unclaimed todo image
        when I have no batch)."""
        w = self._w
        index = w.dataset.index
        if self.log is None or index is None:
            return
        cur = w.nav.current_entry
        after = self.key(cur) if cur is not None else None
        nxt = next_todo(self.state, self._ordered_keys(), self.me, after)
        if nxt is None or nxt == after:
            w.status_bar.showMessage(
                "Nothing left to do here, Annotator. Claim more with Ctrl+Shift+C.", 5000
            )
            return
        gidx = index.path_to_gidx.get(self.path_of(nxt))
        if gidx is not None:
            self.cancel_resume()
            w.nav.show_index(gidx, direction=1)
        elif not quiet:
            w.status_bar.showMessage(f"{nxt} is not in this dataset any more.", 4000)

    def on_edit(self, image_path: str) -> None:
        """The canvas edited `image_path`: warn once if someone else claimed it."""
        if self.view is None or image_path in self._warned:
            return
        owner = claimed_by_other(self.state, self.view.key(image_path), self.me)
        if owner:
            self._warned.add(image_path)
            self._w.status_bar.showMessage(
                f"⚠  {Path(image_path).name} is claimed by {short_annotator(owner)}: "
                "your edits may clash with theirs.",
                8000,
            )

    # ── resume ──

    def note_position(self, entry: "ImageEntry") -> None:
        if self.view is None:
            return
        self._last_key = self.key(entry)
        self._resume_timer.start()

    def save_resume(self) -> None:
        self._resume_timer.stop()
        if self._root is None or not self.me:
            return
        save_resume(
            self._root,
            self.me,
            {
                "image": self._last_key or "",
                "filter": dataclasses.asdict(self._w.file_explorer.filter),
            },
        )

    def resume_gidx(self) -> Optional[int]:
        """Where the last session ended, once the index has that image."""
        if self._resume_key is None or self.view is None:
            return None
        index = self._w.dataset.index
        if index is None:
            return None
        return index.path_to_gidx.get(self.path_of(self._resume_key))

    def cancel_resume(self) -> None:
        """The annotator moved on their own: don't jump there any more."""
        self._resume_key = None


def _filter_from(raw) -> Optional[ExplorerFilter]:
    """The saved explorer filter, or None if it is missing or malformed."""
    if not isinstance(raw, dict):
        return None
    fields = {f.name for f in dataclasses.fields(ExplorerFilter)}
    try:
        return ExplorerFilter(**{k: v for k, v in raw.items() if k in fields})
    except TypeError:
        return None

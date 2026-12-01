"""
profannotate/ui/controllers/session_controller.py
Unsaved work: the dirty map (image path -> edited annotations), its crash
session on disk (debounced), autosave when the canvas moves to another image,
crash recovery on open, undo/redo and edits made in the JSON panel.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt, QTimer

from profannotate.core.annotation.models import ImageAnnotations
from profannotate.core.dataset.loader import class_histogram
from profannotate.core.recovery.autosave import clear_session, load_session, save_session

if TYPE_CHECKING:
    from profannotate.ui.main_window import MainWindow


class SessionController(QObject):
    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._w = window
        self.dirty_map: dict[str, ImageAnnotations] = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._timer.setInterval(600)
        self._timer.timeout.connect(self.flush)

    @property
    def _root(self) -> Path | None:
        return self._w.dataset.root

    # ── crash session ──

    def schedule_flush(self) -> None:
        """The session file is written 600 ms after the last change, so a
        drag or a burst of edits costs one write, not one per mouse move."""
        self._timer.start()

    def flush(self) -> None:
        if self._root and self.dirty_map:
            save_session(self._root, self.dirty_map)

    def _forget(self, image_path: str) -> None:
        self.dirty_map.pop(image_path, None)
        if not self.dirty_map and self._root:
            clear_session(self._root)

    # ── canvas callbacks ──

    def on_annotations_changed(self, ann: ImageAnnotations) -> None:
        self.dirty_map[ann.image_path] = ann
        self._w.json_editor.set_annotations(ann)
        self._w.file_explorer.mark_unsaved(ann.image_path)
        self._w.collab.on_edit(ann.image_path)
        if self._root:
            self.schedule_flush()

    def on_saved(self, ann: ImageAnnotations) -> None:
        """Ctrl+S wrote `ann`."""
        self._forget(ann.image_path)
        self.mark_written(ann)
        self._w.json_editor.refresh()

    def mark_written(self, ann: ImageAnnotations) -> None:
        """`ann` was just written to its label file: update the explorer row,
        the index's annotated and per-class counts, and the stats."""
        self._w.file_explorer.mark_saved(
            ann.image_path,
            has_label=len(ann.instances) > 0,
            classes=class_histogram(i.class_id for i in ann.instances),
        )
        self._w.stats_panel.refresh()
        self._w.scm.on_saved()

    def autosave_current(self, *, block_on_invalid: bool = True) -> bool:
        """Write the canvas's unsaved edits before it shows something else.

        Everything is keyed on the canvas's own annotations, not on the
        navigation's current entry: while a load is in flight the two differ.

        Edits that fail the Ctrl+S bbox check are never written. They stay in
        the dirty map (and so in the crash session). With `block_on_invalid`
        the violations are shown and False is returned, so navigation stops on
        the image until they are fixed. A failed write (read-only dataset)
        also keeps the edits in the dirty map, but does not block.
        """
        w = self._w
        canvas = w.canvas
        ann = canvas.annotations()
        if w.nav.current_entry is None or ann is None or not canvas.is_dirty():
            return True
        name = Path(ann.image_path).name

        violations = canvas.find_violations()
        if violations:
            self.dirty_map[ann.image_path] = ann
            w.file_explorer.mark_unsaved(ann.image_path)
            if block_on_invalid:
                canvas.show_violations(violations)
                return False
            return True

        from profannotate.core.annotation.writer import write_label_file

        if not canvas.confirm_overwrite():
            # The label changed on disk (a sync, another program) and the
            # annotator chose to keep that version: the edits stay unsaved.
            self.dirty_map[ann.image_path] = ann
            w.file_explorer.mark_unsaved(ann.image_path)
            return True
        if not write_label_file(ann, canvas.num_keypoints):
            self.dirty_map[ann.image_path] = ann
            w.file_explorer.mark_unsaved(ann.image_path)
            w.status_bar.showMessage(f"✗  Could not save {name}; kept as unsaved", 4000)
            return True

        canvas.mark_saved()
        self.mark_written(ann)
        self._forget(ann.image_path)
        w.status_bar.showMessage(f"✓  Auto-saved {name}", 2000)
        return True

    # ── dataset switch + crash recovery ──

    def leave_dataset(self, new_root: Path) -> None:
        """Before opening `new_root`, flush the open dataset's unsaved work.

        Reopening the same root (e.g. after a bulk keypoint edit) keeps the
        in-memory edits as they are. Switching to another dataset writes the
        canvas's edits if they are valid and parks anything left over in the
        old dataset's crash session, so it can be recovered on its next open
        instead of leaking into the new dataset's session.
        """
        old_root = self._root
        if old_root is None or Path(new_root) == Path(old_root):
            return
        self._timer.stop()
        self.autosave_current(block_on_invalid=False)
        if self.dirty_map:
            save_session(old_root, self.dirty_map)
        self.dirty_map = {}

    def offer_recovery(self) -> None:
        """Ask whether to restore edits from a crash session for this dataset.

        Accept: the edits go back into the dirty map, are flagged unsaved in
        the explorer and replace the on-disk label whenever their image is
        shown (the current image is reloaded). Reject: the session is dropped.
        Edits already held in memory are newer than the session copy and are
        never replaced.
        """
        root = self._root
        if root is None:
            return
        recovered = load_session(root)
        if not recovered:
            return
        pending = {
            path: ann
            for path, ann in recovered.items()
            if path not in self.dirty_map and Path(path).exists()
        }
        if not pending:
            return

        from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog

        n = len(pending)
        noun = "image" if n == 1 else "images"
        dlg = ConfirmDialog(
            "Recover Unsaved Work?",
            f"Annotator, your last session ended before {n} {noun} were saved.\n\n"
            "Shall I restore those edits? They will be marked unsaved until you "
            "save them or move on. Discarding keeps the labels on disk as they are.",
            confirm_text=f"> Recover {n} {noun}",
            cancel_text="Discard them",
            parent=self._w,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            if self.dirty_map:
                save_session(root, self.dirty_map)
            else:
                clear_session(root)
            return

        self.dirty_map.update(pending)
        for path in pending:
            self._w.file_explorer.mark_unsaved(path)
        save_session(root, self.dirty_map)
        cur = self._w.nav.current_entry
        if cur is not None and cur.image_path in pending and not self._w.canvas.is_dirty():
            self._w.nav.reload_current(unsaved=pending[cur.image_path])
        self._w.status_bar.showMessage(f"Recovered {n} unsaved {noun}.", 4000)

    def drop_restored_labels(self, label_paths: set[str]) -> None:
        """A dataset operation was undone and these label files restored:
        edits made after the operation have its layout (e.g. 14 keypoints);
        writing them over the restored files would undo the undo."""
        for img, ann in list(self.dirty_map.items()):
            if ann.label_path in label_paths:
                del self.dirty_map[img]

    def on_close(self) -> None:
        """Quitting: write what can be written, park the rest in the session.
        Invalid edits can't be written but must not block quitting."""
        self._timer.stop()
        self.autosave_current(block_on_invalid=False)
        if self._root and self.dirty_map:
            save_session(self._root, self.dirty_map)

    # ── undo / redo ──

    def undo(self) -> None:
        """Ctrl+Z: a dataset-wide operation first (it is the most recent
        thing that can be undone at that level), otherwise the canvas."""
        if not self._w.dataset.undo_operation():
            self._w.canvas.undo()

    def redo(self) -> None:
        self._w.canvas.redo()

    # ── JSON panel ──

    def on_json_edited(self, json_text: str) -> None:
        from profannotate.core.annotation.models import (
            Annotation,
            BBox,
            Keypoint,
            SegmentationMask,
        )

        canvas = self._w.canvas
        ann = canvas.annotations()
        selected_idx = self._w.json_editor.selected_index()
        if self._w.nav.current_entry is None or ann is None or selected_idx is None:
            return
        if selected_idx >= len(ann.instances):
            return
        try:
            data = json.loads(json_text)
            a = Annotation(class_id=data.get("class", 0))
            if "bbox" in data:
                b = data["bbox"]
                a.bbox = BBox(b["cx"], b["cy"], b["w"], b["h"])
            if "keypoints" in data:
                a.keypoints = [
                    Keypoint(k["x"], k["y"], k.get("v", 2)) if k is not None else None
                    for k in data["keypoints"]
                ]
            if "mask" in data:
                a.mask = SegmentationMask(points=[tuple(p) for p in data["mask"]["points"]])
        except (ValueError, KeyError, TypeError, AttributeError):
            return  # half-typed JSON: wait for the next edit
        ann.instances[selected_idx] = a
        canvas.set_annotations(ann)

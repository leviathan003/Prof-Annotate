"""
profannotate/ui/dialogs/kpt_bulk_edit_dialog.py
Remove selected keypoints across all label files in a dataset.
Triggered via Ctrl+Del shortcut — no toolbar button.
Handles datasets that have already had keypoints removed (multi-round safe).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from profannotate.ui.dialogs._parent import dialog_parent
from profannotate.utils.fs import atomic_write_text


def _looks_like_kpt_block(parts: list[str], n_kpts: int) -> bool:
    """True if every visibility slot of a candidate kpt block holds a 0/1/2
    flag — seg coordinates there are fractional, so this separates real pose
    lines from bbox+seg lines that merely match the field count."""
    for i in range(n_kpts):
        if parts[5 + i * 3 + 2] not in ("0", "1", "2"):
            return False
    return True


class _BulkKptWorker(QObject):
    log = Signal(str)
    finished = Signal(object)  # dict[Path, str]; Signal(dict) drops non-str keys
    failed = Signal(str)

    def __init__(
        self,
        root: Path,
        remove_indices: set[int],
        current_kpt_names: list[str],
    ) -> None:
        super().__init__()
        self._root = root
        self._indices = remove_indices
        self._current_kpt_names = current_kpt_names

    def run(self) -> None:
        try:
            from profannotate.config.constants import YOLO_LABEL_EXT, YOLO_LABELS_SUBDIR

            lbl_dir = self._root / YOLO_LABELS_SUBDIR
            files = list(lbl_dir.rglob(f"*{YOLO_LABEL_EXT}"))
            self.log.emit(f"Processing {len(files)} label file(s)...")
            originals: dict = {}
            for lbl in files:
                originals[lbl] = lbl.read_text(encoding="utf-8")
                self._process(lbl)

            from profannotate.core.dataset.yaml_handler import load_yaml, save_yaml

            yaml_path = self._root / "data.yaml"
            originals[yaml_path] = (
                yaml_path.read_text(encoding="utf-8") if yaml_path.exists() else ""
            )
            data = load_yaml(self._root)

            remaining_names = [
                name for i, name in enumerate(self._current_kpt_names) if i not in self._indices
            ]
            # Only update kpt_shape and keypoint_names — leave nc/names/path/train/val untouched
            data["kpt_shape"] = [len(remaining_names), 3]
            data["keypoint_names"] = remaining_names
            # Clean up legacy keys from older zeroing approach
            data.pop("zeroed_keypoints", None)
            data.pop("zeroed_keypoint_names", None)
            save_yaml(self._root, data)

            self.log.emit(
                f"Done. {len(self._indices)} keypoint(s) removed. "
                f"{len(remaining_names)} remaining. data.yaml updated."
            )
            self.finished.emit(originals)
        except Exception as exc:
            self.failed.emit(str(exc))

    def _process(self, path: Path) -> None:
        n_kpts = len(self._current_kpt_names)
        pose_fields = 3 * n_kpts
        lines = path.read_text(encoding="utf-8").splitlines()
        out = []
        for line in lines:
            parts = line.strip().split()
            n = len(parts)
            # Identify pose or combined lines using CURRENT keypoint count
            is_pose = n == 1 + 4 + pose_fields
            is_combined = n > 1 + 4 + pose_fields and (n - 1 - 4 - pose_fields) % 2 == 0
            # A bbox+seg line can have the same field count as a pose line
            # (even kpt count, matching mask size) — require every candidate
            # visibility field to be a 0/1/2 flag before stripping anything,
            # or the mask coordinates get mangled as fake keypoints.
            if (is_pose or is_combined) and not _looks_like_kpt_block(parts, n_kpts):
                is_pose = is_combined = False
            if is_pose or is_combined:
                new = list(parts[:5])  # class_id + bbox (4)
                for i in range(n_kpts):
                    if i not in self._indices:
                        off = 5 + i * 3
                        new += list(parts[off : off + 3])
                # Preserve trailing seg points (combined format)
                new += list(parts[5 + pose_fields :])
                out.append(" ".join(new))
            else:
                out.append(line)
        atomic_write_text(path, "".join(line + "\n" for line in out))


class KptBulkEditDialog(QDialog):
    dataset_updated = Signal(object)  # dict[Path, str]

    def __init__(self, dataset_root: Path, parent=None) -> None:
        parent = dialog_parent(parent)  # never a parentless (tiled) window
        super().__init__(parent, Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._root = dataset_root

        # Read current active keypoints from data.yaml (supports multi-round deletion)
        from profannotate.core.dataset.yaml_handler import load_yaml

        yaml_data = load_yaml(dataset_root)
        if (
            "keypoint_names" in yaml_data
            and isinstance(yaml_data["keypoint_names"], list)
            and yaml_data["keypoint_names"]
        ):
            self._active_kpt_names: list[str] = yaml_data["keypoint_names"]
        else:
            from profannotate.config.skeleton import get_active_schema

            self._active_kpt_names = get_active_schema().names_in_order()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        frame = QFrame()
        frame.setObjectName("overlay_dialog")
        from profannotate.ui.dialogs._prof_layout import screen_aware_size

        chosen_w = screen_aware_size(frame, preferred_w=580, min_w=360, parent=parent)
        frame.setMinimumWidth(chosen_w)
        inner = QVBoxLayout(frame)
        inner.setContentsMargins(28, 24, 28, 24)
        inner.setSpacing(12)

        t = QLabel("Bulk Keypoint Removal")
        t.setObjectName("dialog_title")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        inner.addWidget(t)

        b = QLabel(
            "Select the keypoints to permanently remove from every label file in this dataset, "
            "Annotator.\n\n"
            "Their fields will be stripped entirely. "
            "Only kpt_shape and keypoint_names in data.yaml will be updated — "
            "all other dataset config is preserved.\n\n"
            "This cannot be undone with Ctrl+Z — once removed, the originals are gone."
        )
        b.setObjectName("dialog_body")
        b.setWordWrap(True)
        b.setAlignment(Qt.AlignmentFlag.AlignCenter)
        inner.addWidget(b)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedHeight(240)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        kw = QWidget()
        kl = QVBoxLayout(kw)
        kl.setSpacing(4)

        self._checks: dict[int, QCheckBox] = {}
        for idx, name in enumerate(self._active_kpt_names):
            cb = QCheckBox(f"  {idx:02d}  {name}")
            cb.setChecked(False)
            kl.addWidget(cb)
            self._checks[idx] = cb

        scroll.setWidget(kw)
        inner.addWidget(scroll)

        self._status = QLabel("")
        self._status.setObjectName("dialog_body")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        inner.addWidget(self._status)

        btn_row = QHBoxLayout()
        self._run_btn = QPushButton("> Remove Selected Keypoints")
        self._run_btn.setObjectName("primary_button")
        self._run_btn.setDefault(True)
        self._run_btn.setAutoDefault(True)
        self._run_btn.clicked.connect(self._run)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setAutoDefault(False)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self._run_btn)
        btn_row.addWidget(cancel_btn)
        inner.addLayout(btn_row)

        outer.addWidget(frame, alignment=Qt.AlignmentFlag.AlignCenter)

    def showEvent(self, event) -> None:  # noqa: D401
        super().showEvent(event)
        self._run_btn.setFocus(Qt.FocusReason.OtherFocusReason)

    def _busy(self) -> bool:
        thread = getattr(self, "_thread", None)
        try:
            return thread is not None and thread.isRunning()
        except RuntimeError:  # C++ object already deleted via deleteLater
            return False

    def reject(self) -> None:  # noqa: D401
        # Dismissing while the worker rewrites label files would look like a
        # cancel but keep mutating the dataset — and destroying the dialog
        # with a live QThread hard-aborts the process.
        if self._busy():
            self._status.setText("Working — please wait until the rewrite finishes, Annotator.")
            return
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: D401
        if self._busy():
            event.ignore()
            return
        super().closeEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: D401
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
            return
        super().keyPressEvent(event)

    def _run(self) -> None:
        indices = {idx for idx, cb in self._checks.items() if cb.isChecked()}
        if not indices:
            self._status.setText("Please select at least one keypoint to proceed, Annotator.")
            return

        names = ", ".join(self._active_kpt_names[i] for i in sorted(indices))

        from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog

        dlg = ConfirmDialog(
            "Permanent Dataset Modification — Are You Certain?",
            f"Annotator, you are about to permanently remove:\n\n{names}\n\n"
            f"These fields will be stripped from every annotation file. "
            f"data.yaml will be updated with the new keypoint count.\n\n"
            f"This cannot be reversed with Ctrl+Z.",
            "> Yes, remove them permanently",
            "No, let me reconsider",
            self,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return

        self._run_btn.setEnabled(False)
        self._status.setText("Working...")
        self._thread = QThread()
        self._worker = _BulkKptWorker(self._root, indices, self._active_kpt_names)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.log.connect(self._status.setText)
        self._worker.finished.connect(self._on_done)
        self._worker.failed.connect(
            lambda e: self._status.setText(f"Something went wrong, Annotator: {e}")
        )
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _on_done(self, originals: dict) -> None:
        self.dataset_updated.emit(originals)
        self.accept()

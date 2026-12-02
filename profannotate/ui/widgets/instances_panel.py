"""
profannotate/ui/widgets/instances_panel.py
The Instances tab of the right inspector (plan 4.1): every instance on the
canvas image with its class, box, keypoint count and mask, in canvas order.

Clicking a row selects that instance on the canvas (which then shows it in
the Label JSON tab too); double-clicking also opens the Label JSON tab.
Selection on the canvas is mirrored here.
"""

from __future__ import annotations

from typing import Callable, Mapping, Optional

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QListWidget, QListWidgetItem, QStackedWidget, QVBoxLayout

from profannotate.core.annotation.models import Annotation, ImageAnnotations
from profannotate.ui.widgets.empty_state import EmptyState
from profannotate.utils.color import class_color


def describe(inst: Annotation, num_keypoints: int) -> str:
    """"box · 17/19 kpts · mask" — what an instance carries."""
    parts: list[str] = []
    if inst.has_bbox():
        parts.append("box")
    if inst.keypoints:
        placed = sum(1 for k in inst.keypoints if k is not None and k.visibility > 0)
        parts.append(f"{placed}/{num_keypoints or len(inst.keypoints)} kpts")
    if inst.has_mask():
        parts.append(f"mask ({len(inst.mask.points)} pts)")
    return "  ·  ".join(parts) or "empty"


def _swatch(class_id: int) -> QIcon:
    pm = QPixmap(QSize(10, 10))
    pm.fill(class_color(class_id))
    return QIcon(pm)


class InstancesPanel(QFrame):
    instance_clicked = Signal(int)
    instance_activated = Signal(int)  # double-click / Enter

    def __init__(
        self,
        class_names: Optional[Callable[[], Mapping[int, str]]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("json_panel")
        self._class_names = class_names or (lambda: {})
        self._ann: Optional[ImageAnnotations] = None
        self._num_keypoints = 0
        self._selected: Optional[int] = None
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.summary = QLabel("")
        self.summary.setObjectName("instances_summary")
        layout.addWidget(self.summary)

        self._stack = QStackedWidget()
        self.empty = EmptyState(
            "list",
            "No image open",
            "Open a dataset and pick an image; its instances are listed here.",
        )
        self.list = QListWidget()
        self.list.setObjectName("instances_list")
        self.list.setUniformItemSizes(True)
        self.list.setWordWrap(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list.itemClicked.connect(self._on_clicked)
        self.list.itemActivated.connect(self._on_activated)
        self._stack.addWidget(self.empty)
        self._stack.addWidget(self.list)
        layout.addWidget(self._stack, stretch=1)

        # Edits arrive per drag step; the list is rebuilt once per burst.
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._rebuild)
        self._rebuild()

    # ── Feed ────────────────────────────────────────────────────────────────

    def set_annotations(self, ann: Optional[ImageAnnotations], num_keypoints: int = 0) -> None:
        """A new image (or none)."""
        self._ann = ann
        self._num_keypoints = num_keypoints
        self._selected = None
        self._timer.stop()
        self._rebuild()

    def annotations_changed(self, ann: Optional[ImageAnnotations]) -> None:
        """The instances on the image changed."""
        self._ann = ann
        self._timer.start()

    def set_selected(self, idx: Optional[int]) -> None:
        self._selected = idx
        self._sync_selection()

    def count(self) -> int:
        return self.list.count()

    # ── Internals ───────────────────────────────────────────────────────────

    def _name(self, class_id: int) -> str:
        name = (self._class_names() or {}).get(class_id)
        return str(name) if name else f"class {class_id}"

    def _rebuild(self) -> None:
        ann = self._ann
        self.list.clear()
        if ann is None:
            self.summary.setText("")
            self.empty.set_text(
                "No image open", "Open a dataset and pick an image; its instances are listed here."
            )
            self._stack.setCurrentWidget(self.empty)
            return
        instances = ann.instances
        if not instances:
            self.summary.setText("0 instances")
            self.empty.set_text(
                "No instances on this image",
                "Press B to draw a box, or Auto to let Prof. annotate it.",
            )
            self._stack.setCurrentWidget(self.empty)
            return
        for i, inst in enumerate(instances):
            item = QListWidgetItem(
                _swatch(inst.class_id),
                f"#{i + 1}  {self._name(inst.class_id)}\n{describe(inst, self._num_keypoints)}",
            )
            item.setData(Qt.ItemDataRole.UserRole, i)
            self.list.addItem(item)
        with_kpts = sum(1 for inst in instances if inst.has_keypoints())
        masks = sum(1 for inst in instances if inst.has_mask())
        bits = [f"{len(instances)} instance{'s' if len(instances) != 1 else ''}"]
        if with_kpts:
            bits.append(f"{with_kpts} with keypoints")
        if masks:
            bits.append(f"{masks} with a mask")
        self.summary.setText("  ·  ".join(bits))
        self._stack.setCurrentWidget(self.list)
        self._sync_selection()

    def _sync_selection(self) -> None:
        self._syncing = True
        try:
            if self._selected is None or not 0 <= self._selected < self.list.count():
                self.list.clearSelection()
                self.list.setCurrentRow(-1)
            else:
                self.list.setCurrentRow(self._selected)
        finally:
            self._syncing = False

    def _on_clicked(self, item: QListWidgetItem) -> None:
        if not self._syncing:
            self.instance_clicked.emit(int(item.data(Qt.ItemDataRole.UserRole)))

    def _on_activated(self, item: QListWidgetItem) -> None:
        self.instance_activated.emit(int(item.data(Qt.ItemDataRole.UserRole)))

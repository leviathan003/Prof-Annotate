"""
profannotate/ui/widgets/nav_strip.py
The strip below the canvas (plan 4.1): previous / position / next, the
next-todo jump of a shared dataset, and the dataset's progress.

Progress is "labelled" from the index, or "done" from the progress marks on
a shared dataset; the stats panel computes both on every change and the main
window forwards them here (StatsPanel.progress_changed).
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from profannotate.config import shortcuts as SC
from profannotate.ui.theme import icons


def _nav_button(icon: str, text: str, action: str, tip: str) -> QToolButton:
    btn = QToolButton()
    btn.setObjectName("nav_button")
    btn.setIcon(icons.icon(icon))
    btn.setText(text)
    sc = SC.BY_ACTION.get(action)
    btn.setToolTip(f"{tip}  ({SC.keys_text(sc)})" if sc else tip)
    btn.setAutoRaise(True)
    btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setToolButtonStyle(
        Qt.ToolButtonStyle.ToolButtonTextBesideIcon if text else Qt.ToolButtonStyle.ToolButtonIconOnly
    )
    return btn


class NavStrip(QFrame):
    prev_requested = Signal()
    next_requested = Signal()
    next_todo_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("nav_strip")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 2, 10, 2)
        layout.setSpacing(4)

        self.prev_btn = _nav_button("chevron-left", "", "nav.prev", "Previous image")
        self.counter = QLabel("—")
        self.counter.setObjectName("nav_counter")
        self.counter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.next_btn = _nav_button("chevron-right", "", "nav.next", "Next image")
        self.todo_btn = _nav_button("skip-forward", "Next todo", "collab.next_todo", "Next todo in my batch")
        self.todo_btn.hide()  # shared datasets only
        self.prev_btn.clicked.connect(self.prev_requested)
        self.next_btn.clicked.connect(self.next_requested)
        self.todo_btn.clicked.connect(self.next_todo_requested)
        for w in (self.prev_btn, self.counter, self.next_btn, self.todo_btn):
            layout.addWidget(w)
        layout.addSpacing(8)

        self.progress_label = QLabel("")
        self.progress_label.setObjectName("nav_progress_label")
        self.progress = QProgressBar()
        self.progress.setObjectName("nav_progress")
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setMinimumWidth(60)
        self.progress.setMaximumWidth(200)
        self.progress.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.progress_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.progress_label, stretch=1)
        layout.addWidget(self.progress, stretch=1)
        self.set_position(0, 0)
        self.set_progress(0, 0)

    def set_position(self, current: int, total: int) -> None:
        """`current` is 1-based; 0 means no image."""
        self.counter.setText(f"{current:,} / {total:,}" if total else "—")
        self.counter.setMinimumWidth(self.counter.sizeHint().width())
        self.prev_btn.setEnabled(current > 1)
        self.next_btn.setEnabled(0 < current < total)

    def set_progress(self, done: int, total: int, what: str = "labelled") -> None:
        if total <= 0:
            self.progress_label.setText("")
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.progress.setToolTip("")
            return
        pct = round(done / total * 100)
        self.progress_label.setText(f"{done:,} / {total:,} {what}  ·  {pct}%")
        self.progress.setRange(0, total)
        self.progress.setValue(min(done, total))
        self.progress.setToolTip(f"{done:,} of {total:,} images {what}")

    def set_collab(self, shared: bool) -> None:
        self.todo_btn.setVisible(shared)

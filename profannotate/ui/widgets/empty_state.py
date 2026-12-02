"""
profannotate/ui/widgets/empty_state.py
The placeholder a panel shows while it has nothing to show (plan 4.1): an
icon, a title, a hint, and optional action buttons. Used by the canvas, the
explorer and the Instances tab.
"""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from profannotate.ui.theme import icons


class EmptyState(QWidget):
    """`actions` are (id, text, icon) triples; clicking one emits
    `action_triggered(id)`."""

    action_triggered = Signal(str)

    def __init__(
        self,
        icon: str,
        title: str,
        hint: str = "",
        actions: Sequence[tuple[str, str, str]] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("empty_state")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)
        layout.addStretch(1)

        self._icon = QLabel()
        self._icon.setObjectName("empty_icon")
        self._icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon.setPixmap(icons.pixmap(icon, "text_dim", 40))
        layout.addWidget(self._icon)

        self._title = QLabel(title)
        self._title.setObjectName("empty_title")
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setWordWrap(True)
        layout.addWidget(self._title)

        self._hint = QLabel(hint)
        self._hint.setObjectName("empty_hint")
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setWordWrap(True)
        self._hint.setVisible(bool(hint))
        layout.addWidget(self._hint)

        self.buttons: dict[str, QPushButton] = {}
        if actions:
            row = QHBoxLayout()
            row.setSpacing(8)
            row.addStretch(1)
            for action_id, text, icon_name in actions:
                btn = QPushButton(icons.icon(icon_name), text)
                btn.setObjectName("empty_action")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda _c=False, a=action_id: self.action_triggered.emit(a))
                row.addWidget(btn)
                self.buttons[action_id] = btn
            row.addStretch(1)
            layout.addSpacing(4)
            layout.addLayout(row)
        layout.addStretch(1)

    def title(self) -> str:
        return self._title.text()

    def set_text(self, title: str, hint: str = "") -> None:
        self._title.setText(title)
        self._hint.setText(hint)
        self._hint.setVisible(bool(hint))

"""
profannotate/ui/widgets/collapsible.py
A panel with a header button that folds its body away (plan 4.1: Prof.'s
workshop under the inspector). Collapsed, the panel is only as tall as its
header, so the splitter above gives the space to the inspector; the body is
hidden, which also stops the workshop's animation timer.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QSizePolicy, QToolButton, QVBoxLayout, QWidget

from profannotate.ui.theme import icons

_QWIDGETSIZE_MAX = (1 << 24) - 1


class CollapsiblePanel(QWidget):
    collapsed_changed = Signal(bool)

    def __init__(self, title: str, body: QWidget, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.body = body
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.header = QToolButton()
        self.header.setObjectName("workshop_header")
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setChecked(True)  # checked = expanded
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.toggled.connect(self._on_toggled)
        layout.addWidget(self.header)
        layout.addWidget(body, stretch=1)
        self._update_icon()

    def is_collapsed(self) -> bool:
        return not self.header.isChecked()

    def set_collapsed(self, collapsed: bool) -> None:
        self.header.setChecked(not collapsed)
        self._apply(collapsed)  # also when unchanged (first call)

    def _on_toggled(self, expanded: bool) -> None:
        self._apply(not expanded)
        self.collapsed_changed.emit(not expanded)

    def _apply(self, collapsed: bool) -> None:
        self.body.setVisible(not collapsed)
        if collapsed:
            self.setMaximumHeight(self.header.sizeHint().height())
        else:
            self.setMaximumHeight(_QWIDGETSIZE_MAX)
        self._update_icon()

    def _update_icon(self) -> None:
        name = "chevron-down" if self.header.isChecked() else "chevron-right"
        self.header.setIcon(icons.icon(name, color="violet", active="violet_soft"))
        self.header.setToolTip(
            "Fold Prof.'s workshop away" if self.header.isChecked() else "Show Prof.'s workshop"
        )

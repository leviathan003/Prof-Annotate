"""
profannotate/ui/dialogs/keybindings_dialog.py
Popup that lists every keyboard shortcut and its function.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from profannotate.config.shortcuts import SHORTCUT_GROUPS
from profannotate.ui.dialogs._prof_layout import _screen_metrics
from profannotate.ui.dialogs.prof_dialog import ProfDialog


class KeybindingsDialog(ProfDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent, width=(600, 360), portrait=False, margins=(28, 24, 28, 24))
        self.body.setSpacing(14)
        self.add_title("Keybindings", center=True)
        self.add_text("All keyboard shortcuts at a glance, Annotator.", center=True)

        body_widget = QWidget()
        body_layout = QVBoxLayout(body_widget)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(14)
        for group_name, items in SHORTCUT_GROUPS:
            body_layout.addWidget(self._build_group(group_name, items))
        body_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setObjectName("keybindings_scroll")
        scroll.setWidget(body_widget)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # Scroll area height scales with the screen so it doesn't dominate
        # short displays nor waste space on tall ones.
        metrics = _screen_metrics(self.screen_metrics_parent())
        scroll.setMaximumHeight(max(260, int(metrics.height * 0.6)))
        self.body.addWidget(scroll)
        self.add_buttons([("> Close", "accent", self.accept)], center=True)

    @staticmethod
    def _build_group(name: str, items: list[tuple[str, str]]) -> QWidget:
        wrap = QWidget()
        layout = QVBoxLayout(wrap)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        header = QLabel(name.upper())
        header.setObjectName("kb_group_header")
        layout.addWidget(header)

        grid_frame = QFrame()
        grid_frame.setObjectName("kb_group_frame")
        grid = QGridLayout(grid_frame)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 0)

        for row, (label, keys) in enumerate(items):
            name_lbl = QLabel(label)
            name_lbl.setObjectName("kb_name")
            key_lbl = QLabel(keys)
            key_lbl.setObjectName("kb_key")
            key_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(name_lbl, row, 0)
            grid.addWidget(key_lbl, row, 1)

        layout.addWidget(grid_frame)
        return wrap

    def on_escape(self) -> None:
        self.accept()

    def on_enter(self) -> None:
        self.accept()

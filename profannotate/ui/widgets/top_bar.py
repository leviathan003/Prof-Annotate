"""
profannotate/ui/widgets/top_bar.py
The bar across the top of the window (plan 4.1): the app's name, New
dataset / Open on the left, Tutorial / Keys / Settings / Help on the right,
each an icon button with its shortcut in the tooltip.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton

from profannotate.config import shortcuts as SC
from profannotate.config.constants import APP_NAME
from profannotate.ui.theme import icons

_COMPACT_BELOW_PX = 1100


class TopBar(QFrame):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("top_bar")
        self._layout = layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 2, 10, 2)
        layout.setSpacing(4)

        glyph = QLabel("✦")
        glyph.setObjectName("app_title_glyph")
        title = QLabel(APP_NAME.upper())
        title.setObjectName("app_title")
        layout.addWidget(glyph)
        layout.addWidget(title)
        layout.addSpacing(14)

        self.create_btn = self._action("New dataset", "plus", "dataset.create", primary=True)
        self.open_btn = self._action("Open", "folder", "dataset.open")
        layout.addStretch()
        self.tutorial_btn = self._action("Tutorial", "book", tip="Replay Prof.'s guided tour")
        self.keybindings_btn = self._action("Keys", "keyboard", tip="Every keyboard shortcut")
        self.settings_btn = self._action("Settings", "settings", "app.settings")
        self.help_btn = self._action("Help", "help", tip="Open the documentation")
        self._secondary = (self.tutorial_btn, self.keybindings_btn, self.settings_btn, self.help_btn)

    def resizeEvent(self, event) -> None:  # noqa: N802
        """On a narrow window the right-hand buttons keep only their icons."""
        super().resizeEvent(event)
        style = (
            Qt.ToolButtonStyle.ToolButtonIconOnly
            if self.width() < _COMPACT_BELOW_PX
            else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        for btn in self._secondary:
            if btn.toolButtonStyle() != style:
                btn.setToolButtonStyle(style)

    def _action(
        self, text: str, icon: str, action: str = "", *, primary: bool = False, tip: str = ""
    ) -> QToolButton:
        btn = QToolButton()
        btn.setObjectName("top_action_primary" if primary else "top_action")
        btn.setText(text)
        btn.setIcon(
            icons.icon(icon, color="accent", active="accent_soft") if primary else icons.icon(icon)
        )
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        btn.setAutoRaise(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        sc = SC.BY_ACTION.get(action)
        label = tip or text
        btn.setToolTip(f"{label}  ({SC.keys_text(sc)})" if sc else label)
        self._layout.addWidget(btn)
        return btn

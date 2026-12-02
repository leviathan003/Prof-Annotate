"""
profannotate/ui/widgets/compact_tabs.py
A tab widget whose inactive tabs show only their icon (the title moves to
the tooltip), so five inspector tabs fit a narrow right column (plan 4.1).
"""

from __future__ import annotations

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QTabWidget, QWidget


class CompactTabWidget(QTabWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._titles: list[str] = []
        self.currentChanged.connect(self._relabel)

    def add_compact_tab(
        self, widget: QWidget, icon: QIcon, title: str, tooltip: str = ""
    ) -> int:
        self._titles.append(title)
        i = self.addTab(widget, icon, "")
        self.setTabToolTip(i, tooltip or title)
        self._relabel()
        return i

    def title(self, widget: QWidget) -> str:
        return self._titles[self.indexOf(widget)]

    def set_title(self, widget: QWidget, title: str) -> None:
        i = self.indexOf(widget)
        if i < 0:
            return
        self._titles[i] = title
        self._relabel()

    def _relabel(self, _index: int = -1) -> None:
        current = self.currentIndex()
        for i, title in enumerate(self._titles):
            text = title if i == current else ""
            if self.tabText(i) != text:
                self.setTabText(i, text)

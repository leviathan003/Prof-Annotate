"""
profannotate/ui/widgets/history_panel.py
The History tab of the right inspector (plan 3.3): the git log of the canvas
image's label file. Selecting a commit asks the ScmController to draw that
version over the canvas (diff overlay); Enter on the canvas restores it as
one undoable edit.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QListWidget, QListWidgetItem, QVBoxLayout

from profannotate.core.git.repo import Commit


class HistoryPanel(QFrame):
    version_selected = Signal(object)  # Commit

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("json_panel")
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        hdr = QLabel("HISTORY")
        hdr.setObjectName("section_header")
        col.addWidget(hdr)
        self.path_label = QLabel("")
        self.path_label.setObjectName("explorer_root")
        self.path_label.setContentsMargins(8, 4, 8, 2)
        self.path_label.setWordWrap(True)
        col.addWidget(self.path_label)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.itemActivated.connect(self._on_activated)
        self.list.itemClicked.connect(self._on_activated)
        col.addWidget(self.list, stretch=1)
        self.hint = QLabel("")
        self.hint.setObjectName("dimmed")
        self.hint.setWordWrap(True)
        self.hint.setContentsMargins(8, 4, 8, 6)
        col.addWidget(self.hint)
        self.show_message("No dataset open.")

    def show_message(self, text: str, path: str = "") -> None:
        self.path_label.setText(path)
        self.list.clear()
        self.hint.setText(text)

    def show_commits(self, path: str, commits: list[Commit]) -> None:
        self.path_label.setText(path)
        self.list.clear()
        for c in commits:
            item = QListWidgetItem(f"{c.short}  {c.date[:10]}  {c.author}\n    {c.subject}")
            item.setData(Qt.ItemDataRole.UserRole, c)
            item.setToolTip(f"{c.hash}\n{c.author} <{c.email}>\n{c.date}\n\n{c.subject}")
            self.list.addItem(item)
        self.hint.setText(
            "Pick a version to see it over the canvas. Enter restores it (Ctrl+Z undoes), "
            "Esc closes it."
            if commits
            else "This label has never been committed."
        )

    def commits(self) -> list[Commit]:
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())]

    def _on_activated(self, item: QListWidgetItem) -> None:
        commit = item.data(Qt.ItemDataRole.UserRole)
        if commit is not None:
            self.version_selected.emit(commit)

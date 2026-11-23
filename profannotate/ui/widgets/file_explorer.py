"""
profannotate/ui/widgets/file_explorer.py
Sidebar file tree — color-coded by annotation status.
Green = annotated, Yellow = unsaved/partial, Red = no annotations.

The image on the canvas is always the tree's selected row, the way Zed's
project panel marks the active file: `set_current` selects it, expands its
split and scrolls only as far as needed. The row keeps its status colour
while highlighted.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Optional

from PySide6.QtCore import (
    QAbstractItemModel,
    QItemSelectionModel,
    QModelIndex,
    QPersistentModelIndex,
    Qt,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QFont, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QLabel,
    QStackedWidget,
    QStyledItemDelegate,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from profannotate.config.constants import (
    COLOR_ANNOTATED,
    COLOR_PARTIAL,
    COLOR_UNANNOTATED,
)
from profannotate.core.dataset.loader import ClassHist, DatasetIndex, ImageEntry

_GROUP = 0xFFFFFFFFFFFFFFFF  # sentinel for top-level group nodes
_GROUP_ORDER = ("train", "val")
_SELECT_ROW = (
    QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows
)

_BRUSH_GROUP = QBrush(QColor("#E0E0E0"))
_BRUSH_ANNOTATED = QBrush(QColor(COLOR_ANNOTATED))
_BRUSH_PARTIAL = QBrush(QColor(COLOR_PARTIAL))
_BRUSH_UNANNOTATED = QBrush(QColor(COLOR_UNANNOTATED))


class _FileModel(QAbstractItemModel):
    """Two-level model: split groups, then that split's images.

    The model keeps its own row lists. They start as a copy of the index's
    split lists and grow only through `append_entries`, which announces the
    rows (beginInsertRows) — the index's own lists grow without telling
    anyone. Rows are appended in the index's order, so an entry's row is its
    `split_pos`.
    """

    def __init__(self, index: DatasetIndex, parent=None) -> None:
        super().__init__(parent)
        self._index = index
        self._groups: list[tuple[str, list[ImageEntry]]] = []
        self._group_row: dict[str, int] = {}
        for split in _GROUP_ORDER:
            self._add_group(split, list(index.split_entries(split)))
        self._unsaved: set[str] = set()

    def _add_group(self, split: str, entries: list[ImageEntry]) -> None:
        self._group_row[split] = len(self._groups)
        self._groups.append((split, entries))

    # ── Updates ───────────────────────────────────────────────────────────────

    def append_entries(self, new: Iterable[ImageEntry]) -> None:
        """Add rows for entries the index has just gained, split by split."""
        by_split: dict[str, list[ImageEntry]] = {}
        for e in new:
            by_split.setdefault(e.split, []).append(e)
        for split, entries in by_split.items():
            g = self._group_row.get(split)
            if g is None:
                g = len(self._groups)
                self.beginInsertRows(QModelIndex(), g, g)
                self._add_group(split, [])
                self.endInsertRows()
            rows = self._groups[g][1]
            parent = self.index(g, 0)
            self.beginInsertRows(parent, len(rows), len(rows) + len(entries) - 1)
            rows.extend(entries)
            self.endInsertRows()
            self.dataChanged.emit(parent, parent)  # the "[N]" count in the label

    def mark_unsaved(self, image_path: str) -> None:
        self._unsaved.add(image_path)
        self._row_changed(image_path)

    def mark_saved(
        self,
        image_path: str,
        has_label: bool = True,
        classes: ClassHist | None = None,
    ) -> None:
        self._unsaved.discard(image_path)
        # Through the index (O(1) path lookup) so its annotated and per-class
        # counts follow the row's colour.
        gidx = self._index.path_to_gidx.get(image_path)
        if gidx is not None:
            self._index.update_entry(gidx, has_label=has_label, classes=classes)
        self._row_changed(image_path)

    def _row_changed(self, image_path: str) -> None:
        mi = self.index_for_path(image_path)
        if mi.isValid():
            self.dataChanged.emit(mi, mi)

    # ── Lookups ───────────────────────────────────────────────────────────────

    def index_for_path(self, image_path: str) -> QModelIndex:
        """The row showing `image_path`, found in O(1) through the index."""
        entry = self._index.entry_for_path(image_path)
        if entry is None:
            return QModelIndex()
        g = self._group_row.get(entry.split)
        if g is None:
            return QModelIndex()
        rows = self._groups[g][1]
        row = entry.split_pos
        if 0 <= row < len(rows) and rows[row] is entry:
            return self.createIndex(row, 0, g)
        return QModelIndex()  # not announced to the view yet

    def get_entry(self, index: QModelIndex) -> Optional[ImageEntry]:
        if not index.isValid() or index.internalId() == _GROUP:
            return None
        g = int(index.internalId())
        if not (0 <= g < len(self._groups)):
            return None
        entries = self._groups[g][1]
        if 0 <= index.row() < len(entries):
            return entries[index.row()]
        return None

    # ── QAbstractItemModel ────────────────────────────────────────────────────

    def index(self, row: int, col: int, parent: QModelIndex = QModelIndex()) -> QModelIndex:
        if not self.hasIndex(row, col, parent):
            return QModelIndex()
        if not parent.isValid():
            return self.createIndex(row, col, _GROUP)
        return self.createIndex(row, col, parent.row())

    def parent(self, child: QModelIndex) -> QModelIndex:
        if not child.isValid():
            return QModelIndex()
        if child.internalId() == _GROUP:
            return QModelIndex()
        return self.createIndex(int(child.internalId()), 0, _GROUP)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if not parent.isValid():
            return len(self._groups)
        if parent.internalId() == _GROUP:
            g = parent.row()
            return len(self._groups[g][1]) if 0 <= g < len(self._groups) else 0
        return 0

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 1

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        if index.internalId() == _GROUP:
            # Not selectable: the selection is the canvas image, and a click
            # on a split header must not take it away.
            return Qt.ItemFlag.ItemIsEnabled
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        is_group = index.internalId() == _GROUP
        if is_group:
            if role == Qt.ItemDataRole.DisplayRole:
                name, entries = self._groups[index.row()]
                return f"|--{name.upper()}  [{len(entries)}]"
            if role == Qt.ItemDataRole.ForegroundRole:
                return _BRUSH_GROUP
            if role == Qt.ItemDataRole.FontRole:
                f = QFont()
                f.setWeight(QFont.Weight.Bold)
                return f
            return None

        entry = self.get_entry(index)
        if entry is None:
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return f"|-{os.path.basename(entry.image_path)}"
        if role == Qt.ItemDataRole.ForegroundRole:
            if entry.image_path in self._unsaved:
                return _BRUSH_PARTIAL
            if entry.is_corrupted:
                return _BRUSH_UNANNOTATED
            if entry.has_label:
                return _BRUSH_ANNOTATED
            return _BRUSH_UNANNOTATED
        if role == Qt.ItemDataRole.UserRole:
            return entry
        return None


class _StatusColourDelegate(QStyledItemDelegate):
    """Selected rows draw their text with the HighlightedText colour, which
    would hide the row's status. Use the row's own colour instead."""

    def initStyleOption(self, option, index) -> None:  # noqa: N802
        super().initStyleOption(option, index)
        fg = index.data(Qt.ItemDataRole.ForegroundRole)
        if isinstance(fg, QBrush):
            option.palette.setBrush(QPalette.ColorRole.HighlightedText, fg)


class _ExplorerTree(QTreeView):
    """Moving the current row with the keyboard opens that image, so the
    selected row and the canvas never disagree."""

    keyboard_moved = Signal(QModelIndex)

    def selectionCommand(self, index, event=None):  # noqa: N802
        # A click on a split header or on empty space would clear the
        # selection (there is nothing selectable to select). Leave it alone.
        if not index.isValid() or not (index.flags() & Qt.ItemFlag.ItemIsSelectable):
            return QItemSelectionModel.SelectionFlag.NoUpdate
        return super().selectionCommand(index, event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        before = QPersistentModelIndex(self.currentIndex())
        super().keyPressEvent(event)
        after = self.currentIndex()
        if after.isValid() and after != QModelIndex(before):
            self.keyboard_moved.emit(after)


class FileExplorer(QFrame):
    file_selected = Signal(object)  # ImageEntry
    open_folder_requested = Signal()  # kept for external callers

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("sidebar_panel")
        self._model: Optional[_FileModel] = None
        self._current_path: Optional[str] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ── Header ────────────────────────────────────────────────────────────
        hdr = QLabel("FILE EXPLORER")
        hdr.setObjectName("section_header")
        layout.addWidget(hdr)

        # ── Root label ────────────────────────────────────────────────────────
        self._root_label = QLabel("")
        self._root_label.setObjectName("explorer_root")
        self._root_label.setContentsMargins(8, 4, 8, 2)
        layout.addWidget(self._root_label)

        # ── Stacked: placeholder hint  ←→  tree ───────────────────────────────
        self._stack = QStackedWidget()

        # Page 0 — empty placeholder shown before any dataset is opened
        hint_page = QWidget()
        hint_layout = QVBoxLayout(hint_page)
        hint_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint_layout.setSpacing(6)

        # Page 1 — tree view
        self._tree = _ExplorerTree()
        self._tree.setHeaderHidden(True)
        self._tree.setAnimated(False)
        self._tree.setIndentation(12)
        self._tree.setUniformRowHeights(True)
        self._tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._tree.setItemDelegate(_StatusColourDelegate(self._tree))
        self._tree.clicked.connect(self._on_clicked)
        self._tree.keyboard_moved.connect(self._on_clicked)

        self._stack.addWidget(hint_page)  # index 0
        self._stack.addWidget(self._tree)  # index 1
        self._stack.setCurrentIndex(0)

        layout.addWidget(self._stack, stretch=1)

    # ── Public API ────────────────────────────────────────────────────────────

    def load_index(self, index: DatasetIndex) -> None:
        """Show `index` as it stands; later entries arrive via `append_entries`."""
        self._root_label.setText(index.root.name)
        old = self._model
        self._model = _FileModel(index, self)
        if old is not None and old._index.root == index.root:
            # Reloaded (e.g. after a dataset operation): keep the unsaved markers.
            self._model._unsaved = set(old._unsaved)
        self._tree.setModel(self._model)
        if old is not None:
            old.deleteLater()  # parented to this widget; would pile up otherwise
        # Expand only the group rows, never recurse into children
        for row in range(self._model.rowCount()):
            self._tree.expand(self._model.index(row, 0))
        self._stack.setCurrentIndex(1)
        if self._current_path is not None:
            self._select_path(self._current_path)

    def append_entries(self, entries: list[ImageEntry]) -> None:
        """Rows for entries just added to the shown index (streaming load)."""
        if self._model is None:
            return
        model = self._model
        model.append_entries(entries)
        for row in range(model.rowCount()):  # a split that just appeared
            group = model.index(row, 0)
            if not self._tree.isExpanded(group):
                self._tree.expand(group)

    def set_current(self, entry: Optional[ImageEntry]) -> None:
        """Highlight `entry` as the image on the canvas: select its row,
        expand its split and scroll just enough to show it."""
        self._current_path = entry.image_path if entry is not None else None
        if self._current_path is None:
            self._tree.clearSelection()
            return
        self._select_path(self._current_path)

    def current_path(self) -> Optional[str]:
        """Path of the highlighted row, or None."""
        if self._model is None:
            return None
        rows = self._tree.selectionModel().selectedRows()
        entry = self._model.get_entry(rows[0]) if rows else None
        return entry.image_path if entry is not None else None

    def mark_unsaved(self, image_path: str) -> None:
        if self._model:
            self._model.mark_unsaved(image_path)

    def mark_saved(
        self,
        image_path: str,
        has_label: bool = True,
        classes: ClassHist | None = None,
    ) -> None:
        if self._model:
            self._model.mark_saved(image_path, has_label, classes)

    def clear(self) -> None:
        self._model = None
        self._current_path = None
        self._tree.setModel(None)
        self._root_label.setText("")
        self._stack.setCurrentIndex(0)

    # ── Internals ─────────────────────────────────────────────────────────────

    def _select_path(self, image_path: str) -> None:
        if self._model is None:
            return
        mi = self._model.index_for_path(image_path)
        sel = self._tree.selectionModel()
        if not mi.isValid():
            sel.clearSelection()
            return
        parent = mi.parent()
        if not self._tree.isExpanded(parent):
            self._tree.expand(parent)
        sel.setCurrentIndex(mi, _SELECT_ROW)
        self._tree.scrollTo(mi, QAbstractItemView.ScrollHint.EnsureVisible)

    def _on_clicked(self, index: QModelIndex) -> None:
        if self._model is None:
            return
        entry = self._model.get_entry(index)
        if entry is not None:
            self.file_selected.emit(entry)

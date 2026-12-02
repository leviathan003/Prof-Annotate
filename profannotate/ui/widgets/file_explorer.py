"""
profannotate/ui/widgets/file_explorer.py
Sidebar file tree — color-coded by annotation status.
Green = annotated, Yellow = unsaved/partial, Red = no annotations.

The image on the canvas is always the tree's selected row, the way Zed's
project panel marks the active file: `set_current` selects it, expands its
split and scrolls only as far as needed. The row keeps its status colour
while highlighted.

Rows of a dataset with progress marks (core/collab events) show the mark as
a glyph (✓ done, ? review, – skip, ! needs fix) and who has claimed the image
("@me", "@bob"). Review, skip and needs-fix rows take their own colour.

A filter bar narrows the rows by name, split, label state, mark and claim. The model
filters its own row lists (a list comprehension over the index) instead of
going through a QSortFilterProxyModel, whose per-row Python callback costs
seconds at 100k rows. While a filter is on, the arrow keys step through the
listed rows (`visible_position`). Rows stay put when an image's state changes
under the filter (a save does not make an "Unlabelled" row vanish under the
cursor); the filter is re-applied when it changes.
"""

from __future__ import annotations

import operator
import os
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import (
    QAbstractItemModel,
    QItemSelectionModel,
    QModelIndex,
    QPersistentModelIndex,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QFont, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QStackedWidget,
    QStyledItemDelegate,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from profannotate.core.collab.events import CollabState
from profannotate.core.dataset.loader import ClassHist, DatasetIndex, ImageEntry
from profannotate.ui.theme import tokens
from profannotate.ui.widgets.empty_state import EmptyState

_GROUP = 0xFFFFFFFFFFFFFFFF  # sentinel for top-level group nodes
_GROUP_ORDER = ("train", "val")
_SELECT_ROW = (
    QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows
)

_NO_FLAGS = Qt.ItemFlag.NoItemFlags
_GROUP_FLAGS = Qt.ItemFlag.ItemIsEnabled
_ROW_FLAGS = (
    Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemNeverHasChildren
)
_SPLIT_POS = operator.attrgetter("split_pos")
_FILTER_DELAY_MS = 150  # typing pause before the name filter is applied

LABEL_ANY = "any"
LABEL_LABELLED = "labelled"
LABEL_UNLABELLED = "unlabelled"
LABEL_UNSAVED = "unsaved"

CLAIM_ANY = "any"
CLAIM_MINE = "mine"
CLAIM_UNCLAIMED = "unclaimed"
CLAIM_OTHERS = "others"

_GLYPH = {"done": "✓ ", "review": "? ", "skip": "– ", "needs_fix": "! "}


@dataclass(frozen=True, slots=True)
class ExplorerFilter:
    """Which images the explorer lists."""

    text: str = ""  # case-insensitive substring of the file name
    split: Optional[str] = None  # "train" / "val"; None lists every split
    label: str = LABEL_ANY  # LABEL_*
    status: Optional[str] = None  # a core.collab.events status; None = any
    claim: str = CLAIM_ANY  # CLAIM_*

    @property
    def active(self) -> bool:
        return (
            bool(self.text)
            or self.split is not None
            or self.label != LABEL_ANY
            or self.status is not None
            or self.claim != CLAIM_ANY
        )


@dataclass(frozen=True, slots=True)
class CollabView:
    """What the explorer needs to show progress marks: the folded state, how
    an image path maps to its event key, and who "me" is."""

    state: CollabState
    prefix: str  # image_path[len(prefix):] is the key (os.sep → "/")
    me: str

    def key(self, image_path: str) -> str:
        k = image_path[len(self.prefix) :]
        return k.replace(os.sep, "/") if os.sep != "/" else k


def short_annotator(annotator: str) -> str:
    """"alice-at-lab.org" → "alice": ids are made from emails."""
    return annotator.split("-at-", 1)[0] or annotator


NO_FILTER = ExplorerFilter()

_BRUSH_GROUP = QBrush(QColor(tokens.color("status_group")))
_BRUSH_ANNOTATED = QBrush(QColor(tokens.color("status_annotated")))
_BRUSH_PARTIAL = QBrush(QColor(tokens.color("status_partial")))
_BRUSH_UNANNOTATED = QBrush(QColor(tokens.color("status_unannotated")))
_BRUSH_STATUS = {
    "review": QBrush(QColor(tokens.color("status_review"))),
    "skip": QBrush(QColor(tokens.color("status_skip"))),
    "needs_fix": QBrush(QColor(tokens.color("status_needs_fix"))),
}


class _FileModel(QAbstractItemModel):
    """Two-level model: split groups, then that split's images.

    The model keeps its own row lists. They start as a copy of the index's
    split lists (the rows the filter accepts) and grow only through
    `append_entries`, which announces the rows (beginInsertRows) — the
    index's own lists grow without telling anyone. Rows keep the index's
    order, so unfiltered an entry's row is its `split_pos`, and filtered it
    is found by bisecting on `split_pos`.
    """

    def __init__(
        self,
        index: DatasetIndex,
        parent=None,
        filt: ExplorerFilter = NO_FILTER,
        unsaved: Iterable[str] = (),
        collab: Optional[CollabView] = None,
    ) -> None:
        super().__init__(parent)
        self._index = index
        self._filter = filt
        self._unsaved: set[str] = set(unsaved)
        self._collab = collab
        self._groups: list[tuple[str, list[ImageEntry]]] = []
        self._group_row: dict[str, int] = {}
        self._build_groups()

    def _build_groups(self) -> None:
        self._groups, self._group_row = [], {}
        index, filt = self._index, self._filter
        for split in _GROUP_ORDER:
            if filt.split is not None and split != filt.split:
                continue
            entries = index.split_entries(split)
            self._add_group(split, self._accepted(entries) if filt.active else list(entries))

    def _add_group(self, split: str, entries: list[ImageEntry]) -> None:
        self._group_row[split] = len(self._groups)
        self._groups.append((split, entries))

    def _accepted(self, entries: list[ImageEntry]) -> list[ImageEntry]:
        """A new list of the entries the filter lets through, in order. One
        comprehension per criterion keeps it to about 20 ms per 100k entries."""
        filt = self._filter
        rows = entries
        if filt.label == LABEL_LABELLED:
            rows = [e for e in rows if e.has_label]
        elif filt.label == LABEL_UNLABELLED:
            rows = [e for e in rows if not e.has_label]
        elif filt.label == LABEL_UNSAVED:
            unsaved = self._unsaved
            rows = [e for e in rows if e.image_path in unsaved]
        if filt.text:
            needle = filt.text.lower()
            base = os.path.basename
            rows = [e for e in rows if needle in base(e.image_path).lower()]
        c = self._collab
        if filt.status is not None:
            if c is None:
                rows = rows if filt.status == "todo" else []
            else:
                images, key, want = c.state.images, c.key, filt.status
                rows = [
                    e
                    for e in rows
                    if (st := images.get(key(e.image_path))) is not None and st.status == want
                    or (st is None and want == "todo")
                ]
        if filt.claim != CLAIM_ANY:
            if c is None:
                rows = rows if filt.claim == CLAIM_UNCLAIMED else []
            else:
                images, key, me = c.state.images, c.key, c.me

                def owner(e: ImageEntry) -> str:
                    st = images.get(key(e.image_path))
                    return st.claimed_by if st is not None else ""

                if filt.claim == CLAIM_MINE:
                    rows = [e for e in rows if owner(e) == me]
                elif filt.claim == CLAIM_UNCLAIMED:
                    rows = [e for e in rows if not owner(e)]
                else:
                    rows = [e for e in rows if owner(e) not in ("", me)]
        return list(rows) if rows is entries else rows

    def set_collab(self, collab: Optional[CollabView]) -> None:
        """Progress marks changed wholesale (a dataset opened, a sync): the
        filter is applied again and every row repaints."""
        self._collab = collab
        if self._filter.status is not None or self._filter.claim != CLAIM_ANY:
            self.set_filter(self._filter)
        else:
            self.refresh_all()

    def refresh_all(self) -> None:
        for g, (_split, rows) in enumerate(self._groups):
            if rows:
                parent = self.index(g, 0)
                self.dataChanged.emit(self.index(0, 0, parent), self.index(len(rows) - 1, 0, parent))

    def refresh_paths(self, image_paths: Iterable[str]) -> None:
        for path in image_paths:
            self._row_changed(path)

    # ── Filtering ─────────────────────────────────────────────────────────────

    @property
    def filter(self) -> ExplorerFilter:
        return self._filter

    def set_filter(self, filt: ExplorerFilter) -> None:
        self.beginResetModel()
        self._filter = filt
        self._build_groups()
        self.endResetModel()

    def visible_count(self) -> int:
        return sum(len(rows) for _, rows in self._groups)

    def visible_position(self, entry: ImageEntry) -> tuple[list[ImageEntry], int, bool] | None:
        """While a filter is on: `(rows, pos, exact)` for stepping from
        `entry` through the listed rows of its split. If the filter hides
        `entry`, `pos` is where it would sit and `exact` is False; if it
        hides the entry's whole split, the first listed split is used.
        None when no filter is on."""
        if not self._filter.active:
            return None
        g = self._group_row.get(entry.split)
        if g is None:
            return (self._groups[0][1], 0, False) if self._groups else ([], 0, False)
        rows = self._groups[g][1]
        pos = bisect_left(rows, entry.split_pos, key=_SPLIT_POS)
        exact = pos < len(rows) and rows[pos] is entry
        return rows, (pos % len(rows)) if rows else 0, exact

    # ── Updates ───────────────────────────────────────────────────────────────

    def append_entries(self, new: Iterable[ImageEntry]) -> None:
        """Add rows for entries the index has just gained, split by split."""
        filt = self._filter
        by_split: dict[str, list[ImageEntry]] = {}
        for e in new:
            by_split.setdefault(e.split, []).append(e)
        for split, entries in by_split.items():
            if filt.split is not None and split != filt.split:
                continue
            if filt.active:
                entries = self._accepted(entries)  # may be empty: the total still grew
            g = self._group_row.get(split)
            if g is None:
                g = len(self._groups)
                self.beginInsertRows(QModelIndex(), g, g)
                self._add_group(split, [])
                self.endInsertRows()
            rows = self._groups[g][1]
            parent = self.index(g, 0)
            if entries:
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
        if self._filter.active:
            row = bisect_left(rows, row, key=_SPLIT_POS)
        if 0 <= row < len(rows) and rows[row] is entry:
            return self.createIndex(row, 0, g)
        return QModelIndex()  # filtered out, or not announced to the view yet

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

    # The view calls index() and flags() for every row it lays out (100k+ on
    # a large dataset), so they stay minimal: no hasIndex() (two more calls
    # back into Python per row) and flags built once, not per call.

    def index(self, row: int, col: int, parent: QModelIndex = QModelIndex()) -> QModelIndex:
        if col != 0 or row < 0:
            return QModelIndex()
        groups = self._groups
        if not parent.isValid():
            return self.createIndex(row, 0, _GROUP) if row < len(groups) else QModelIndex()
        if parent.internalId() != _GROUP:
            return QModelIndex()
        g = parent.row()
        if 0 <= g < len(groups) and row < len(groups[g][1]):
            return self.createIndex(row, 0, g)
        return QModelIndex()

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

    def hasChildren(self, parent: QModelIndex = QModelIndex()) -> bool:  # noqa: N802
        if not parent.isValid():
            return bool(self._groups)
        return parent.internalId() == _GROUP and self.rowCount(parent) > 0

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return _NO_FLAGS
        # Split headers are not selectable: the selection is the canvas image,
        # and a click on a header must not take it away. Image rows say they
        # never have children, so the view doesn't ask each one.
        return _GROUP_FLAGS if index.internalId() == _GROUP else _ROW_FLAGS

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        is_group = index.internalId() == _GROUP
        if is_group:
            if role == Qt.ItemDataRole.DisplayRole:
                name, entries = self._groups[index.row()]
                if self._filter.active:
                    total = len(self._index.split_entries(name))
                    return f"{name.upper()}  {len(entries):,} of {total:,}"
                return f"{name.upper()}  {len(entries):,}"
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
        c = self._collab
        st = c.state.images.get(c.key(entry.image_path)) if c is not None else None
        if role == Qt.ItemDataRole.DisplayRole:
            name = os.path.basename(entry.image_path)
            branch = "├─ "  # the same on every row: rows stream in, a "last" one would go stale
            if st is None:
                return f"{branch}{name}"
            owner = ""
            if st.claimed_by:
                owner = "  @me" if st.claimed_by == c.me else f"  @{short_annotator(st.claimed_by)}"
            return f"{branch}{_GLYPH.get(st.status, '')}{name}{owner}"
        if role == Qt.ItemDataRole.ForegroundRole:
            if entry.image_path in self._unsaved:
                return _BRUSH_PARTIAL
            if entry.is_corrupted:
                return _BRUSH_UNANNOTATED
            if st is not None:
                brush = _BRUSH_STATUS.get(st.status)
                if brush is not None:
                    return brush
                if st.status == "done":
                    return _BRUSH_ANNOTATED  # done, even with no instances
            if entry.has_label:
                return _BRUSH_ANNOTATED
            return _BRUSH_UNANNOTATED
        if role == Qt.ItemDataRole.ToolTipRole and st is not None:
            parts = []
            if st.status != "todo":
                parts.append(f"{st.status.replace('_', ' ')} (by {st.status_by or '?'})")
            if st.claimed_by:
                parts.append(f"claimed by {st.claimed_by}")
            if st.note:
                parts.append(st.note)
            return "\n".join(parts) or None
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


class _FilterEdit(QLineEdit):
    """Esc clears the filter text, or hands focus back when it is empty."""

    escaped = Signal()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            if self.text():
                self.clear()
            else:
                self.escaped.emit()
            return
        super().keyPressEvent(event)


# (status, label) of the chips; None = any mark.
_CHIPS: tuple[tuple[Optional[str], str], ...] = (
    (None, "All"),
    ("todo", "Todo"),
    ("done", "Done"),
    ("review", "Review"),
    ("needs_fix", "Fix"),
    ("skip", "Skip"),
)


class _StatusChips(QWidget):
    """One-of chips filtering by progress mark, each with its live count
    (plan 4.1). Shared datasets only: elsewhere every image is todo."""

    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(3)
        grid.setVerticalSpacing(3)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.chips: dict[Optional[str], QPushButton] = {}
        for n, (status, label) in enumerate(_CHIPS):
            chip = QPushButton(label)
            chip.setObjectName("status_chip")
            chip.setProperty("status", status or "any")
            chip.setCheckable(True)
            chip.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setToolTip(f"List {label.lower()} images" if status else "List every image")
            self._group.addButton(chip)
            grid.addWidget(chip, n // 3, n % 3)
            self.chips[status] = chip
        self.chips[None].setChecked(True)
        self._group.buttonClicked.connect(lambda _b: self.changed.emit())

    def status(self) -> Optional[str]:
        for status, chip in self.chips.items():
            if chip.isChecked():
                return status
        return None

    def set_status(self, status: Optional[str]) -> None:
        self.chips.get(status, self.chips[None]).setChecked(True)

    def set_counts(self, counts: Optional[dict], total: int) -> None:
        counts = counts or {}
        todo = max(0, total - sum(counts.values()))
        for status, label in _CHIPS:
            n = total if status is None else todo if status == "todo" else counts.get(status, 0)
            self.chips[status].setText(f"{label} {n:,}")


class FileExplorer(QFrame):
    file_selected = Signal(object)  # ImageEntry
    open_folder_requested = Signal()  # kept for external callers
    filter_changed = Signal(object)  # ExplorerFilter
    filter_finished = Signal()  # Enter / Esc in the filter field: focus the canvas

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("sidebar_panel")
        self._model: Optional[_FileModel] = None
        self._current_path: Optional[str] = None
        self._filter = NO_FILTER
        self._collab: Optional[CollabView] = None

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

        layout.addWidget(self._build_filter_bar())

        # ── Stacked: placeholder hint  ←→  tree ───────────────────────────────
        self._stack = QStackedWidget()

        # Page 0 — empty state shown before any dataset is opened
        hint_page = EmptyState(
            "folder",
            "No dataset open",
            "Ctrl+O opens a dataset folder.",
            actions=(("open", "Open dataset", "folder"),),
        )
        hint_page.action_triggered.connect(lambda _a: self.open_folder_requested.emit())
        self.empty_state = hint_page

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

    def _build_filter_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("explorer_filter_bar")
        col = QVBoxLayout(bar)
        col.setContentsMargins(6, 2, 6, 4)
        col.setSpacing(3)

        self._filter_edit = _FilterEdit()
        self._filter_edit.setObjectName("explorer_filter")
        self._filter_edit.setPlaceholderText("Filter by name…  (Ctrl+P)")
        self._filter_edit.setClearButtonEnabled(True)
        col.addWidget(self._filter_edit)

        row = QHBoxLayout()
        row.setSpacing(4)
        self._split_combo = QComboBox()
        self._split_combo.setObjectName("explorer_filter_combo")
        for text, split in (("All splits", None), ("Train", "train"), ("Val", "val")):
            self._split_combo.addItem(text, split)
        self._label_combo = QComboBox()
        self._label_combo.setObjectName("explorer_filter_combo")
        for text, state in (
            ("Any state", LABEL_ANY),
            ("Labelled", LABEL_LABELLED),
            ("Unlabelled", LABEL_UNLABELLED),
            ("Unsaved", LABEL_UNSAVED),
        ):
            self._label_combo.addItem(text, state)
        self._count_label = QLabel("")
        self._count_label.setObjectName("dimmed")
        row.addWidget(self._split_combo)
        row.addWidget(self._label_combo)
        row.addStretch()
        row.addWidget(self._count_label)
        col.addLayout(row)

        self._status_chips = _StatusChips()
        col.addWidget(self._status_chips)

        row2 = QHBoxLayout()
        row2.setSpacing(4)
        self._claim_combo = QComboBox()
        self._claim_combo.setObjectName("explorer_filter_combo")
        for text, claim in (
            ("Anyone's", CLAIM_ANY),
            ("Claimed by me", CLAIM_MINE),
            ("Unclaimed", CLAIM_UNCLAIMED),
            ("Claimed by others", CLAIM_OTHERS),
        ):
            self._claim_combo.addItem(text, claim)
        row2.addWidget(self._claim_combo)
        row2.addStretch()
        self._collab_row = QWidget()
        self._collab_row.setLayout(row2)
        row2.setContentsMargins(0, 0, 0, 0)
        col.addWidget(self._collab_row)
        # Marks and claims exist on shared datasets only.
        self._status_chips.hide()
        self._collab_row.hide()

        # Typing is debounced so a 100k-row refilter doesn't run per key.
        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(_FILTER_DELAY_MS)
        self._filter_timer.timeout.connect(self._apply_filter)
        self._filter_edit.textChanged.connect(lambda _t: self._filter_timer.start())
        self._filter_edit.returnPressed.connect(self._on_filter_return)
        self._filter_edit.escaped.connect(self.filter_finished)
        self._split_combo.currentIndexChanged.connect(lambda _i: self._apply_filter())
        self._label_combo.currentIndexChanged.connect(lambda _i: self._apply_filter())
        self._status_chips.changed.connect(self._apply_filter)
        self._claim_combo.currentIndexChanged.connect(lambda _i: self._apply_filter())
        return bar

    # ── Public API ────────────────────────────────────────────────────────────

    def load_index(self, index: DatasetIndex) -> None:
        """Show `index` as it stands; later entries arrive via `append_entries`.
        Reloading the same dataset keeps the filter and the unsaved markers;
        another dataset starts unfiltered."""
        self._root_label.setText(index.root.name)
        old = self._model
        same_root = old is not None and old._index.root == index.root
        if not same_root and self._filter.active:
            self._set_filter_widgets(NO_FILTER)
            self._filter = NO_FILTER
        self._model = _FileModel(
            index, self, self._filter, old._unsaved if same_root else (), self._collab
        )
        self._tree.setModel(self._model)
        if old is not None:
            old.deleteLater()  # parented to this widget; would pile up otherwise
        # Expand only the group rows, never recurse into children
        for row in range(self._model.rowCount()):
            self._tree.expand(self._model.index(row, 0))
        self._stack.setCurrentIndex(1)
        self._update_count()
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
        self._update_count()
        if self._current_path is not None and not self._tree.selectionModel().hasSelection():
            self._select_path(self._current_path)  # its row may only just be listed

    # ── Progress marks ────────────────────────────────────────────────────────

    def set_collab(self, collab: Optional[CollabView]) -> None:
        """Show progress marks and claims from `collab` (None: none)."""
        self._collab = collab
        self._status_chips.setVisible(collab is not None)
        self._collab_row.setVisible(collab is not None)
        if self._model is not None:
            self._model.set_collab(collab)
            self._update_count()
            if self._current_path is not None:
                self._select_path(self._current_path)

    def set_status_counts(self, counts: Optional[dict], total: int) -> None:
        """Counts on the status chips (StatsPanel.status_counts_changed)."""
        self._status_chips.set_counts(counts, total)

    def refresh_marks(self, image_paths: Optional[Iterable[str]] = None) -> None:
        """Marks changed for these images (all when None): repaint their rows.
        Rows stay put under a mark filter, as they do on a save."""
        if self._model is None:
            return
        if image_paths is None:
            self._model.refresh_all()
        else:
            self._model.refresh_paths(image_paths)

    def reapply_filter(self) -> None:
        """Filter the rows again (e.g. after a claim under a claim filter)."""
        if self._model is not None and self._filter.active:
            self._model.set_filter(self._filter)
            for row in range(self._model.rowCount()):
                self._tree.expand(self._model.index(row, 0))
            self._update_count()
            if self._current_path is not None:
                self._select_path(self._current_path)

    def visible_entries(self) -> list[ImageEntry]:
        """Every listed image, in order (train, then val)."""
        if self._model is None:
            return []
        return [e for _, rows in self._model._groups for e in rows]

    # ── Filter ────────────────────────────────────────────────────────────────

    @property
    def filter(self) -> ExplorerFilter:
        return self._filter

    def set_filter(self, filt: ExplorerFilter) -> None:
        """Set the filter (and the filter bar to match)."""
        self._set_filter_widgets(filt)
        self._apply_filter()

    def focus_filter(self) -> None:
        self._filter_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self._filter_edit.selectAll()

    def visible_position(self, entry: ImageEntry) -> tuple[list[ImageEntry], int, bool] | None:
        """Where `entry` sits among the listed rows of its split while a
        filter is on, for stepping through them: see
        `_FileModel.visible_position`. None when no filter is on."""
        if self._model is None:
            return None
        return self._model.visible_position(entry)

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
        self._count_label.setText("")
        self._stack.setCurrentIndex(0)

    # ── Internals ─────────────────────────────────────────────────────────────

    def _read_filter_widgets(self) -> ExplorerFilter:
        return ExplorerFilter(
            text=self._filter_edit.text().strip(),
            split=self._split_combo.currentData(),
            label=self._label_combo.currentData() or LABEL_ANY,
            status=self._status_chips.status(),
            claim=self._claim_combo.currentData() or CLAIM_ANY,
        )

    def _set_filter_widgets(self, filt: ExplorerFilter) -> None:
        widgets = (
            self._filter_edit,
            self._split_combo,
            self._label_combo,
            self._status_chips,
            self._claim_combo,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            self._filter_edit.setText(filt.text)
            self._split_combo.setCurrentIndex(max(0, self._split_combo.findData(filt.split)))
            self._label_combo.setCurrentIndex(max(0, self._label_combo.findData(filt.label)))
            self._status_chips.set_status(filt.status)
            self._claim_combo.setCurrentIndex(max(0, self._claim_combo.findData(filt.claim)))
        finally:
            for w in widgets:
                w.blockSignals(False)

    def _apply_filter(self) -> None:
        self._filter_timer.stop()
        filt = self._read_filter_widgets()
        if filt == self._filter:
            return
        self._filter = filt
        model = self._model
        if model is not None:
            model.set_filter(filt)
            for row in range(model.rowCount()):
                self._tree.expand(model.index(row, 0))
            self._update_count()
            if self._current_path is not None:
                self._select_path(self._current_path)
        self.filter_changed.emit(filt)

    def _on_filter_return(self) -> None:
        """Apply at once; if the canvas image isn't listed, open the first
        image that is. Then hand focus back to the canvas."""
        self._apply_filter()
        model = self._model
        if model is not None and self._filter.active:
            listed = (
                self._current_path is not None
                and model.index_for_path(self._current_path).isValid()
            )
            if not listed:
                first = next((rows[0] for _, rows in model._groups if rows), None)
                if first is not None:
                    self.file_selected.emit(first)
        self.filter_finished.emit()

    def _update_count(self) -> None:
        model = self._model
        if model is None or not self._filter.active:
            self._count_label.setText("")
            return
        self._count_label.setText(f"{model.visible_count()} / {model._index.total}")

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

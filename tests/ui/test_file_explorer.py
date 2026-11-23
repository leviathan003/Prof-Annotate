"""File explorer (plan 2.1).

- Streaming: the loader hands the GUI thread fresh chunks; the index and the
  explorer grow there, rows are inserted (never a model rebuild per chunk),
  and chunks from a replaced load are dropped.
- The image on the canvas is the tree's selected row, as Zed's project panel
  marks the active file: it follows every way of moving, expands its split,
  scrolls into view, keeps its status colour, and snaps back when navigation
  is blocked.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QModelIndex, QPoint, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QStyleOptionViewItem

from profannotate.config.constants import COLOR_ANNOTATED, COLOR_PARTIAL, COLOR_UNANNOTATED
from profannotate.core.dataset import loader
from profannotate.core.dataset.loader import DatasetIndex, ImageEntry

from .conftest import BBOX_YAML

pytestmark = pytest.mark.gui


def _rows(model, group: int) -> list[str]:
    parent = model.index(group, 0)
    return [
        model.get_entry(model.index(r, 0, parent)).image_path for r in range(model.rowCount(parent))
    ]


@pytest.fixture
def small_chunks(monkeypatch):
    """Make the GUI loader stream in chunks of 2, so a tiny dataset arrives
    in several pieces."""
    real = loader.iter_entry_chunks
    monkeypatch.setattr(loader, "iter_entry_chunks", lambda root, chunk_size=2: real(root, 2))


# ── Streaming into the explorer ───────────────────────────────────────────────


def test_append_entries_inserts_rows(qapp, tmp_path) -> None:
    from profannotate.ui.widgets.file_explorer import _FileModel

    idx = DatasetIndex(root=tmp_path)
    model = _FileModel(idx)
    inserted: list[tuple[int, int, int]] = []
    model.rowsInserted.connect(lambda parent, a, b: inserted.append((parent.row(), a, b)))
    resets: list[int] = []
    model.modelReset.connect(lambda: resets.append(1))

    chunk = [ImageEntry(f"t{i}.jpg", f"t{i}.txt", "train") for i in range(3)]
    chunk.append(ImageEntry("v0.jpg", "v0.txt", "val"))
    idx.extend(chunk)
    model.append_entries(chunk)
    more = [ImageEntry("t3.jpg", "t3.txt", "train")]
    idx.extend(more)
    model.append_entries(more)

    assert inserted == [(0, 0, 2), (1, 0, 0), (0, 3, 3)]
    assert not resets
    assert model.data(model.index(0, 0)) == "|--TRAIN  [4]"
    for e in idx.entries:  # the row is the entry's split position
        mi = model.index_for_path(e.image_path)
        assert mi.row() == e.split_pos and model.get_entry(mi) is e


def test_open_streams_rows_without_rebuilding(
    main_window, open_dataset, make_dataset, small_chunks, qtbot
) -> None:
    root = make_dataset(train=5, val=3, yaml=BBOX_YAML)
    win = main_window
    models: set[int] = set()
    orig = win._file_explorer.append_entries

    def _spy(chunk) -> None:
        models.add(id(win._file_explorer._model))
        orig(chunk)

    win._file_explorer.append_entries = _spy
    open_dataset(win, root)
    qtbot.waitUntil(
        lambda: getattr(win, "_progress_dlg", None) is None and win._dataset_index.total == 8
    )

    model = win._file_explorer._model
    assert len(models) == 1, "one model for the whole stream"
    idx = win._dataset_index
    assert _rows(model, 0) == [e.image_path for e in idx.train_entries]
    assert _rows(model, 1) == [e.image_path for e in idx.val_entries]


def test_chunks_from_a_replaced_load_are_dropped(main_window, open_dataset, make_dataset) -> None:
    root = make_dataset(train=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    idx = win._dataset_index
    stray = [ImageEntry(str(Path(root, "zz.jpg")), "zz.txt", "train")]
    win._on_index_chunk(win._load_gen - 1, stray)
    assert (
        idx.total == 2
        and win._file_explorer._model.rowCount(win._file_explorer._model.index(0, 0)) == 2
    )


# ── Active row ────────────────────────────────────────────────────────────────


def test_highlight_follows_the_canvas(main_window, open_dataset, make_dataset) -> None:
    root = make_dataset(train=4, val=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    explorer = win._file_explorer
    idx = win._dataset_index
    assert explorer.current_path() == idx.train_entries[0].image_path, "first image on open"

    win._navigate_next()
    win._navigate_next()
    assert explorer.current_path() == idx.train_entries[2].image_path
    win._navigate_prev()
    assert explorer.current_path() == idx.train_entries[1].image_path

    win._on_entry_selected(idx.val_entries[1])  # e.g. a click
    assert explorer.current_path() == idx.val_entries[1].image_path
    win._navigate_next()  # wraps within val
    assert explorer.current_path() == idx.val_entries[0].image_path
    assert len(explorer._tree.selectionModel().selectedRows()) == 1


def test_highlight_expands_and_scrolls_to_the_row(
    main_window, open_dataset, make_dataset, qtbot
) -> None:
    root = make_dataset(train=40, val=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    qtbot.waitUntil(lambda: getattr(win, "_progress_dlg", None) is None)
    explorer = win._file_explorer
    tree, model = explorer._tree, explorer._model
    tree.setFixedHeight(120)  # a few rows visible
    qtbot.wait(10)

    train_group = model.index(0, 0)
    tree.collapse(train_group)
    last = win._dataset_index.train_entries[-1]
    win._on_entry_selected(last)

    assert tree.isExpanded(train_group), "the split is expanded again"
    mi = model.index_for_path(last.image_path)
    assert tree.viewport().rect().intersects(tree.visualRect(mi)), "row scrolled into view"


def test_blocked_navigation_puts_the_highlight_back(
    main_window, open_dataset, make_dataset, monkeypatch
) -> None:
    root = make_dataset(train=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    explorer = win._file_explorer
    idx = win._dataset_index
    shown = win._current_entry

    # A click first selects the row, then asks the window to open it.
    target = idx.train_entries[2]
    explorer._tree.setCurrentIndex(explorer._model.index_for_path(target.image_path))
    assert explorer.current_path() == target.image_path

    monkeypatch.setattr(win, "_autosave_current", lambda **_: False)  # bbox violations
    win._on_entry_selected(target)
    assert win._current_entry is shown
    assert explorer.current_path() == shown.image_path


def test_split_headers_are_not_selectable(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=2, val=1, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    explorer = win._file_explorer
    model, tree = explorer._model, explorer._tree
    group = model.index(1, 0)
    assert not model.flags(group) & Qt.ItemFlag.ItemIsSelectable

    qtbot.mouseClick(
        tree.viewport(), Qt.MouseButton.LeftButton, pos=tree.visualRect(group).center()
    )
    assert explorer.current_path() == win._current_entry.image_path, "header click keeps it"

    below = tree.viewport().rect().bottomLeft() + QPoint(5, -5)
    assert not tree.indexAt(below).isValid()
    qtbot.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=below)
    assert explorer.current_path() == win._current_entry.image_path, "empty-space click keeps it"


def test_keyboard_in_the_tree_opens_the_image(
    main_window, open_dataset, make_dataset, qtbot
) -> None:
    root = make_dataset(train=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    tree = win._file_explorer._tree
    tree.setFocus()
    qtbot.keyClick(tree, Qt.Key.Key_Down)
    entries = win._dataset_index.train_entries
    assert win._current_entry is entries[1]
    assert win._file_explorer.current_path() == entries[1].image_path


def test_click_opens_the_image(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    explorer = win._file_explorer
    target = win._dataset_index.train_entries[2]
    rect = explorer._tree.visualRect(explorer._model.index_for_path(target.image_path))
    qtbot.mouseClick(explorer._tree.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    assert win._current_entry is target
    assert explorer.current_path() == target.image_path


def test_highlighted_row_keeps_its_status_colour(qapp, tmp_path) -> None:
    from profannotate.ui.widgets.file_explorer import _FileModel, _StatusColourDelegate

    idx = DatasetIndex(root=tmp_path)
    idx.extend(
        [
            ImageEntry("a.jpg", "a.txt", "train", has_label=True),
            ImageEntry("b.jpg", "b.txt", "train"),
            ImageEntry("c.jpg", "c.txt", "train", has_label=True),
        ]
    )
    model = _FileModel(idx)
    model.mark_unsaved("c.jpg")
    delegate = _StatusColourDelegate()
    for path, colour in (
        ("a.jpg", COLOR_ANNOTATED),
        ("b.jpg", COLOR_UNANNOTATED),
        ("c.jpg", COLOR_PARTIAL),
    ):
        opt = QStyleOptionViewItem()
        delegate.initStyleOption(opt, model.index_for_path(path))
        assert opt.palette.color(QPalette.ColorRole.HighlightedText) == QColor(colour)


def test_status_change_repaints_only_that_row(qapp, tmp_path) -> None:
    from profannotate.ui.widgets.file_explorer import _FileModel

    idx = DatasetIndex(root=tmp_path)
    idx.extend([ImageEntry(f"{c}.jpg", f"{c}.txt", "train") for c in "abc"])
    model = _FileModel(idx)
    changed: list[tuple[QModelIndex, QModelIndex]] = []
    model.dataChanged.connect(lambda a, b, _roles=None: changed.append((a, b)))

    model.mark_saved("b.jpg", has_label=True, classes=((0, 1),))
    assert [(a.row(), b.row(), a.parent().row()) for a, b in changed] == [(1, 1, 0)]
    assert idx.annotated_count == 1 and idx.class_counts() == {0: (1, 1)}

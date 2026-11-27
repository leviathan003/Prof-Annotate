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
    from profannotate.ui.controllers.index_loader import DatasetIndexLoader as _DatasetIndexLoader

    monkeypatch.setattr(_DatasetIndexLoader, "chunk_size", 2)
    monkeypatch.setattr(_DatasetIndexLoader, "batch_interval", 0)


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
    chunks: list[int] = []
    orig = win.file_explorer.append_entries

    def _spy(chunk) -> None:
        models.add(id(win.file_explorer._model))
        chunks.append(len(chunk))
        orig(chunk)

    win.file_explorer.append_entries = _spy
    open_dataset(win, root)
    qtbot.waitUntil(
        lambda: win.progress.dialog is None and win.dataset.index.total == 8
    )

    model = win.file_explorer._model
    assert chunks == [2, 2, 2, 2], "streamed in several chunks"
    assert len(models) == 1, "one model for the whole stream"
    idx = win.dataset.index
    assert _rows(model, 0) == [e.image_path for e in idx.train_entries]
    assert _rows(model, 1) == [e.image_path for e in idx.val_entries]


def test_chunks_from_a_replaced_load_are_dropped(main_window, open_dataset, make_dataset) -> None:
    root = make_dataset(train=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    idx = win.dataset.index
    stray = [ImageEntry(str(Path(root, "zz.jpg")), "zz.txt", "train")]
    win.dataset._on_index_chunk(win.dataset._load_gen - 1, stray)
    assert (
        idx.total == 2
        and win.file_explorer._model.rowCount(win.file_explorer._model.index(0, 0)) == 2
    )


def test_a_replaced_load_winds_down_quietly(
    main_window, open_dataset, make_dataset, dialogs, qtbot
) -> None:
    """Loads now outlive their last chunk (they read class histograms), so
    replacing one mid-way is common: it stops, saves its cache and its
    thread ends; its errors are not shown."""
    labels = {f"train/img_{i:03d}": "0 .5 .5 .2 .2\n" for i in range(30)}
    first = make_dataset(train=30, yaml=BBOX_YAML, labels=labels)
    second = make_dataset(train=2, yaml=BBOX_YAML)
    win = main_window
    win.dataset.start_index_load(first, flat=False, gen_yaml=False)
    open_dataset(win, second)  # replaces the first load straight away
    qtbot.waitUntil(lambda: not win.dataset._loaders, timeout=5000)
    assert win.dataset.index.root == second.resolve()
    assert win.dataset.index.total == 2

    win.dataset._on_index_failed(win.dataset._load_gen - 1, "boom")
    assert dialogs.errors == [], "a replaced load's error is dropped"
    win.dataset._on_index_failed(win.dataset._load_gen, "boom")
    assert dialogs.errors == ["ErrorDialog"]


# ── Active row ────────────────────────────────────────────────────────────────


def test_highlight_follows_the_canvas(main_window, open_dataset, make_dataset) -> None:
    root = make_dataset(train=4, val=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    explorer = win.file_explorer
    idx = win.dataset.index
    assert explorer.current_path() == idx.train_entries[0].image_path, "first image on open"

    win.nav.next()
    win.nav.next()
    assert explorer.current_path() == idx.train_entries[2].image_path
    win.nav.prev()
    assert explorer.current_path() == idx.train_entries[1].image_path

    win.nav.select_entry(idx.val_entries[1])  # e.g. a click
    assert explorer.current_path() == idx.val_entries[1].image_path
    win.nav.next()  # wraps within val
    assert explorer.current_path() == idx.val_entries[0].image_path
    assert len(explorer._tree.selectionModel().selectedRows()) == 1


def test_highlight_expands_and_scrolls_to_the_row(
    main_window, open_dataset, make_dataset, qtbot
) -> None:
    root = make_dataset(train=40, val=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    qtbot.waitUntil(lambda: win.progress.dialog is None)
    explorer = win.file_explorer
    tree, model = explorer._tree, explorer._model
    tree.setFixedHeight(120)  # a few rows visible
    qtbot.wait(10)

    train_group = model.index(0, 0)
    tree.collapse(train_group)
    last = win.dataset.index.train_entries[-1]
    win.nav.select_entry(last)

    assert tree.isExpanded(train_group), "the split is expanded again"
    mi = model.index_for_path(last.image_path)
    assert tree.viewport().rect().intersects(tree.visualRect(mi)), "row scrolled into view"


def test_blocked_navigation_puts_the_highlight_back(
    main_window, open_dataset, make_dataset, monkeypatch
) -> None:
    root = make_dataset(train=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    explorer = win.file_explorer
    idx = win.dataset.index
    shown = win.nav.current_entry

    # A click first selects the row, then asks the window to open it.
    target = idx.train_entries[2]
    explorer._tree.setCurrentIndex(explorer._model.index_for_path(target.image_path))
    assert explorer.current_path() == target.image_path

    monkeypatch.setattr(win.session, "autosave_current", lambda **_: False)  # bbox violations
    win.nav.select_entry(target)
    assert win.nav.current_entry is shown
    assert explorer.current_path() == shown.image_path


def test_split_headers_are_not_selectable(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=2, val=1, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    explorer = win.file_explorer
    model, tree = explorer._model, explorer._tree
    group = model.index(1, 0)
    assert not model.flags(group) & Qt.ItemFlag.ItemIsSelectable

    qtbot.mouseClick(
        tree.viewport(), Qt.MouseButton.LeftButton, pos=tree.visualRect(group).center()
    )
    assert explorer.current_path() == win.nav.current_entry.image_path, "header click keeps it"

    below = tree.viewport().rect().bottomLeft() + QPoint(5, -5)
    assert not tree.indexAt(below).isValid()
    qtbot.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=below)
    assert explorer.current_path() == win.nav.current_entry.image_path, "empty-space click keeps it"


def test_keyboard_in_the_tree_opens_the_image(
    main_window, open_dataset, make_dataset, qtbot
) -> None:
    root = make_dataset(train=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    tree = win.file_explorer._tree
    tree.setFocus()
    qtbot.keyClick(tree, Qt.Key.Key_Down)
    entries = win.dataset.index.train_entries
    assert win.nav.current_entry is entries[1]
    assert win.file_explorer.current_path() == entries[1].image_path


def test_click_opens_the_image(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    explorer = win.file_explorer
    target = win.dataset.index.train_entries[2]
    rect = explorer._tree.visualRect(explorer._model.index_for_path(target.image_path))
    qtbot.mouseClick(explorer._tree.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    assert win.nav.current_entry is target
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


# ── Filter bar ────────────────────────────────────────────────────────────────


def _synthetic_index(tmp_path, train: int, val: int = 0, labelled=lambda i: False):
    idx = DatasetIndex(root=tmp_path)
    idx.extend(
        ImageEntry(f"/d/images/{split}/Img_{i:03d}.jpg", f"{i}.txt", split, has_label=labelled(i))
        for split, n in (("train", train), ("val", val))
        for i in range(n)
    )
    return idx


def _names(model, group: int) -> list[str]:
    return [Path(p).name for p in _rows(model, group)]


def test_model_filters_by_name_split_and_label(qapp, tmp_path) -> None:
    from profannotate.ui.widgets.file_explorer import ExplorerFilter, _FileModel

    idx = _synthetic_index(tmp_path, train=12, val=3, labelled=lambda i: i % 3 == 0)
    model = _FileModel(idx)
    resets: list[int] = []
    model.modelReset.connect(lambda: resets.append(1))

    model.set_filter(ExplorerFilter(text="IMG_01"))  # case-insensitive substring
    assert _names(model, 0) == ["Img_010.jpg", "Img_011.jpg"]
    assert _names(model, 1) == []
    assert model.data(model.index(0, 0)) == "|--TRAIN  [2/12]"
    assert resets == [1], "one reset per filter change"

    model.set_filter(ExplorerFilter(label="labelled"))
    assert _names(model, 0) == ["Img_000.jpg", "Img_003.jpg", "Img_006.jpg", "Img_009.jpg"]
    assert _names(model, 1) == ["Img_000.jpg"]

    model.set_filter(ExplorerFilter(split="val", label="unlabelled"))
    assert model.rowCount() == 1, "only the val split"
    assert _names(model, 0) == ["Img_001.jpg", "Img_002.jpg"]

    model.mark_unsaved(idx.train_entries[4].image_path)
    model.set_filter(ExplorerFilter(label="unsaved"))
    assert _names(model, 0) == ["Img_004.jpg"]

    model.set_filter(ExplorerFilter())
    assert len(_rows(model, 0)) == 12 and model.data(model.index(0, 0)) == "|--TRAIN  [12]"


def test_filtered_rows_are_found_without_a_scan(qapp, tmp_path, monkeypatch) -> None:
    from profannotate.ui.widgets.file_explorer import ExplorerFilter, _FileModel

    idx = _synthetic_index(tmp_path, train=20, labelled=lambda i: i % 2 == 1)
    model = _FileModel(idx, filt=ExplorerFilter(label="labelled"))

    def _no_scan(self, other):  # noqa: ARG001
        raise AssertionError("compared entries (a linear scan)")

    monkeypatch.setattr(ImageEntry, "__eq__", _no_scan)
    for e in idx.train_entries:
        mi = model.index_for_path(e.image_path)
        if e.has_label:
            assert model.get_entry(mi) is e and mi.row() == e.split_pos // 2
        else:
            assert not mi.isValid(), "filtered out"


def test_streamed_entries_pass_through_the_filter(qapp, tmp_path) -> None:
    from profannotate.ui.widgets.file_explorer import ExplorerFilter, _FileModel

    idx = DatasetIndex(root=tmp_path)
    model = _FileModel(idx, filt=ExplorerFilter(text="keep"))
    inserted: list[tuple[int, int]] = []
    model.rowsInserted.connect(lambda parent, a, b: inserted.append((a, b)))
    chunk = [
        ImageEntry("/d/keep_a.jpg", "a.txt", "train"),
        ImageEntry("/d/drop_b.jpg", "b.txt", "train"),
        ImageEntry("/d/keep_c.jpg", "c.txt", "train"),
    ]
    idx.extend(chunk)
    model.append_entries(chunk)
    assert _names(model, 0) == ["keep_a.jpg", "keep_c.jpg"]
    assert inserted == [(0, 1)]


def test_filter_bar_applies_after_typing(main_window, open_dataset, make_dataset, qtbot) -> None:
    root = make_dataset(train=12, val=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    explorer = win.file_explorer
    qtbot.keyClicks(explorer._filter_edit, "img_01")
    assert explorer.filter.text == "", "debounced"
    qtbot.waitUntil(lambda: explorer.filter.text == "img_01", timeout=2000)
    assert _names(explorer._model, 0) == ["img_010.jpg", "img_011.jpg"]
    assert explorer._count_label.text() == "2 / 14"

    explorer._split_combo.setCurrentIndex(explorer._split_combo.findData("val"))
    assert explorer.filter.split == "val", "combos apply at once"
    assert explorer._model.rowCount() == 1


def test_arrow_keys_follow_the_filter(main_window, open_dataset, make_dataset) -> None:
    from profannotate.ui.widgets.file_explorer import ExplorerFilter

    labels = {f"train/img_{i:03d}": "0 .5 .5 .2 .2\n" for i in (1, 3, 4)}
    root = make_dataset(train=6, val=2, yaml=BBOX_YAML, labels=labels)
    win = main_window
    open_dataset(win, root)
    train = win.dataset.index.train_entries
    explorer = win.file_explorer
    assert win.nav.current_entry is train[0]

    explorer.set_filter(ExplorerFilter(label="labelled"))
    assert explorer.current_path() is None, "img_000 is not listed"
    win.nav.next()
    assert win.nav.current_entry is train[1], "the first listed image after the current one"
    win.nav.next()
    assert win.nav.current_entry is train[3], "skips the unlabelled img_002"
    win.nav.next()
    win.nav.next()
    assert win.nav.current_entry is train[1], "wraps within the listed rows"
    win.nav.prev()
    assert win.nav.current_entry is train[4]
    assert explorer.current_path() == train[4].image_path

    win.nav.select_entry(train[5])  # e.g. opened before the filter changed
    win.nav.prev()
    assert win.nav.current_entry is train[4], "the last listed image before it"

    explorer.set_filter(ExplorerFilter())
    win.nav.next()
    assert win.nav.current_entry is train[5], "unfiltered: every image again"


def test_prefetch_window_follows_the_filter(
    main_window, open_dataset, make_dataset, monkeypatch
) -> None:
    from profannotate.ui.widgets.file_explorer import ExplorerFilter

    root = make_dataset(train=30, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    asked: list[list[str]] = []
    monkeypatch.setattr(
        win.canvas,
        "prefetch_window",
        lambda rows, pos, direction=0: asked.append([r.image_path for r in rows]),
    )
    win.file_explorer.set_filter(ExplorerFilter(text="img_00"))  # img_000 .. img_009
    assert asked, "re-planned when the filter changed"
    assert {Path(p).name for p in asked[-1]} <= {f"img_00{i}.jpg" for i in range(10)}


def test_enter_opens_the_first_match_and_esc_clears(
    main_window, open_dataset, make_dataset, qtbot
) -> None:
    root = make_dataset(train=8, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    explorer = win.file_explorer
    finished: list[int] = []
    explorer.filter_finished.connect(lambda: finished.append(1))
    edit = explorer._filter_edit

    explorer.focus_filter()
    qtbot.keyClicks(edit, "img_005")
    qtbot.keyClick(edit, Qt.Key.Key_Return)
    assert Path(win.nav.current_entry.image_path).name == "img_005.jpg"
    assert finished == [1]

    qtbot.keyClick(edit, Qt.Key.Key_Escape)
    assert edit.text() == "" and finished == [1], "Esc clears first"
    qtbot.waitUntil(lambda: not explorer.filter.active, timeout=2000)
    qtbot.keyClick(edit, Qt.Key.Key_Escape)
    assert finished == [1, 1], "then hands focus back"


def test_filter_survives_a_reload_but_not_another_dataset(
    main_window, open_dataset, make_dataset, qtbot
) -> None:
    from profannotate.ui.widgets.file_explorer import ExplorerFilter

    root = make_dataset(train=5, yaml=BBOX_YAML)
    other = make_dataset(train=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    explorer = win.file_explorer
    explorer.set_filter(ExplorerFilter(text="img_00"))
    open_dataset(win, root)  # e.g. after a dataset operation
    assert explorer.filter.text == "img_00" and explorer._filter_edit.text() == "img_00"
    open_dataset(win, other)
    assert not explorer.filter.active and explorer._filter_edit.text() == ""
    assert len(_rows(explorer._model, 0)) == 3


def test_filtering_100k_rows_is_fast(qapp, tmp_path) -> None:
    import time

    from profannotate.ui.widgets.file_explorer import ExplorerFilter, _FileModel

    idx = _synthetic_index(tmp_path, train=90_000, val=10_000, labelled=lambda i: i % 2 == 0)
    model = _FileModel(idx)
    t0 = time.perf_counter()
    model.set_filter(ExplorerFilter(text="img_0", label="labelled"))
    elapsed = time.perf_counter() - t0
    assert model.visible_count() == 100  # Img_000..Img_099, even, in both splits
    assert elapsed < 0.5, f"{elapsed:.2f}s"

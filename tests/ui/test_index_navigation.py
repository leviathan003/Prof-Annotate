"""Navigation and the explorer use the index's stored positions (plan 1.5).

Arrow keys, explorer clicks and the prefetch window used `list.index()` with a
value-comparing `ImageEntry.__eq__`: three O(N) scans per step. They now read
`gidx` / `split_pos` and the path map instead.
"""

from __future__ import annotations

import pytest

from profannotate.core.dataset.loader import DatasetIndex, ImageEntry

from .conftest import BBOX_YAML

pytestmark = pytest.mark.gui


def test_navigation_never_scans(main_window, open_dataset, make_dataset, monkeypatch) -> None:
    """Any linear scan compares entries; make that comparison fail loudly."""
    root = make_dataset(train=4, val=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)

    def _no_scan(self, other):  # noqa: ARG001
        raise AssertionError("navigation compared entries (a linear scan)")

    monkeypatch.setattr(ImageEntry, "__eq__", _no_scan)
    idx = win._dataset_index
    train, val = idx.train_entries, idx.val_entries

    for expected in train[1:] + train[:1]:  # forward, wrapping within train
        win._navigate_next()
        assert win._current_entry is expected
    win._navigate_prev()
    assert win._current_entry is train[-1]

    win._on_entry_selected(val[2])  # explorer click
    assert win._current_entry is val[2]
    win._navigate_next()
    assert win._current_entry is val[0], "wraps within val, never back into train"
    win._navigate_prev()
    assert win._current_entry is val[2]


def test_explorer_click_on_entry_from_older_index(main_window, open_dataset, make_dataset) -> None:
    """A click on an entry object from a previous load of the same dataset
    resolves by path instead of being dropped."""
    root = make_dataset(train=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    current = win._dataset_index.entries[2]
    stale = ImageEntry(current.image_path, current.label_path, current.split)
    win._on_entry_selected(stale)
    assert win._current_entry is current


def test_mark_saved_updates_index_counts(main_window, open_dataset, make_dataset) -> None:
    root = make_dataset(train=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    idx = win._dataset_index
    before = idx.annotated_count
    path = idx.entries[1].image_path

    win._file_explorer.mark_saved(path, has_label=True)
    assert idx.entries[1].has_label is True
    assert idx.annotated_count == before + 1

    win._file_explorer.mark_saved(path, has_label=False)
    assert idx.annotated_count == before


def test_explorer_rows_do_not_grow_unannounced(qapp, tmp_path) -> None:
    """The index's split lists are live and grow while streaming; the model
    keeps its own rows, which grow only through append_entries (announced)."""
    from profannotate.ui.widgets.file_explorer import _FileModel

    idx = DatasetIndex(root=tmp_path)
    idx.add(ImageEntry(str(tmp_path / "a.jpg"), str(tmp_path / "a.txt"), "train"))
    model = _FileModel(idx)
    train_group = model.index(0, 0)
    assert model.rowCount(train_group) == 1

    idx.add(ImageEntry(str(tmp_path / "b.jpg"), str(tmp_path / "b.txt"), "train"))
    assert model.rowCount(train_group) == 1
    fresh = _FileModel(idx)
    assert fresh.rowCount(fresh.index(0, 0)) == 2

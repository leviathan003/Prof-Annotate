"""Stats panel per-class counts (plan 2.1).

Each class named in data.yaml gets a row with its instance count and the
number of images containing it; ids the labels use but data.yaml doesn't name
are flagged. Saves update the counts at once from the index; label files are
read (by the loader, after the last chunk) only for images whose classes the
index cache doesn't have, and only if they have a label.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from profannotate.core.annotation.models import Annotation, BBox
from profannotate.core.dataset import index_cache

from ..conftest import age_tree

pytestmark = pytest.mark.gui

YAML = {"names": ["person", "car", "bike"], "kpt_shape": [0, 3]}
BOX = ".5 .5 .2 .2"


def _settled(win, qtbot) -> None:
    panel = win.stats_panel
    qtbot.waitUntil(
        lambda: (
            win.progress.dialog is None
            and win.dataset.index is not None
            and win.dataset.index.classes_pending == 0
            and not win.dataset._loaders
            and not panel._render_timer.isActive()
        ),
        timeout=5000,
    )


def _value(win, key: str) -> str:
    return win.stats_panel._rows[key].text()


@pytest.fixture
def ds(make_dataset) -> Path:
    return make_dataset(
        train=3,
        val=1,
        yaml=YAML,
        labels={
            "train/img_000": f"0 {BOX}\n0 {BOX}\n1 {BOX}\n",
            "train/img_001": f"0 {BOX}\n7 {BOX}\n",
            "val/img_000": f"1 {BOX}\n",
        },
    )


def test_rows_per_class(main_window, open_dataset, ds, qtbot) -> None:
    win = main_window
    open_dataset(win, ds)
    _settled(win, qtbot)
    assert _value(win, "0 person") == "3  ·  2 img"
    assert _value(win, "1 car") == "2  ·  2 img"
    assert _value(win, "2 bike") == "0  ·  0 img", "declared but unused classes still show"
    undeclared = win.stats_panel._rows["7 (not in data.yaml)"]
    assert undeclared.text() == "1  ·  1 img"
    assert undeclared.objectName() == "stat_value_red"
    assert "2 instance(s) in 2 of 4 image(s)" in win.stats_panel._rows["1 car"].toolTip()
    assert _value(win, "CLASSES") == "", "no progress shown once every label is read"


def test_save_updates_counts_without_a_rescan(
    main_window, open_dataset, ds, qtbot, monkeypatch
) -> None:
    win = main_window
    open_dataset(win, ds)
    _settled(win, qtbot)
    reads: list[str] = []
    monkeypatch.setattr(index_cache, "read_label_classes", lambda p: reads.append(p) or ())

    canvas = win.canvas
    assert Path(canvas.image_path).name == "img_000.jpg"
    canvas._undo.push(canvas._annotations)
    canvas._annotations.add_instance(Annotation(2, bbox=BBox(0.5, 0.5, 0.4, 0.4)))
    canvas._mark_dirty()
    win.nav.next()  # autosaves img_000: 0,0,1 + 2

    assert _value(win, "2 bike") == "1  ·  1 img", "updated at once"
    assert not win.dataset._loaders and reads == [], "no label was re-read"


def test_unlabelled_images_are_never_opened(
    main_window, open_dataset, ds, qtbot, monkeypatch
) -> None:
    reads: list[str] = []
    real = index_cache.read_label_classes
    monkeypatch.setattr(index_cache, "read_label_classes", lambda p: reads.append(p) or real(p))
    win = main_window
    open_dataset(win, ds)
    _settled(win, qtbot)
    assert sorted(Path(p).name for p in reads) == ["img_000.txt", "img_000.txt", "img_001.txt"]
    assert win.dataset.index.total == 4


def test_renamed_class_in_data_yaml(main_window, open_dataset, ds, qtbot) -> None:
    from profannotate.core.dataset.yaml_handler import load_yaml, save_yaml

    win = main_window
    open_dataset(win, ds)
    _settled(win, qtbot)
    data = load_yaml(ds)
    data["names"] = ["human", "car", "bike"]
    save_yaml(ds, data)
    win.yaml_editor.yaml_saved.emit("")
    assert _value(win, "0 human") == "3  ·  2 img"
    assert "0 person" not in win.stats_panel._rows


def test_counts_do_not_bleed_across_datasets(
    main_window, open_dataset, ds, make_dataset, qtbot
) -> None:
    win = main_window
    open_dataset(win, ds)
    _settled(win, qtbot)
    other = make_dataset(
        train=1,
        yaml={"names": ["dog"], "kpt_shape": [0, 3]},
        labels={"train/img_000": f"0 {BOX}\n"},
    )
    open_dataset(win, other)
    _settled(win, qtbot)
    rows = win.stats_panel._rows
    assert _value(win, "0 dog") == "1  ·  1 img"
    assert not any(k.startswith(("1 ", "7 ")) for k in rows)


def test_counts_follow_a_streaming_open(
    main_window, open_dataset, make_dataset, qtbot, monkeypatch
) -> None:
    """The dataset arrives in several chunks; every labelled image's classes
    are read once the last one is in."""
    from profannotate.ui.controllers.index_loader import DatasetIndexLoader as _DatasetIndexLoader

    monkeypatch.setattr(_DatasetIndexLoader, "chunk_size", 2)
    monkeypatch.setattr(_DatasetIndexLoader, "batch_interval", 0)
    labels = {f"train/img_{i:03d}": f"{i % 2} {BOX}\n" for i in range(9)}
    root = make_dataset(train=9, yaml={"names": ["a", "b"], "kpt_shape": [0, 3]}, labels=labels)
    win = main_window
    open_dataset(win, root)
    _settled(win, qtbot)
    assert win.dataset.index.class_counts() == {0: (5, 5), 1: (4, 4)}
    assert _value(win, "0 a") == "5  ·  5 img"


def test_reopen_reads_no_labels(main_window, open_dataset, ds, qtbot, monkeypatch) -> None:
    """The index cache holds every label's histogram: a reopen has the full
    class counts without reading a single label."""
    age_tree(ds)
    win = main_window
    open_dataset(win, ds)
    _settled(win, qtbot)
    reads: list[str] = []
    real = index_cache.read_label_classes
    monkeypatch.setattr(index_cache, "read_label_classes", lambda p: reads.append(p) or real(p))
    first = win.dataset.index
    open_dataset(win, ds)
    _settled(win, qtbot)
    assert win.dataset.index is not first, "a fresh load"
    assert reads == []
    assert _value(win, "0 person") == "3  ·  2 img"
    assert _value(win, "7 (not in data.yaml)") == "1  ·  1 img"


def _start_paced_loader(make_dataset):
    import threading

    from profannotate.ui.controllers.index_loader import DatasetIndexLoader as _DatasetIndexLoader

    root = make_dataset(train=2, yaml=YAML, labels={"train/img_000": f"0 {BOX}\n"})
    worker = _DatasetIndexLoader(root, gen=1)
    worker.pace_classes()
    events: list[str] = []
    worker.index_complete.connect(lambda gen: events.append("complete"))
    worker.classes_ready.connect(lambda gen, batch: events.append("classes"))
    worker.finished.connect(lambda gen: events.append("finished"))
    thread = threading.Thread(target=worker.run, daemon=True)
    thread.start()
    return worker, thread, events


def test_class_reads_wait_until_the_gui_has_the_index(qapp, make_dataset, qtbot) -> None:
    """Reading labels in Python competes for the GIL with the GUI thread still
    working through queued chunks, so the loader waits for index_taken()."""
    worker, thread, events = _start_paced_loader(make_dataset)
    qtbot.waitUntil(lambda: "complete" in events, timeout=5000)
    qtbot.wait(150)
    assert events == ["complete"], "no class reads before the GUI has the index"
    worker.index_taken()
    thread.join(5)
    # Emitted from a plain thread, so queued to the GUI thread.
    qtbot.waitUntil(lambda: events[-1] == "finished", timeout=2000)
    assert events == ["complete", "classes", "finished"]


def test_a_stopped_loader_does_not_wait_for_the_gui(qapp, make_dataset, qtbot) -> None:
    worker, thread, events = _start_paced_loader(make_dataset)
    qtbot.waitUntil(lambda: "complete" in events, timeout=5000)
    worker._stop = True
    thread.join(2)
    assert not thread.is_alive()
    qtbot.waitUntil(lambda: events[-1] == "finished", timeout=2000)
    assert events == ["complete", "finished"]


def test_a_reload_waits_for_the_previous_cache_save(
    main_window, open_dataset, ds, qtbot, monkeypatch
) -> None:
    """Reopening the same dataset (e.g. after a bulk keypoint edit) while the
    previous load is still writing its index cache: the new load scans after
    that write, so it reads no labels."""
    import time

    age_tree(ds)
    real_save = index_cache.DatasetScan.save

    def _slow_save(self) -> None:
        time.sleep(0.4)
        real_save(self)

    monkeypatch.setattr(index_cache.DatasetScan, "save", _slow_save)
    win = main_window
    open_dataset(win, ds)
    qtbot.waitUntil(lambda: win.dataset.index.classes_pending == 0, timeout=5000)
    assert win.dataset._loaders, "the first load is still saving"
    reads: list[str] = []
    real = index_cache.read_label_classes
    monkeypatch.setattr(index_cache, "read_label_classes", lambda p: reads.append(p) or real(p))
    open_dataset(win, ds)
    _settled(win, qtbot)
    assert reads == []
    assert _value(win, "0 person") == "3  ·  2 img"

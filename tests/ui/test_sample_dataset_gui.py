"""MainWindow driven on the committed 19-keypoint sample dataset through the
real open path (`_open_dataset`)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.gui


def _lines(label: str | Path) -> list[str]:
    return [ln for ln in Path(label).read_text(encoding="utf-8").splitlines() if ln.strip()]


@pytest.fixture
def opened(main_window, sample_dataset, qtbot, dialogs):
    win = main_window
    win.dataset.open_dataset(sample_dataset)
    qtbot.waitUntil(
        lambda: (
            win.progress.dialog is None
            and win.canvas.image_path is not None
            and win.dataset.index is not None
        ),
        timeout=5000,
    )
    return win


def _wait_shown(win, qtbot) -> None:
    # During a reload the new index exists before its first chunk: no image
    # is current until then.
    qtbot.waitUntil(
        lambda: (
            win.nav.current_entry is not None
            and win.canvas.image_path == win.nav.current_entry.image_path
        ),
        timeout=3000,
    )


def test_opens_without_prompts(opened, dialogs) -> None:
    assert dialogs.errors == [] and dialogs.confirms == []
    assert opened.dataset.index.num_keypoints == 19


def test_walk_every_image(opened, qtbot) -> None:
    win = opened
    seen = []
    for _ in range(len(win.dataset.index.train_entries)):
        _wait_shown(win, qtbot)
        ann = win.canvas._annotations
        assert len(ann.instances) == len(_lines(win.nav.current_entry.label_path))
        assert all(len(i.keypoints) == 19 and i.mask is None for i in ann.instances)
        seen.append(Path(ann.image_path).name)
        win.nav.next()
    assert seen == [f"train_{i:03d}.jpg" for i in range(1, 9)]
    _wait_shown(win, qtbot)
    assert Path(win.canvas.image_path).name == "train_001.jpg", "wraps within the split"


def test_class_distribution_reaches_stats_panel(opened, qtbot) -> None:
    idx = opened.dataset.index
    qtbot.waitUntil(lambda: idx.classes_pending == 0, timeout=8000)
    assert idx.class_counts() == {0: (99, 10)}  # 99 persons in all 10 images
    qtbot.waitUntil(lambda: "0 person" in opened.stats_panel._rows, timeout=3000)
    assert opened.stats_panel._rows["0 person"].text() == "99  ·  10 img"


def test_keypoint_edit_autosaves_only_that_point(opened, qtbot) -> None:
    win = opened
    _wait_shown(win, qtbot)
    canvas = win.canvas
    ann = canvas._annotations
    label = Path(ann.label_path)
    before = [[float(v) for v in ln.split()] for ln in _lines(label)]
    inst = ann.instances[0]
    k = next(i for i, kp in enumerate(inst.keypoints) if kp and kp.visibility > 0)
    canvas._undo.push(ann)
    inst.keypoints[k].x += 0.001
    canvas._mark_dirty()
    win.nav.next()
    after = [[float(v) for v in ln.split()] for ln in _lines(label)]
    expected = [row[:] for row in before]
    expected[0][5 + 3 * k] += 0.001
    for a, e in zip(after, expected):
        assert a == pytest.approx(e, abs=2e-6)


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_bulk_kpt_removal_undo_restores_files_and_layout(opened, qtbot, eol) -> None:
    """Regression: Signal(dict) emptied the undo payload, so Ctrl+Z restored
    nothing; once restored, the index kept K=14 and parsed 19-kpt lines as
    13 kpts + a polygon. Undo restores the files byte for byte, CRLF ones
    (made on Windows, or a Windows checkout) included."""
    from profannotate.ui.dialogs.kpt_bulk_edit_dialog import _BulkKptWorker

    win = opened
    root = win.dataset.root
    for f in [*(root / "labels").rglob("*.txt"), root / "data.yaml"]:
        f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", eol))
    snapshot = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    got: list = []
    worker = _BulkKptWorker(root, {0, 1, 2, 3, 4}, win.dataset.index.active_keypoint_names)
    worker.finished.connect(win.dataset._on_bulk_kpt_done)
    worker.finished.connect(got.append)
    worker.run()
    assert len(got[0]) == 11, "10 labels + data.yaml backed up"
    qtbot.waitUntil(
        lambda: win.dataset.index is not None and win.dataset.index.num_keypoints == 14,
        timeout=5000,
    )
    _wait_shown(win, qtbot)

    win.session.undo()
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == snapshot
    qtbot.waitUntil(
        lambda: win.dataset.index is not None and win.dataset.index.num_keypoints == 19,
        timeout=5000,
    )
    for _ in range(3):
        _wait_shown(win, qtbot)
        assert win.canvas.num_keypoints == 19
        assert all(
            len(i.keypoints) == 19 and i.mask is None for i in win.canvas._annotations.instances
        )
        win.nav.next()


def test_first_image_uses_the_dataset_keypoint_count(
    main_window, sample_dataset, qtbot, monkeypatch
) -> None:
    """data.yaml is read before the first image is shown. The old loader
    applied it after the whole stream to the index object the GUI thread was
    already reading, so on a large dataset the first image was loaded with
    the schema's 133 keypoints (and the parser warned about 19). Here the
    stream pauses after its first chunk until the first image is loaded, as
    it effectively does on a large dataset."""
    import threading

    from profannotate.core.dataset.index_cache import DatasetScan

    first_load = threading.Event()
    real_chunks = DatasetScan.chunks

    def _paused(self, chunk_size=2000):
        for i, chunk in enumerate(real_chunks(self, 2)):
            yield chunk
            if i == 0:
                first_load.wait(5)

    monkeypatch.setattr(DatasetScan, "chunks", _paused)
    win = main_window
    seen: list[int] = []
    real_load = win.canvas.load_entry

    def _record(entry, *, num_keypoints, **kw):
        seen.append(num_keypoints)
        first_load.set()
        return real_load(entry, num_keypoints=num_keypoints, **kw)

    win.canvas.load_entry = _record
    win.dataset.open_dataset(sample_dataset)
    qtbot.waitUntil(
        lambda: win.progress.dialog is None and bool(seen), timeout=8000
    )
    assert seen[0] == 19

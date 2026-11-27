"""Image prefetcher (plan 2.2) and the canvas's use of it.

Regressions kept from plan 1.3: the foreground image renders even when its
decode was started by a prefetch or an earlier visit (canvas stuck on the
previous image), late results never replace a newer image or reset edits.

New in 2.2: one priority queue (foreground first, then neighbours nearest
first, travel side first), stale queued work dropped on every move, a window
that leans toward the travel direction and shrinks to the byte budget,
eviction outside the window first, decode to QImage and label parsing on the
worker, parsed labels re-read when the file changed since.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from profannotate.ui.widgets.image_prefetcher import FrameCache, ImagePrefetcher

pytestmark = pytest.mark.gui

BOX = "0 0.5 0.5 0.4 0.4\n"


@pytest.fixture
def canvas(qtbot):
    from profannotate.ui.widgets.canvas import AnnotationCanvas

    c = AnnotationCanvas()
    qtbot.addWidget(c)
    return c


def _entries(root: Path) -> list[SimpleNamespace]:
    paths = sorted((root / "images" / "train").glob("*.jpg"))
    return [
        SimpleNamespace(
            image_path=str(p), label_path=str(root / "labels" / "train" / f"{p.stem}.txt")
        )
        for p in paths
    ]


@pytest.fixture
def images(make_dataset):
    return _entries(make_dataset(train=3, labels={"train/img_000": BOX}))


@pytest.fixture
def rows(make_dataset):
    return _entries(make_dataset(train=40))


# ── foreground ────────────────────────────────────────────────────────────────


def test_foreground_takes_over_a_queued_prefetch(canvas, images, stalled_canvas_loads):
    loads = stalled_canvas_loads(canvas)
    a, b, c = images
    canvas.prefetcher.set_window([b, a, c], 0, 1, 0)  # queues A and C
    assert a.image_path in loads.queued()
    canvas.load_entry(a, num_keypoints=0)
    assert loads.queued()[0] == a.image_path, "the foreground jumps the queue"
    assert loads.queued().count(a.image_path) == 1, "no duplicate decode"
    loads.deliver(a.image_path)
    assert canvas.image_path == a.image_path


def test_foreground_waits_for_its_running_decode(canvas, images, stalled_canvas_loads):
    loads = stalled_canvas_loads(canvas)
    a, b, _c = images
    canvas.load_entry(a, num_keypoints=0)
    running = loads.take(a.image_path)  # A is being decoded...
    canvas.load_entry(b, num_keypoints=0)
    canvas.load_entry(a, num_keypoints=0)  # ...when A is wanted again
    assert a.image_path not in loads.queued(), "no second decode of A"
    loads.deliver(b.image_path)
    assert canvas.image_path is None, "B is no longer wanted and must not paint"
    loads.finish(running)
    assert canvas.image_path == a.image_path


def test_stale_result_does_not_replace_newer_image(canvas, images, stalled_canvas_loads):
    loads = stalled_canvas_loads(canvas)
    a, b, _c = images
    canvas.load_entry(a, num_keypoints=0)
    canvas.load_entry(b, num_keypoints=0)
    job_a = loads.take(a.image_path)
    loads.deliver(b.image_path)
    assert canvas.image_path == b.image_path
    loads.finish(job_a)
    assert canvas.image_path == b.image_path
    assert canvas.prefetcher.is_cached(a.image_path), "late result is still cached"


def test_duplicate_completion_does_not_reset_edits(canvas, images, stalled_canvas_loads):
    from profannotate.core.annotation.models import Annotation, BBox

    loads = stalled_canvas_loads(canvas)
    a = images[1]
    canvas.load_entry(a, num_keypoints=0)
    job = loads.take(a.image_path)
    loads.finish(job)
    canvas.annotations().add_instance(Annotation(0, bbox=BBox(0.5, 0.5, 0.2, 0.2)))
    canvas._mark_dirty()
    loads.finish(job)  # e.g. a prefetch of the same path landing late
    assert canvas.is_dirty()
    assert len(canvas.annotations().instances) == 1


def test_failed_foreground_load_is_reported(canvas, images, stalled_canvas_loads, monkeypatch):
    loads = stalled_canvas_loads(canvas)
    failed = []
    monkeypatch.setattr(canvas, "_on_image_failed", lambda: failed.append(True))
    canvas.load_entry(images[0], num_keypoints=0)
    loads.deliver(images[0].image_path, fail=True)
    assert failed == [True]
    assert canvas.image_path is None


def test_unsaved_override_is_shown_dirty(canvas, images, stalled_canvas_loads):
    from profannotate.core.annotation.models import Annotation, BBox, ImageAnnotations

    loads = stalled_canvas_loads(canvas)
    a = images[0]
    edits = ImageAnnotations(
        a.image_path, a.label_path, [Annotation(0, bbox=BBox(0.5, 0.5, 0.3, 0.3))]
    )
    canvas.load_entry(a, num_keypoints=0, unsaved=edits)
    job = loads.take(a.image_path)
    assert not job.want_label, "the label on disk isn't needed"
    loads.finish(job)
    assert canvas.annotations() is edits
    assert canvas.is_dirty()


def test_cached_frame_paints_synchronously(canvas, images, stalled_canvas_loads):
    loads = stalled_canvas_loads(canvas)
    a, b, _c = images
    canvas.load_entry(a, num_keypoints=0)
    loads.deliver(a.image_path)
    canvas.load_entry(b, num_keypoints=0)
    loads.deliver(b.image_path)
    canvas.load_entry(a, num_keypoints=0)
    assert canvas.image_path == a.image_path, "A was cached: painted at once"
    assert loads.queued() == [], "only its label could be wanted, and it is read on the spot"


# ── labels ────────────────────────────────────────────────────────────────────


def test_label_is_parsed_on_the_worker(canvas, images, stalled_canvas_loads, monkeypatch):
    loads = stalled_canvas_loads(canvas)
    a = images[0]
    canvas.load_entry(a, num_keypoints=0)
    job = loads.take(a.image_path)
    assert job.want_label
    from profannotate.core.annotation import parser

    real = parser.parse_label_file
    calls: list[str] = []
    monkeypatch.setattr(parser, "parse_label_file", lambda *a, **k: calls.append("x") or real(*a, **k))
    loads.finish(job)
    assert calls == ["x"], "parsed once, in the job"
    assert len(canvas.annotations().instances) == 1


def test_label_written_after_prefetch_is_read_again(canvas, images, stalled_canvas_loads):
    loads = stalled_canvas_loads(canvas)
    a, b, c = images
    canvas.prefetcher.set_window([a, b, c], 0, 1, 0)
    loads.deliver(b.image_path)  # B's frame and (empty) label are cached
    Path(b.label_path).write_text(BOX + BOX, encoding="utf-8")
    canvas.load_entry(b, num_keypoints=0)
    assert canvas.image_path == b.image_path
    assert len(canvas.annotations().instances) == 2, "the stale parse was dropped"


def test_parsed_label_is_handed_out_once(canvas, images, stalled_canvas_loads):
    loads = stalled_canvas_loads(canvas)
    a, b, c = images
    canvas.prefetcher.set_window([b, a, c], 0, 1, 0)
    loads.deliver(a.image_path)
    canvas.load_entry(a, num_keypoints=0)
    first = canvas.annotations()
    canvas.load_entry(b, num_keypoints=0)
    loads.deliver(b.image_path)
    canvas.load_entry(a, num_keypoints=0)
    assert canvas.annotations() is not first, "edited in place: never reused"


def test_save_forgets_the_parsed_label(canvas, images, stalled_canvas_loads):
    loads = stalled_canvas_loads(canvas)
    a, b, c = images
    canvas.load_entry(b, num_keypoints=0)
    loads.deliver(b.image_path)
    canvas.prefetcher._labels[b.image_path] = ("stale", None)
    assert canvas.save(validate=False)
    assert b.image_path not in canvas.prefetcher._labels


# ── window ────────────────────────────────────────────────────────────────────


def test_window_leans_toward_travel(qapp):
    p = ImagePrefetcher(window=8)
    assert p.window_shape(1) == (6, 2)
    assert p.window_shape(-1) == (2, 6)
    assert p.window_shape(0) == (4, 4)


def test_window_shrinks_to_the_budget(qapp):
    p = ImagePrefetcher(window=12, budget_mb=64)
    assert p.window_size() == 12
    p._est_frame = 16 * 2**20  # 16 MB frames: 4 fit, one is the foreground
    assert p.window_size() == 3
    p._est_frame = 200 * 2**20
    assert p.window_size() == 2, "never below two neighbours"


def test_neighbours_queue_nearest_first_travel_side_first(qapp, rows, stalled_canvas_loads):
    p = ImagePrefetcher(window=8)
    loads = stalled_canvas_loads(SimpleNamespace(prefetcher=p))
    order = p.set_window(rows, 10, 1, 0)
    names = [Path(x).stem for x in order]
    assert names == ["img_011", "img_009", "img_012", "img_008", "img_013", "img_014", "img_015", "img_016"]
    assert loads.queued() == order
    back = [Path(x).stem for x in p.set_window(rows, 10, -1, 0)]
    assert back[:2] == ["img_009", "img_011"]


def test_window_wraps_at_the_ends(qapp, rows, stalled_canvas_loads):
    p = ImagePrefetcher(window=4)
    stalled_canvas_loads(SimpleNamespace(prefetcher=p))
    names = {Path(x).stem for x in p.set_window(rows, 0, 0, 0)}
    assert names == {"img_001", "img_002", "img_039", "img_038"}


def test_moving_drops_queued_work_outside_the_window(qapp, rows, stalled_canvas_loads):
    p = ImagePrefetcher(window=6)
    loads = stalled_canvas_loads(SimpleNamespace(prefetcher=p))
    p.set_window(rows, 5, 1, 0)
    order = p.set_window(rows, 30, 1, 0)
    assert set(loads.queued()) == set(order), "only the new window is left"
    assert len(p._inflight) == len(order)


def test_cached_and_queued_neighbours_are_not_requeued(qapp, rows, stalled_canvas_loads):
    p = ImagePrefetcher(window=4)
    loads = stalled_canvas_loads(SimpleNamespace(prefetcher=p))
    first = p.set_window(rows, 10, 1, 0)
    loads.deliver(first[0])
    p.set_window(rows, 10, 1, 0)
    assert first[0] not in loads.queued()
    assert len(loads.queued()) == len(first) - 1


def test_undecodable_neighbour_is_not_retried(qapp, rows, stalled_canvas_loads):
    p = ImagePrefetcher(window=2)
    loads = stalled_canvas_loads(SimpleNamespace(prefetcher=p))
    bad = p.set_window(rows, 10, 1, 0)[0]
    loads.deliver(bad, fail=True)
    p.set_window(rows, 10, 1, 0)
    assert bad not in loads.queued()


def test_real_workers_fill_the_window(qapp, rows, qtbot):
    p = ImagePrefetcher(window=6, workers=2)
    order = p.set_window(rows, 20, 1, 0)
    qtbot.waitUntil(lambda: all(p.is_cached(x) for x in order), timeout=5000)
    entry = next(r for r in rows if r.image_path == order[0])
    img, _label = p.request(entry, 0)
    assert img is not None and not img.isNull(), "a neighbour is a cache hit"
    p.shutdown()


def test_decoded_frames_are_native_32_bit(qapp, images):
    from PySide6.QtGui import QImage

    from profannotate.ui.widgets.image_prefetcher import decode_qimage

    img = decode_qimage(images[0].image_path, None)
    assert img.format() == QImage.Format.Format_RGB32
    assert (img.width(), img.height()) == (32, 24)


# ── frame cache ───────────────────────────────────────────────────────────────


def _img(kb: int):
    from PySide6.QtGui import QImage

    side = int((kb * 1024 / 4) ** 0.5)
    return QImage(side, side, QImage.Format.Format_RGB32)


def test_eviction_takes_frames_outside_the_window_first(qapp):
    one = _img(64).sizeInBytes()
    cache = FrameCache(budget_bytes=3 * one)
    cache.rank = {"cur": 0, "n1": 1, "n2": 2}
    cache.pinned = "cur"
    for key in ("old", "cur", "n1", "n2"):
        cache.put(key, _img(64))
    assert "old" not in cache and len(cache) == 3


def test_eviction_then_takes_the_farthest_neighbour(qapp):
    one = _img(64).sizeInBytes()
    cache = FrameCache(budget_bytes=3 * one)
    cache.rank = {"cur": 0, "n1": 1, "n2": 2, "n3": 3}
    cache.pinned = "cur"
    for key in ("n3", "cur", "n1", "n2"):
        cache.put(key, _img(64))
    assert "n3" not in cache, "the farthest neighbour goes, though not the oldest"
    assert "cur" in cache


def test_foreground_is_never_evicted(qapp):
    cache = FrameCache(budget_bytes=1)
    cache.pinned = "cur"
    cache.put("cur", _img(64))
    cache.put("other", _img(64))
    assert "cur" in cache


# ── navigation ────────────────────────────────────────────────────────────────


def test_navigation_passes_the_travel_direction(main_window, open_dataset, make_dataset):
    from .conftest import BBOX_YAML

    root = make_dataset(train=6, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    seen: list[int] = []
    real = win.canvas.prefetch_window

    def _spy(rows, pos, direction=0):
        seen.append(direction)
        return real(rows, pos, direction)

    win.canvas.prefetch_window = _spy
    win.nav.next()
    win.nav.prev()
    win.nav.select_entry(win.dataset.index.entries[4])
    assert seen == [1, -1, 0]


def test_a_prefetched_label_waits_for_its_frame(canvas, images, stalled_canvas_loads, monkeypatch):
    """Label parsed ahead, frame not yet decoded: the foreground job skips the
    label and the cached parse is used when the frame lands (no re-parse)."""
    from profannotate.core.annotation import parser
    from profannotate.ui.widgets.image_prefetcher import label_key

    loads = stalled_canvas_loads(canvas)
    a = images[0]
    parsed = parser.parse_label_file(a.image_path, a.label_path, 0)
    canvas.prefetcher._labels[a.image_path] = (label_key(a.label_path, 0), parsed)
    canvas.load_entry(a, num_keypoints=0)
    job = loads.take(a.image_path)
    assert not job.want_label, "the cached parse is still current"
    monkeypatch.setattr(parser, "parse_label_file", lambda *a, **k: pytest.fail("re-parsed"))
    loads.finish(job)
    assert canvas.annotations() is parsed

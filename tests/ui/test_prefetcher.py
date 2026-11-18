"""Canvas image loading: the foreground image must render even when its decode
was started by a prefetch or an earlier visit (regression: canvas stuck on the
previous image, plan 1.3)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from profannotate.utils.image import load_image_rgb

pytestmark = pytest.mark.gui


@pytest.fixture
def canvas(qtbot):
    from profannotate.ui.widgets.canvas import AnnotationCanvas

    c = AnnotationCanvas()
    qtbot.addWidget(c)
    return c


@pytest.fixture
def images(make_dataset):
    root = make_dataset(train=3)
    paths = sorted((root / "images" / "train").glob("*.jpg"))
    return [
        SimpleNamespace(
            image_path=str(p), label_path=str(root / "labels" / "train" / f"{p.stem}.txt")
        )
        for p in paths
    ]


def _deliver(canvas, task) -> None:
    """Complete a recorded decode task the way the worker signal would."""
    canvas._on_load_done(task._gen, task._path, load_image_rgb(task._path))


def test_foreground_renders_when_prefetch_already_in_flight(canvas, images, stalled_canvas_loads):
    pool = stalled_canvas_loads(canvas)
    a = images[0]
    # A prefetch (generation 0) for A is already queued...
    canvas._inflight.add(a.image_path)
    canvas.load_entry(a, num_keypoints=0)
    assert pool.tasks == [], "no duplicate decode for an in-flight path"
    # ...and its completion must paint A, although it carries generation 0.
    canvas._on_load_done(0, a.image_path, load_image_rgb(a.image_path))
    assert canvas.image_path == a.image_path


def test_a_b_a_renders_a(canvas, images, stalled_canvas_loads):
    pool = stalled_canvas_loads(canvas)
    a, b = images[0], images[1]
    canvas.load_entry(a, num_keypoints=0)
    canvas.load_entry(b, num_keypoints=0)
    canvas.load_entry(a, num_keypoints=0)  # A still in flight: no new task
    task_a, task_b = pool.tasks
    _deliver(canvas, task_b)
    assert canvas.image_path is None, "B is no longer wanted and must not paint"
    _deliver(canvas, task_a)  # generation 1, foreground is generation 3
    assert canvas.image_path == a.image_path


def test_stale_result_does_not_replace_newer_image(canvas, images, stalled_canvas_loads):
    pool = stalled_canvas_loads(canvas)
    a, b = images[0], images[1]
    canvas.load_entry(a, num_keypoints=0)
    canvas.load_entry(b, num_keypoints=0)
    task_a, task_b = pool.tasks
    _deliver(canvas, task_b)
    assert canvas.image_path == b.image_path
    _deliver(canvas, task_a)
    assert canvas.image_path == b.image_path
    assert a.image_path in canvas._rgb_cache, "late result is still cached"


def test_duplicate_completion_does_not_reset_edits(canvas, images, stalled_canvas_loads):
    from profannotate.core.annotation.models import Annotation, BBox

    pool = stalled_canvas_loads(canvas)
    a = images[0]
    canvas.load_entry(a, num_keypoints=0)
    (task,) = pool.tasks
    _deliver(canvas, task)
    canvas._annotations.add_instance(Annotation(0, bbox=BBox(0.5, 0.5, 0.2, 0.2)))
    canvas._mark_dirty()
    _deliver(canvas, task)  # e.g. a prefetch of the same path landing late
    assert canvas.is_dirty()
    assert len(canvas._annotations.instances) == 1


def test_failed_foreground_load_is_reported(canvas, images, stalled_canvas_loads, monkeypatch):
    pool = stalled_canvas_loads(canvas)
    failed = []
    monkeypatch.setattr(canvas, "_on_image_failed", lambda: failed.append(True))
    a = images[0]
    canvas._inflight.add(a.image_path)  # in flight as a prefetch
    canvas.load_entry(a, num_keypoints=0)
    canvas._on_load_done(0, a.image_path, None)
    assert failed == [True]
    assert pool.tasks == []


def test_unsaved_override_is_shown_dirty(canvas, images, stalled_canvas_loads):
    from profannotate.core.annotation.models import Annotation, BBox, ImageAnnotations

    pool = stalled_canvas_loads(canvas)
    a = images[0]
    edits = ImageAnnotations(
        a.image_path, a.label_path, [Annotation(0, bbox=BBox(0.5, 0.5, 0.3, 0.3))]
    )
    canvas.load_entry(a, num_keypoints=0, unsaved=edits)
    _deliver(canvas, pool.tasks[0])
    assert canvas._annotations is edits
    assert canvas.is_dirty()

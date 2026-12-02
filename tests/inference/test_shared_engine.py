"""The warm shared engine, the bulk pipeline and the auto-annotation workers
(plan 4.2), on a tiny dummy model selected through the settings."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from profannotate.core.annotation.models import Modality
from profannotate.core.inference import engine as eng_mod
from profannotate.core.inference.engine import (
    InferenceEngine,
    release_shared_engine,
    shared_engine,
    shared_engine_loaded,
)
from profannotate.utils import settings

ALL = {Modality.BBOX, Modality.KEYPOINTS, Modality.SEGMENTATION}


@pytest.fixture
def chosen_model(isolated_settings, dummy_model):
    path = dummy_model("chosen.onnx")
    settings.set("model/path", str(path))
    return path


@pytest.fixture
def load_count(monkeypatch):
    calls: list[Path] = []
    real = InferenceEngine.load

    def counting(self):
        if not self.is_loaded:
            calls.append(self.model_path)
        real(self)

    monkeypatch.setattr(InferenceEngine, "load", counting)
    return calls


class _Entry:
    def __init__(self, path) -> None:
        self.image_path = str(path)


class _Worker:
    def __init__(self, stop_after: int | None = None) -> None:
        self.stop_after = stop_after
        self.images: list[str] = []

    @property
    def stopped(self) -> bool:
        return self.stop_after is not None and len(self.images) >= self.stop_after

    def report(self, payload) -> None:
        if payload[0] == "image":
            self.images.append(payload[1])


# ── shared engine ──


def test_session_is_reused_between_calls(chosen_model, load_count) -> None:
    with shared_engine() as first:
        assert first.model_path == chosen_model
    assert shared_engine_loaded(), "kept warm after the call"
    with shared_engine() as second:
        assert second is first
    assert load_count == [chosen_model]


def test_keep_zero_unloads_after_each_call(chosen_model, load_count) -> None:
    settings.set("performance/keep_model_minutes", 0)
    with shared_engine():
        pass
    assert not shared_engine_loaded()
    with shared_engine():
        pass
    assert len(load_count) == 2


def test_another_model_in_the_settings_reloads(chosen_model, dummy_model, load_count) -> None:
    with shared_engine():
        pass
    other = dummy_model("other.onnx", k=133)
    settings.set("model/path", str(other))
    with shared_engine() as engine:
        assert engine.model_path == other
    assert load_count == [chosen_model, other]


def test_another_thread_count_reloads(chosen_model, load_count) -> None:
    with shared_engine():
        pass
    settings.set("performance/inference_threads", 1)
    with shared_engine():
        pass
    assert len(load_count) == 2


def test_a_failure_unloads_the_session(chosen_model) -> None:
    with pytest.raises(ValueError):
        with shared_engine():
            raise ValueError("inference blew up")
    assert not shared_engine_loaded()


def test_a_refused_model_leaves_nothing_loaded(isolated_settings, dummy_model) -> None:
    settings.set("model/path", str(dummy_model("bad.onnx", k=7)))
    with pytest.raises(eng_mod.ModelContractError):
        with shared_engine():
            pass
    assert not shared_engine_loaded()


def test_idle_session_is_unloaded(chosen_model, monkeypatch) -> None:
    monkeypatch.setattr(eng_mod, "_keep_seconds", lambda: 0.05)
    with shared_engine():
        pass
    assert shared_engine_loaded()
    deadline = time.monotonic() + 3
    while shared_engine_loaded() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not shared_engine_loaded()


def test_a_new_call_cancels_the_idle_unload(chosen_model, monkeypatch) -> None:
    monkeypatch.setattr(eng_mod, "_keep_seconds", lambda: 0.2)
    with shared_engine() as first:
        pass
    time.sleep(0.1)
    with shared_engine() as second:
        time.sleep(0.25)  # the first timer would have fired by now
        assert second is first and second.is_loaded
    release_shared_engine()


def test_callers_take_turns(chosen_model) -> None:
    inside: list[int] = []
    overlap = threading.Event()

    def use() -> None:
        with shared_engine():
            inside.append(1)
            if len(inside) > 1:
                overlap.set()
            time.sleep(0.05)
            inside.pop()

    threads = [threading.Thread(target=use) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not overlap.is_set()


def test_settings_thread_count_reaches_the_session(chosen_model) -> None:
    settings.set("performance/inference_threads", 1)
    assert eng_mod.make_engine()._num_threads == 1
    settings.set("performance/inference_threads", 0)
    assert eng_mod.make_engine()._num_threads is None  # onnxruntime's default


# ── pipeline ──


def test_pipeline_keeps_order_and_matches_sequential(chosen_model, sample_dataset) -> None:
    from profannotate.core.inference.pipeline import annotate_images
    from profannotate.core.inference.postprocess import postprocess
    from profannotate.utils.image import load_image_rgb

    paths = sorted((sample_dataset / "images").rglob("*.jpg"))
    broken = sample_dataset / "images" / "train" / "zz_broken.jpg"
    broken.write_bytes(b"not a jpeg")
    paths.insert(3, broken)
    with shared_engine() as engine:
        piped = list(annotate_images(engine, paths))
        expected = []
        for p in paths:
            rgb = load_image_rgb(p, max_side=1280)
            expected.append(
                None if rgb is None else postprocess(engine.run(rgb), rgb.shape[1], rgb.shape[0])
            )
    assert [p for p, _ in piped] == paths
    assert piped[3][1] is None
    for (_, got), want in zip(piped, expected):
        if want is None:
            assert got is None
        else:
            assert [(a.bbox, a.keypoints, a.mask) for a in got] == [
                (a.bbox, a.keypoints, a.mask) for a in want
            ]


def test_pipeline_can_stop_early(chosen_model, sample_dataset) -> None:
    from profannotate.core.inference.pipeline import annotate_images

    paths = sorted((sample_dataset / "images").rglob("*.jpg"))
    before = {t.name for t in threading.enumerate()}
    with shared_engine() as engine:
        gen = annotate_images(engine, paths)
        next(gen)
        gen.close()
    leftover = [
        t.name
        for t in threading.enumerate()
        if t.name.startswith("profannotate-annotate") and t.name not in before
    ]
    assert leftover == []


# ── workers ──


def test_annotate_one_loads_the_model_once(chosen_model, load_count, sample_dataset) -> None:
    from profannotate.ui.controllers.inference_controller import annotate_one

    images = sorted((sample_dataset / "images" / "train").glob("*.jpg"))
    first = annotate_one(_Entry(images[0]), ALL, None)
    second = annotate_one(_Entry(images[1]), ALL, None)
    assert len(load_count) == 1
    assert len(first) == 1 and first[0].mask is not None and len(first[0].keypoints) == 19
    assert len(second) == 1


def test_annotate_one_without_segmentation_has_no_masks(chosen_model, sample_dataset) -> None:
    from profannotate.ui.controllers.inference_controller import annotate_one

    image = next((sample_dataset / "images" / "train").glob("*.jpg"))
    anns = annotate_one(_Entry(image), {Modality.BBOX, Modality.KEYPOINTS}, None)
    assert anns and all(a.mask is None for a in anns)


def test_annotate_dataset_labels_every_image(chosen_model, load_count, sample_dataset) -> None:
    from profannotate.ui.controllers.inference_controller import annotate_dataset

    for label in (sample_dataset / "labels").rglob("*.txt"):
        label.unlink()
    worker = _Worker()
    annotate_dataset(worker, sample_dataset, ALL, None)
    images = sorted((sample_dataset / "images").rglob("*.jpg"))
    assert sorted(worker.images) == sorted(p.name for p in images)
    for img in images:
        split = img.parent.name
        lines = (sample_dataset / "labels" / split / f"{img.stem}.txt").read_text().splitlines()
        assert len(lines) == 1
    assert len(load_count) == 1
    assert (sample_dataset / "data.yaml").exists()


def test_annotate_dataset_stops_when_asked(chosen_model, sample_dataset) -> None:
    from profannotate.ui.controllers.inference_controller import annotate_dataset

    worker = _Worker(stop_after=2)
    annotate_dataset(worker, sample_dataset, ALL, None)
    assert len(worker.images) == 2


def test_annotate_dataset_failure_unloads(chosen_model, sample_dataset, monkeypatch) -> None:
    from profannotate.ui.controllers.inference_controller import annotate_dataset

    def boom(self, blob):
        raise RuntimeError("inference failed")

    monkeypatch.setattr(InferenceEngine, "run_blob", boom)
    with pytest.raises(RuntimeError, match="inference failed"):
        annotate_dataset(_Worker(), sample_dataset, ALL, None)
    assert not shared_engine_loaded()


def test_preprocess_is_contiguous_and_matches_the_old_formula() -> None:
    rgb = (np.arange(300 * 200 * 3) % 256).astype(np.uint8).reshape(200, 300, 3)
    blob = eng_mod._preprocess(rgb)
    assert blob.flags["C_CONTIGUOUS"] and blob.shape == (1, 3, 640, 640)
    import cv2

    resized = cv2.resize(rgb, (640, 426), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[107 : 107 + 426] = resized
    old = np.expand_dims(np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1)), 0)
    np.testing.assert_array_equal(blob, old)


def test_bench_tool_runs_end_to_end(
    bench_tool, dummy_model, sample_dataset, monkeypatch, tmp_path
) -> None:
    """tools/bench_inference.py on the dummy model, so it cannot rot."""
    import os

    # The tool points these at a throwaway HOME: restore them afterwards.
    for var in (
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "XDG_DATA_HOME",
        "APPDATA",
        "LOCALAPPDATA",
    ):
        monkeypatch.setenv(var, os.environ.get(var, str(tmp_path)))
    monkeypatch.delenv("PROFANNOTATE_THREADS", raising=False)
    model = dummy_model("bench.onnx")
    out = tmp_path / "bench.json"
    rc = bench_tool.main(
        [
            "--images",
            str(sample_dataset / "images"),
            "--limit",
            "3",
            "--threads",
            "1",
            "--repeat",
            "2",
            "--model",
            str(model),
            "--json",
            str(out),
        ]
    )
    assert rc == 0
    import json

    result = json.loads(out.read_text())
    for key in ("load_ms", "single_next_ms", "run_ms", "bulk_img_per_s", "post_40p_ms"):
        assert key in result
    assert result["bulk_images"] == 3
    assert result["model"] == "bench.onnx" and result["load_ms"] < 2000
    settings._forget_store()

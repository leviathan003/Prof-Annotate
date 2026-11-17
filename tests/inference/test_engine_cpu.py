"""CPU-only inference engine (plan step 1.2)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from profannotate.config import constants
from profannotate.core.inference import engine as engine_mod
from profannotate.core.inference.engine import InferenceEngine, resolve_num_threads


def test_providers_are_cpu_only() -> None:
    assert tuple(constants.ONNX_PROVIDERS) == ("CPUExecutionProvider",)
    assert not hasattr(constants, "ONNX_PROVIDERS_PRIORITY")


def test_threads_default_is_auto(monkeypatch) -> None:
    monkeypatch.delenv("PROFANNOTATE_THREADS", raising=False)
    assert resolve_num_threads() == 0
    assert resolve_num_threads(0) == 0
    assert resolve_num_threads(-3) == 0


def test_threads_clamped_to_usable_cpus() -> None:
    try:
        usable = len(os.sched_getaffinity(0))
    except AttributeError:
        usable = os.cpu_count() or 1
    assert resolve_num_threads(1) == 1
    assert resolve_num_threads(10_000) == usable


def test_threads_env_override(monkeypatch) -> None:
    monkeypatch.setenv("PROFANNOTATE_THREADS", "1")
    assert resolve_num_threads() == 1
    monkeypatch.setenv("PROFANNOTATE_THREADS", "not-a-number")
    assert resolve_num_threads() == 0  # invalid -> default (auto)


def test_explicit_argument_beats_env(monkeypatch) -> None:
    monkeypatch.setenv("PROFANNOTATE_THREADS", "1")
    assert resolve_num_threads(2) == min(2, os.cpu_count() or 1)


def test_session_options() -> None:
    opts = engine_mod._make_session_opts(1)
    assert opts.intra_op_num_threads == 1
    assert opts.inter_op_num_threads == 1
    assert opts.enable_cpu_mem_arena is False


def test_missing_model_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        InferenceEngine(tmp_path / "nope.onnx").load()


def test_corrupt_model_raises_runtime_error(tmp_path) -> None:
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"not an onnx model")
    with pytest.raises(RuntimeError, match="Failed to load model"):
        InferenceEngine(bad).load()


@pytest.mark.slow
@pytest.mark.skipif(not constants.ONNX_MODEL_PATH.exists(), reason="bundled model not present")
def test_bundled_model_loads_and_runs_on_cpu(restore_active_schema) -> None:
    eng = InferenceEngine(num_threads=2)
    eng.load()
    try:
        assert eng.active_provider == "CPUExecutionProvider"
        out = eng.run(np.zeros((64, 48, 3), dtype=np.uint8))
        assert out["input_shape"] == (1, 3, 640, 640)
        assert len(out["raw"]) == 2  # combined + proto heads
    finally:
        eng.unload()
    assert not eng.is_loaded

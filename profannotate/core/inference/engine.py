"""
profannotate/core/inference/engine.py
ONNX Runtime wrapper (CPU execution provider only).
Load/unload lifecycle. Never called from UI thread.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from profannotate.config.constants import (
    INFERENCE_THREADS,
    MODEL_INPUT_SIZE,
    ONNX_MODEL_PATH,
    ONNX_PROVIDERS,
)

logger = logging.getLogger(__name__)

os.environ.setdefault("ORT_LOGGING_LEVEL", "3")
os.environ.setdefault("ORT_DISABLE_ALL_LOGS", "1")


@contextlib.contextmanager
def _suppress_stderr():
    """Redirect C-level stderr to /dev/null for noisy native library output."""
    import sys

    devnull = open(os.devnull, "w")
    old_stderr = sys.stderr
    old_stderr_fd = os.dup(2)
    try:
        sys.stderr = devnull
        os.dup2(devnull.fileno(), 2)
        yield
    finally:
        os.dup2(old_stderr_fd, 2)
        os.close(old_stderr_fd)
        sys.stderr = old_stderr
        devnull.close()


def resolve_num_threads(requested: int | None = None) -> int:
    """Intra-op thread count to hand to onnxruntime.

    0 means "let onnxruntime decide" (it uses the physical core count). A
    positive request is clamped to the CPUs this process may actually run on,
    so a container/cgroup-limited or taskset-pinned process doesn't oversubscribe.
    The PROFANNOTATE_THREADS environment variable overrides the default.
    """
    if requested is None:
        env = os.environ.get("PROFANNOTATE_THREADS", "").strip()
        try:
            requested = int(env) if env else INFERENCE_THREADS
        except ValueError:
            logger.warning("Ignoring invalid PROFANNOTATE_THREADS=%r", env)
            requested = INFERENCE_THREADS
    if requested <= 0:
        return 0
    try:
        usable = len(os.sched_getaffinity(0))  # Linux: honours affinity / cgroups
    except (AttributeError, OSError):
        usable = os.cpu_count() or 1
    return max(1, min(requested, usable))


def _make_session_opts(num_threads: int | None = None):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_cpu_mem_arena = False
    opts.intra_op_num_threads = resolve_num_threads(num_threads)
    opts.inter_op_num_threads = 1  # single model, sequential graph: no inter-op parallelism
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.log_severity_level = 3
    return opts


class InferenceEngine:
    def __init__(
        self, model_path: str | Path = ONNX_MODEL_PATH, num_threads: int | None = None
    ) -> None:
        self._model_path = Path(model_path)
        self._num_threads = num_threads
        self._session = None
        self._input_name: Optional[str] = None
        self._active_provider: Optional[str] = None
        self._nc = 1
        self._nm = 32

    def load(self) -> None:
        if self._session is not None:
            return
        if not self._model_path.exists():
            raise FileNotFoundError(f"Model not found: {self._model_path}")

        import onnxruntime as ort

        opts = _make_session_opts(self._num_threads)
        try:
            with _suppress_stderr():
                session = ort.InferenceSession(
                    str(self._model_path),
                    sess_options=opts,
                    providers=list(ONNX_PROVIDERS),
                )
        except Exception as exc:
            raise RuntimeError(f"Failed to load model {self._model_path.name}: {exc}") from exc

        self._session = session
        self._input_name = session.get_inputs()[0].name
        self._active_provider = session.get_providers()[0]
        logger.info(
            "Model loaded: %s | provider: %s | intra-op threads: %s",
            self._model_path.name,
            self._active_provider,
            opts.intra_op_num_threads or "auto",
        )
        self._activate_schema_from_model(session)
        self._read_head_layout(session)

    def _read_head_layout(self, session) -> None:
        """Cache nc/nm from model metadata so postprocess decodes the right
        columns for non-bundled models (defaults match the bundled model)."""
        try:
            md = session.get_modelmeta().custom_metadata_map or {}
            self._nc = int(md.get("nc", 1))
            self._nm = int(md.get("nm", 32))
        except Exception:
            self._nc, self._nm = 1, 32

    @staticmethod
    def _activate_schema_from_model(session) -> None:
        """Select the active keypoint schema from the model itself.

        Prefers the ONNX `kpt_shape` custom-metadata (the model is
        self-describing); falls back to the combined-head output width
        (4 + nc + nm + 3*K). No-op if no registered schema matches K.
        """
        import json

        from profannotate.config import skeleton

        try:
            md = session.get_modelmeta().custom_metadata_map or {}
        except Exception:
            md = {}

        k = None
        try:
            if "kpt_shape" in md:
                k = int(json.loads(md["kpt_shape"])[0])
        except Exception:
            k = None

        if k is None:
            # Fall back: infer from the combined-head channel width.
            try:
                nc = int(md.get("nc", 1))
                nm = int(md.get("nm", 32))
                for o in session.get_outputs():
                    shp = o.shape
                    if len(shp) == 3 and isinstance(shp[1], int):
                        k = (shp[1] - (4 + nc + nm)) // 3
                        break
            except Exception:
                k = None

        if not k:
            return
        schema = skeleton.schema_for_kpt_count(k)
        if schema is None:
            logger.warning(
                "No keypoint schema registered for K=%d; keeping %s",
                k,
                skeleton.get_active_schema().name,
            )
            return
        skeleton.set_active_schema(schema.name)
        logger.info("Active keypoint schema: %s (K=%d)", schema.name, k)

    def unload(self) -> None:
        self._session = None
        self._input_name = None
        self._active_provider = None
        import gc

        gc.collect()
        if sys.platform.startswith("linux"):
            # Hand freed arena pages back to the OS (glibc only; no-op elsewhere).
            try:
                import ctypes

                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
        logger.info("Model unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def active_provider(self) -> Optional[str]:
        return self._active_provider

    def run(self, image_rgb: np.ndarray) -> dict:
        if not self.is_loaded:
            raise RuntimeError("Call load() before run().")
        blob = _preprocess(image_rgb)
        outputs = self._session.run(None, {self._input_name: blob})
        return {"raw": outputs, "input_shape": blob.shape, "nc": self._nc, "nm": self._nm}


def model_path_setting() -> Path:
    """The model the settings select ("" = the bundled one)."""
    from profannotate.utils import settings

    chosen = settings.get("model/path")
    return Path(chosen) if chosen else ONNX_MODEL_PATH


def make_engine() -> InferenceEngine:
    """An engine for the model and thread count chosen in the settings.
    PROFANNOTATE_THREADS, when set, still wins over the thread setting."""
    from profannotate.utils import settings

    threads = settings.get("performance/inference_threads")
    if os.environ.get("PROFANNOTATE_THREADS", "").strip() or threads <= 0:
        threads = None  # resolve_num_threads reads the env var / default
    return InferenceEngine(model_path_setting(), num_threads=threads)


def model_info(path: str | Path) -> dict:
    """What the Settings dialog shows about a model file: size, input shape,
    keypoint count, classes and nm from its metadata. Loads the session (a
    second or so for the bundled model), so call it off the GUI thread."""
    import json

    import onnxruntime as ort

    path = Path(path)
    info: dict = {"path": str(path), "size_mb": round(path.stat().st_size / 2**20, 1)}
    opts = _make_session_opts(1)
    with _suppress_stderr():
        session = ort.InferenceSession(str(path), sess_options=opts, providers=list(ONNX_PROVIDERS))
    try:
        md = session.get_modelmeta().custom_metadata_map or {}
        inp = session.get_inputs()[0]
        info["input"] = "x".join(str(d) for d in inp.shape)
        info["outputs"] = [o.name for o in session.get_outputs()]
        for key in ("kpt_shape", "nc", "nm", "task", "names", "description", "version"):
            if key in md:
                info[key] = md[key]
        try:
            info["keypoints"] = int(json.loads(md["kpt_shape"])[0]) if "kpt_shape" in md else None
        except (ValueError, TypeError, IndexError):
            info["keypoints"] = None
    finally:
        del session
    return info


def _preprocess(image_rgb: np.ndarray) -> np.ndarray:
    import cv2

    tw, th = MODEL_INPUT_SIZE
    h, w = image_rgb.shape[:2]
    scale = min(tw / w, th / h)
    # max(1, …): extreme-aspect images (e.g. 10000×1) round a side to 0,
    # which makes cv2.resize raise and aborts the whole auto-annotate batch.
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    px, py = (tw - nw) // 2, (th - nh) // 2
    canvas[py : py + nh, px : px + nw] = resized
    blob = canvas.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))
    return np.expand_dims(blob, 0)

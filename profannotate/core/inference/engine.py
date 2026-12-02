"""
profannotate/core/inference/engine.py
ONNX Runtime wrapper (CPU execution provider only). Never called from the
UI thread.

- `InferenceEngine`: load / run / unload one model. Loading checks the model
  against the contract in docs/MODEL_CONTRACT.md (`validate_contract`).
- `shared_engine()`: the engine auto-annotation uses. It stays loaded
  between calls, so the second Ctrl+Shift+A pays no load, and is unloaded
  after `performance/keep_model_minutes` idle, when the settings pick another
  model or thread count, and when a run fails.
- `model_info`: what the Settings dialog shows about a model file.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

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

CONTRACT_HEADLINE = "This model does not meet Prof Annotate's model contract"


@contextlib.contextmanager
def _suppress_stderr():
    """Redirect C-level stderr to /dev/null for noisy native library output."""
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
    # Off on purpose (41279e5): the arena kept freed activations resident.
    opts.enable_cpu_mem_arena = False
    opts.intra_op_num_threads = resolve_num_threads(num_threads)
    opts.inter_op_num_threads = 1  # single model, sequential graph: no inter-op parallelism
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.log_severity_level = 3
    return opts


# ── Model contract ───────────────────────────────────────────────────────────


class ModelContractError(RuntimeError):
    """The model can be loaded but not used: `problems` says why."""

    def __init__(self, model: Path, problems: list[str]) -> None:
        self.model = Path(model)
        self.problems = list(problems)
        lines = "\n".join(f"  • {p}" for p in self.problems)
        super().__init__(f"{CONTRACT_HEADLINE} ({self.model.name}):\n{lines}")


@dataclass(frozen=True)
class ModelLayout:
    """What postprocess needs to know about a model that passed the contract."""

    input_name: str
    combined_name: str
    proto_name: str
    keypoints: int
    nc: int
    nm: int
    schema: str


def _meta_int(md: dict, key: str, problems: list[str]) -> Optional[int]:
    if key not in md:
        problems.append(f"metadata '{key}' is missing")
        return None
    try:
        value = int(str(md[key]).strip())
    except ValueError:
        problems.append(f"metadata '{key}' is not a whole number: {md[key]!r}")
        return None
    return value


def validate_contract(session, model: str | Path = "model") -> ModelLayout:
    """Check a loaded session against docs/MODEL_CONTRACT.md. Raises
    ModelContractError listing every problem found."""
    from profannotate.config import skeleton

    problems: list[str] = []
    try:
        md = dict(session.get_modelmeta().custom_metadata_map or {})
    except Exception:
        md = {}

    # Input: one float tensor [batch, 3, H, W]; a fixed H/W must be the
    # letterbox size preprocess produces.
    inputs = session.get_inputs()
    input_name = inputs[0].name if inputs else ""
    if len(inputs) != 1:
        problems.append(f"expected 1 input, found {len(inputs)}")
    elif inputs[0].type != "tensor(float)":
        problems.append(f"input '{input_name}' must be float32, not {inputs[0].type}")
    if inputs:
        shape = list(inputs[0].shape)
        if len(shape) != 4:
            problems.append(f"input '{input_name}' must be [batch, 3, height, width], not {shape}")
        else:
            if isinstance(shape[1], int) and shape[1] != 3:
                problems.append(f"input '{input_name}' must have 3 channels, not {shape[1]}")
            tw, th = MODEL_INPUT_SIZE
            fixed = isinstance(shape[2], int) and isinstance(shape[3], int)
            if fixed and (shape[2], shape[3]) != (th, tw):
                problems.append(
                    f"input '{input_name}' is fixed at {shape[2]}x{shape[3]}; "
                    f"it must be {th}x{tw} or dynamic"
                )

    # Metadata.
    nc = _meta_int(md, "nc", problems)
    nm = _meta_int(md, "nm", problems)
    k = None
    if "kpt_shape" not in md:
        problems.append("metadata 'kpt_shape' is missing (expected e.g. [133, 3])")
    else:
        try:
            kpt_shape = json.loads(md["kpt_shape"])
            k, dims = int(kpt_shape[0]), int(kpt_shape[1])
            if dims != 3:
                problems.append(f"kpt_shape must be [K, 3] (x, y, confidence), not {kpt_shape}")
        except (ValueError, TypeError, IndexError, KeyError):
            problems.append(f"metadata 'kpt_shape' is not a [K, 3] list: {md['kpt_shape']!r}")
            k = None
    if nc is not None and nc < 1:
        problems.append(f"nc must be at least 1, not {nc}")
    if nm is not None and nm < 1:
        problems.append(f"nm must be at least 1, not {nm}")
    if k is not None and k < 1:
        problems.append(f"the keypoint count K must be at least 1, not {k}")
    schema = skeleton.schema_for_kpt_count(k) if k and k > 0 else None
    if k and k > 0 and schema is None:
        known = ", ".join(f"{s.name} (K={s.count})" for s in skeleton.SCHEMAS.values())
        problems.append(f"no keypoint schema is registered for K={k}; known: {known}")

    # Outputs: `combined` [batch, 4 + nc + nm + 3K, anchors] and
    # `proto` [batch, nm, mh, mw], by name, else by rank.
    outputs = {o.name: o for o in session.get_outputs()}
    combined = outputs.get("combined") or next(
        (o for o in outputs.values() if len(o.shape) == 3), None
    )
    proto = outputs.get("proto") or next((o for o in outputs.values() if len(o.shape) == 4), None)
    if combined is None:
        problems.append("output 'combined' [batch, 4+nc+nm+3K, anchors] is missing")
    elif len(combined.shape) != 3:
        problems.append(f"output '{combined.name}' must have rank 3, not {list(combined.shape)}")
    if proto is None:
        problems.append("output 'proto' [batch, nm, mh, mw] is missing")
    elif len(proto.shape) != 4:
        problems.append(f"output '{proto.name}' must have rank 4, not {list(proto.shape)}")
    if None not in (nc, nm, k) and combined is not None and len(combined.shape) == 3:
        width = combined.shape[1]
        expected = 4 + nc + nm + 3 * k
        if isinstance(width, int) and width != expected:
            problems.append(
                f"output '{combined.name}' has {width} channels; nc={nc}, nm={nm} and "
                f"K={k} need 4 + nc + nm + 3K = {expected}"
            )
    if nm is not None and proto is not None and len(proto.shape) == 4:
        if isinstance(proto.shape[1], int) and proto.shape[1] != nm:
            problems.append(f"output '{proto.name}' has {proto.shape[1]} prototypes; nm is {nm}")

    if problems:
        raise ModelContractError(Path(model), problems)
    return ModelLayout(
        input_name=input_name,
        combined_name=combined.name,
        proto_name=proto.name,
        keypoints=k,
        nc=nc,
        nm=nm,
        schema=schema.name,
    )


# ── Engine ───────────────────────────────────────────────────────────────────


class InferenceEngine:
    def __init__(
        self, model_path: str | Path = ONNX_MODEL_PATH, num_threads: int | None = None
    ) -> None:
        self._model_path = Path(model_path)
        self._num_threads = num_threads
        self._session = None
        self._input_name: Optional[str] = None
        self._active_provider: Optional[str] = None
        self._layout: Optional[ModelLayout] = None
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

        layout = validate_contract(session, self._model_path)  # raises: session dropped
        self._session = session
        self._layout = layout
        self._input_name = layout.input_name
        self._nc, self._nm = layout.nc, layout.nm
        self._active_provider = session.get_providers()[0]
        logger.info(
            "Model loaded: %s | provider: %s | intra-op threads: %s",
            self._model_path.name,
            self._active_provider,
            opts.intra_op_num_threads or "auto",
        )
        self._activate_schema(layout)

    @staticmethod
    def _activate_schema(layout: ModelLayout) -> None:
        """The model is self-describing: its K selects the keypoint schema."""
        from profannotate.config import skeleton

        skeleton.set_active_schema(layout.schema)
        logger.info("Active keypoint schema: %s (K=%d)", layout.schema, layout.keypoints)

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

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def layout(self) -> Optional[ModelLayout]:
        return self._layout

    @staticmethod
    def preprocess(image_rgb: np.ndarray) -> np.ndarray:
        return _preprocess(image_rgb)

    def run_blob(self, blob: np.ndarray) -> dict:
        """Inference on a preprocessed [1, 3, H, W] blob."""
        if not self.is_loaded:
            raise RuntimeError("Call load() before run().")
        outputs = self._session.run(None, {self._input_name: blob})
        return {
            "raw": outputs,
            "input_shape": blob.shape,
            "nc": self._nc,
            "nm": self._nm,
            "kpts": self._layout.keypoints if self._layout else None,
        }

    def run(self, image_rgb: np.ndarray) -> dict:
        if not self.is_loaded:
            raise RuntimeError("Call load() before run().")
        return self.run_blob(_preprocess(image_rgb))


def model_path_setting() -> Path:
    """The model the settings select ("" = the bundled default)."""
    from profannotate.core.inference.model_catalog import resolve
    from profannotate.utils import settings

    return resolve(settings.get("model/path"))


def _threads_setting() -> int | None:
    """The thread count for a new engine; None lets resolve_num_threads read
    PROFANNOTATE_THREADS (which wins over the setting) or the default."""
    from profannotate.utils import settings

    threads = settings.get("performance/inference_threads")
    if os.environ.get("PROFANNOTATE_THREADS", "").strip() or threads <= 0:
        return None
    return threads


def make_engine() -> InferenceEngine:
    """An engine for the model and thread count chosen in the settings.
    PROFANNOTATE_THREADS, when set, still wins over the thread setting."""
    return InferenceEngine(model_path_setting(), num_threads=_threads_setting())


# ── The shared, warm engine ──────────────────────────────────────────────────

_shared_lock = threading.RLock()
_shared: Optional[InferenceEngine] = None
_shared_key: Optional[tuple[str, int]] = None
_idle_timer: Optional[threading.Timer] = None


def _engine_key() -> tuple[str, int]:
    return (str(model_path_setting()), resolve_num_threads(_threads_setting()))


def _keep_seconds() -> float:
    from profannotate.utils import settings

    return max(0.0, float(settings.get("performance/keep_model_minutes")) * 60.0)


def _cancel_idle_timer() -> None:
    global _idle_timer
    if _idle_timer is not None:
        _idle_timer.cancel()
        _idle_timer = None


def _drop_shared() -> None:
    global _shared, _shared_key
    _cancel_idle_timer()
    if _shared is not None:
        engine, _shared, _shared_key = _shared, None, None
        engine.unload()


def _idle_unload(timer: threading.Timer) -> None:
    # Non-blocking: a run in progress reschedules its own timer when done.
    if not _shared_lock.acquire(blocking=False):
        return
    try:
        if timer is _idle_timer:  # not superseded by a newer schedule
            logger.info("Unloading the idle model.")
            _drop_shared()
    finally:
        _shared_lock.release()


def _schedule_idle_unload() -> None:
    global _idle_timer
    _cancel_idle_timer()
    seconds = _keep_seconds()
    if seconds <= 0:
        _drop_shared()
        return
    timer = threading.Timer(seconds, lambda: _idle_unload(timer))
    timer.daemon = True
    timer.name = "profannotate-model-idle"
    _idle_timer = timer
    timer.start()


@contextlib.contextmanager
def shared_engine() -> Iterator[InferenceEngine]:
    """The loaded engine for the current settings, held for the duration of
    the `with` block (callers take turns). A failure inside the block unloads
    it at once, so an error never leaves a session resident (41279e5)."""
    global _shared, _shared_key
    with _shared_lock:
        _cancel_idle_timer()
        key = _engine_key()
        if _shared is not None and _shared_key != key:
            _drop_shared()
        if _shared is None:
            engine = make_engine()
            engine.load()
            _shared, _shared_key = engine, key
        try:
            yield _shared
        except BaseException:
            _drop_shared()
            raise
        _schedule_idle_unload()


def release_shared_engine() -> None:
    """Unload the shared engine now (app exit, tests, benchmarks)."""
    with _shared_lock:
        _drop_shared()


def shared_engine_loaded() -> bool:
    return _shared is not None and _shared.is_loaded


# ── Model information (Settings) ─────────────────────────────────────────────


def model_info(path: str | Path) -> dict:
    """What the Settings dialog shows about a model file: size, input shape,
    keypoint count, classes and nm from its metadata, and whether it meets
    the model contract. Loads the session (a second or so for the bundled
    model), so call it off the GUI thread."""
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
        try:
            validate_contract(session, path)
            info["contract"] = []
        except ModelContractError as exc:
            info["contract"] = exc.problems
    finally:
        del session
    return info


def _preprocess(image_rgb: np.ndarray) -> np.ndarray:
    """Letterbox to MODEL_INPUT_SIZE (grey 114 padding), scale to [0, 1],
    as a contiguous float32 [1, 3, H, W] blob."""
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
    # Straight into NCHW (onnxruntime would copy a transposed view); the
    # float32 division matches `astype(float32) / 255.0` bit for bit.
    blob = np.empty((1, 3, th, tw), dtype=np.float32)
    np.divide(canvas.transpose(2, 0, 1), np.float32(255.0), out=blob[0], dtype=np.float32)
    return blob

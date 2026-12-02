"""
profannotate/selftest.py
`ProfAnnotate --self-test`: proves a packaged binary carries everything it
needs at run time (plan 4.3), without a display or a dataset.

It runs the bundled model once (onnxruntime on the CPU, the model contract,
the postprocess with cv2.dnn's NMS), decodes a JPEG and a PNG with Pillow,
and renders the stylesheet and every UI icon (QtSvg) on an offscreen Qt
platform. Each check prints one line; the exit status is 0 only when all
pass. The CI smoke tests of both binaries run it.
"""

from __future__ import annotations

import io
import os
import time
import traceback
from typing import Callable


def _onnxruntime() -> str:
    import onnxruntime as ort

    providers = ort.get_available_providers()
    if "CPUExecutionProvider" not in providers:
        raise RuntimeError(f"no CPU provider in {providers}")
    return f"onnxruntime {ort.__version__} ({ort.get_device()})"


def _nms() -> str:
    import cv2
    import numpy as np

    keep = cv2.dnn.NMSBoxes([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 10, 10]], [0.9, 0.8, 0.7], 0.25, 0.45)
    kept = sorted(np.array(keep).reshape(-1).tolist())
    if kept != [0, 2]:
        raise RuntimeError(f"NMSBoxes kept {kept}, expected [0, 2]")
    return f"cv2 {cv2.__version__} dnn.NMSBoxes"


def _model() -> str:
    import numpy as np

    from profannotate.core.inference.engine import make_engine
    from profannotate.core.inference.postprocess import postprocess

    engine = make_engine()
    t0 = time.perf_counter()
    engine.load()  # validates the model contract
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    out = engine.run(image)
    found = postprocess(out, 640, 480)
    ms = (time.perf_counter() - t0) * 1000
    layout = engine.layout
    engine.unload()
    return f"{engine.model_path.name}: K={layout.keypoints if layout else '?'}, {len(found)} found, {ms:.0f} ms"


def _images() -> str:
    from PIL import Image

    from profannotate.config.constants import ICONS_DIR

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 60, 200)).save(buf, "JPEG")
    buf.seek(0)
    with Image.open(buf) as jpeg:
        jpeg.load()
        size = jpeg.size
    with Image.open(ICONS_DIR / "profannotate-256.png") as png:
        png.load()
    return f"Pillow JPEG {size[0]}x{size[1]}, PNG {png.size[0]}x{png.size[1]}"


def _qt() -> str:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from profannotate.ui.theme import icons, render_stylesheet
    from profannotate.utils.desktop_integration import bundled_icon

    css = render_stylesheet(1.0)
    names = icons.available()
    bad = [n for n in names if icons.pixmap(n, "text", 32).isNull()]
    if not names or bad:
        raise RuntimeError(f"icons not rendered: {bad or 'none bundled'}")
    if bundled_icon().isNull():
        raise RuntimeError("app icon missing")
    del app
    return f"stylesheet {len(css)} chars, {len(names)} SVG icons, app icon"


CHECKS: tuple[tuple[str, Callable[[], str]], ...] = (
    ("onnxruntime", _onnxruntime),
    ("nms", _nms),
    ("model", _model),
    ("images", _images),
    ("qt", _qt),
)


def run() -> int:
    from profannotate.config.constants import APP_NAME, APP_VERSION

    print(f"{APP_NAME} {APP_VERSION} self-test")
    failed = 0
    for name, check in CHECKS:
        try:
            print(f"  ok    {name:<12} {check()}", flush=True)
        except Exception as exc:  # report every check, then fail
            failed += 1
            print(f"  FAIL  {name:<12} {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
    print("self-test passed" if not failed else f"self-test FAILED ({failed})")
    return 1 if failed else 0

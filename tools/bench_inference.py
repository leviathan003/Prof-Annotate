"""
tools/bench_inference.py

CPU auto-annotation benchmark (plan 4.2). Measures what the annotator waits
for, through the same functions the app calls:

  load       creating the ONNX Runtime session for the model
  single     Ctrl+Shift+A on one image (inference_controller.annotate_one):
             the first call, then the next ones (a warm session pays no load)
  steady     per image with a loaded session: decode, preprocess + inference,
             postprocess
  bulk       auto-annotating a whole dataset (inference_controller.
             annotate_dataset) on a scratch copy: images per second
  synthetic  postprocess alone on generated model outputs with 1/10/40 people
             (the committed stand-in images contain no people, so their
             outputs carry no detections)

    python tools/bench_inference.py                          # dataset/, 4 threads
    python tools/bench_inference.py --images /path/to/photos --threads 16
    python tools/bench_inference.py --bulk-cycles 3 --json results.json

App settings, caches and state go to a throwaway HOME, so the user's model
and thread settings never leak in. PROFANNOTATE_THREADS pins the thread count.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

REPO = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ── Synthetic model outputs ──────────────────────────────────────────────────


def _within(rng, low: float, high: float) -> float:
    """Uniform in [low, high]; the middle when the range is empty (an image
    so thin that a box cannot fit inside it)."""
    return float(rng.uniform(low, high)) if high > low else (low + high) / 2


def synthetic_output(
    n_people: int,
    orig_w: int = 1280,
    orig_h: int = 853,
    *,
    k: int = 133,
    nc: int = 1,
    nm: int = 32,
    per_person: int = 12,
    clutter: int = 8,
    anchors: int = 8400,
    seed: int = 0,
) -> dict:
    """An engine.run()-shaped result for an `orig_w`x`orig_h` image.

    Each person gets `per_person` overlapping candidate boxes (jittered,
    distinct scores, near-identical mask coefficients), so NMS has real work.
    `clutter` low-score boxes are scattered at random; every other anchor
    scores below the confidence threshold. Keypoint confidences include
    exact 0.0 and exact threshold values. Scores are all distinct, so the
    greedy and cv2 NMS orders agree without tie-breaking.
    """
    import cv2

    rng = np.random.default_rng(seed)
    in_w = in_h = 640
    scale = min(in_w / orig_w, in_h / orig_h)
    pad_x = (in_w - orig_w * scale) / 2
    pad_y = (in_h - orig_h * scale) / 2
    content = (pad_x, pad_y, in_w - pad_x, in_h - pad_y)

    width = 4 + nc + nm + 3 * k
    pred = np.zeros((anchors, width), dtype=np.float32)
    # Below-threshold background everywhere.
    pred[:, 0] = rng.uniform(content[0], content[2], anchors)
    pred[:, 1] = rng.uniform(content[1], content[3], anchors)
    pred[:, 2:4] = rng.uniform(4, 60, (anchors, 2))
    pred[:, 4 : 4 + nc] = rng.uniform(0.0, 0.2, (anchors, nc))

    n_cand = n_people * per_person + clutter
    if n_cand > anchors:
        raise ValueError("more candidates than anchors")
    slots = rng.choice(anchors, size=n_cand, replace=False)
    # Distinct scores in (0.25, 0.97): a permutation of evenly spaced values.
    scores = 0.26 + 0.70 * (rng.permutation(n_cand) / max(1, n_cand - 1))
    row = 0
    for _p in range(n_people):
        bw = rng.uniform(30, 220)
        bh = bw * rng.uniform(1.2, 2.8)
        cx = _within(rng, content[0] + bw / 4, content[2] - bw / 4)
        cy = _within(rng, content[1] + bh / 4, content[3] - bh / 4)
        coeff = np.concatenate([[rng.uniform(1.0, 3.0)], rng.normal(0, 0.6, nm - 1)])
        kx = rng.uniform(cx - bw / 2, cx + bw / 2, k)
        ky = rng.uniform(cy - bh / 2, cy + bh / 2, k)
        for _c in range(per_person):
            i = slots[row]
            j = rng.normal(0, 0.06, 4)
            pred[i, 0:4] = (cx + j[0] * bw, cy + j[1] * bh, bw * (1 + j[2]), bh * (1 + j[3]))
            pred[i, 4] = scores[row]
            if nc > 1:
                pred[i, 5 : 4 + nc] = rng.uniform(0, scores[row], nc - 1)
            pred[i, 4 + nc : 4 + nc + nm] = coeff + rng.normal(0, 0.05, nm)
            kc = rng.uniform(0.0, 1.0, k)
            kc[rng.random(k) < 0.15] = 0.0
            kc[rng.random(k) < 0.05] = 0.5  # KEYPOINT_VIS_THRESHOLD exactly
            off = 4 + nc + nm
            pred[i, off + 0 :: 3] = kx + rng.normal(0, 2, k)
            pred[i, off + 1 :: 3] = ky + rng.normal(0, 2, k)
            pred[i, off + 2 :: 3] = kc
            row += 1
    for _c in range(clutter):
        i = slots[row]
        pred[i, 0:4] = (
            rng.uniform(content[0], content[2]),
            rng.uniform(content[1], content[3]),
            rng.uniform(8, 120),
            rng.uniform(8, 200),
        )
        pred[i, 4] = scores[row]
        pred[i, 4 + nc : 4 + nc + nm] = rng.normal(0, 1.0, nm)
        row += 1

    # Smooth random prototype fields; channel 0 is a constant bias plane.
    low = rng.normal(0, 1, (nm, 12, 12)).astype(np.float32)
    proto = np.stack([cv2.resize(ch, (160, 160), interpolation=cv2.INTER_CUBIC) for ch in low])
    proto[0] = 1.0
    combined = np.ascontiguousarray(pred.T[None])  # (1, width, anchors), like the model
    return {
        "raw": [combined, proto[None].astype(np.float32)],
        "input_shape": (1, 3, in_h, in_w),
        "nc": nc,
        "nm": nm,
    }


# ── Helpers ──────────────────────────────────────────────────────────────────


def _isolate(threads: int) -> Path:
    """Throwaway settings/cache/state dirs; pinned thread count."""
    home = Path(tempfile.mkdtemp(prefix="profannotate-bench-inf-"))
    for var, sub in (
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_STATE_HOME", "state"),
        ("XDG_DATA_HOME", "share"),
        ("APPDATA", "appdata"),
        ("LOCALAPPDATA", "localappdata"),
    ):
        os.environ[var] = str(home / sub)
    if threads > 0:
        os.environ["PROFANNOTATE_THREADS"] = str(threads)
    else:
        os.environ.pop("PROFANNOTATE_THREADS", None)
    return home


def _images(folder: Path, limit: int) -> list[Path]:
    found = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    return found[:limit] if limit else found


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


class _Entry:
    def __init__(self, path: Path) -> None:
        self.image_path = str(path)


class _Worker:
    stopped = False

    def __init__(self) -> None:
        self.images = 0

    def report(self, payload) -> None:
        if payload[0] == "image":
            self.images += 1


def _all_modalities() -> set:
    from profannotate.core.annotation.models import Modality

    return {Modality.BBOX, Modality.KEYPOINTS, Modality.SEGMENTATION}


def _release_warm() -> None:
    """Drop a warm session if this version of the app keeps one."""
    from profannotate.core.inference import engine

    release = getattr(engine, "release_shared_engine", None)
    if release is not None:
        release()


# ── Measurements ─────────────────────────────────────────────────────────────


def bench_load(model: Path, repeat: int = 2) -> dict:
    from profannotate.core.inference.engine import InferenceEngine

    times = []
    for _ in range(repeat):
        eng = InferenceEngine(model)
        t = perf_counter()
        eng.load()
        times.append(perf_counter() - t)
        eng.unload()
    return {"load_ms": _ms(statistics.median(times))}


def bench_single(images: list[Path], repeat: int) -> dict:
    from profannotate.ui.controllers.inference_controller import annotate_one

    _release_warm()
    mods = _all_modalities()
    times = []
    for i in range(max(2, repeat)):
        path = images[i % len(images)]
        t = perf_counter()
        annotate_one(_Entry(path), mods, None)
        times.append(perf_counter() - t)
    _release_warm()
    return {"single_first_ms": _ms(times[0]), "single_next_ms": _ms(statistics.median(times[1:]))}


def bench_steady(model: Path, images: list[Path]) -> dict:
    from profannotate.core.inference.engine import InferenceEngine
    from profannotate.core.inference.postprocess import postprocess
    from profannotate.utils.image import load_image_rgb

    eng = InferenceEngine(model)
    eng.load()
    try:
        eng.run(np.zeros((64, 64, 3), dtype=np.uint8))  # warm-up
        dec, run, post, dets = [], [], [], 0
        for path in images:
            t0 = perf_counter()
            rgb = load_image_rgb(path, max_side=1280)
            t1 = perf_counter()
            out = eng.run(rgb)
            t2 = perf_counter()
            anns = postprocess(out, rgb.shape[1], rgb.shape[0])
            t3 = perf_counter()
            dec.append(t1 - t0)
            run.append(t2 - t1)
            post.append(t3 - t2)
            dets += len(anns)
    finally:
        eng.unload()
    return {
        "decode_ms": _ms(statistics.mean(dec)),
        "run_ms": _ms(statistics.mean(run)),
        "postprocess_ms": _ms(statistics.mean(post)),
        "detections": dets,
    }


def bench_bulk(images: list[Path], cycles: int) -> dict:
    from profannotate.ui.controllers.inference_controller import annotate_dataset

    _release_warm()
    root = Path(tempfile.mkdtemp(prefix="profannotate-bench-bulk-"))
    try:
        dest = root / "images" / "train"
        dest.mkdir(parents=True)
        n = 0
        for c in range(cycles):
            for path in images:
                (dest / f"c{c}_{n:05d}{path.suffix.lower()}").symlink_to(path.resolve())
                n += 1
        worker = _Worker()
        t = perf_counter()
        annotate_dataset(worker, root, _all_modalities(), None)
        wall = perf_counter() - t
    finally:
        shutil.rmtree(root, ignore_errors=True)
        _release_warm()
    return {
        "bulk_images": worker.images,
        "bulk_s": round(wall, 2),
        "bulk_img_per_s": round(worker.images / wall, 3),
        "bulk_ms_per_img": _ms(wall / max(1, worker.images)),
    }


def bench_synthetic(repeat: int = 5) -> dict:
    from profannotate.core.inference.postprocess import postprocess

    out = {}
    for people in (1, 10, 40):
        result = synthetic_output(people, seed=people)
        postprocess(result, 1280, 853)  # warm-up
        times = []
        for _ in range(repeat):
            t = perf_counter()
            postprocess(result, 1280, 853)
            times.append(perf_counter() - t)
        out[f"post_{people}p_ms"] = _ms(statistics.median(times))
    return out


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process in MB; None where it cannot be
    read (`resource` is POSIX-only; on Windows psutil gives the peak working
    set when it is installed)."""
    try:
        import resource
    except ImportError:
        try:
            import psutil  # optional
        except ImportError:
            return None
        peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
        return round(peak / 2**20, 1) if peak else None
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KB on Linux
    return round(kb / 1024, 1)


def run(args) -> dict:
    home = _isolate(args.threads)
    try:
        from profannotate.config.constants import ONNX_MODEL_PATH

        model = Path(args.model) if args.model else ONNX_MODEL_PATH
        if args.model:
            from profannotate.utils import settings

            settings.set("model/path", str(model.resolve()))  # for single and bulk too
        images = _images(Path(args.images), args.limit)
        if not images:
            raise SystemExit(f"no images under {args.images}")
        result: dict = {
            "threads": args.threads,
            "images": len(images),
            "model": model.name,
            "cpu": platform.processor() or platform.machine(),
            "cpus": os.cpu_count(),
            "python": sys.version.split()[0],
        }
        try:
            import onnxruntime

            result["onnxruntime"] = onnxruntime.__version__
        except ImportError:
            pass
        result.update(bench_load(model))
        result.update(bench_single(images, args.repeat))
        result.update(bench_steady(model, images))
        if not args.skip_bulk:
            result.update(bench_bulk(images, args.bulk_cycles))
        result.update(bench_synthetic())
        result["peak_rss_mb"] = peak_rss_mb()
        return result
    finally:
        shutil.rmtree(home, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", default=str(REPO / "dataset" / "images"))
    ap.add_argument("--limit", type=int, default=0, help="first N images (0 = all)")
    ap.add_argument("--threads", type=int, default=4, help="intra-op threads (0 = auto)")
    ap.add_argument("--repeat", type=int, default=5, help="single auto-annotate calls")
    ap.add_argument("--bulk-cycles", type=int, default=1, help="repeat the image list in bulk")
    ap.add_argument("--skip-bulk", action="store_true")
    ap.add_argument("--model", default="", help="model file (default: the bundled one)")
    ap.add_argument("--json", default="", help="also write the results here")
    args = ap.parse_args(argv)
    result = run(args)
    width = max(len(k) for k in result)
    for key, value in result.items():
        print(f"{key:<{width}}  {value}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.path.append(str(REPO))  # a PYTHONPATH copy of the package wins (A/B runs)
    raise SystemExit(main())

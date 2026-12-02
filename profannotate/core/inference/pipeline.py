"""
profannotate/core/inference/pipeline.py
Bulk auto-annotation as a three-stage pipeline:

    decode + letterbox (helper thread)  ->  inference (caller's thread)
                                        ->  postprocess (helper thread)

onnxruntime releases the GIL while it runs, so the next image is decoded
and the previous one postprocessed during the current inference instead of
before and after it. Results come back in input order and are the same as
running the stages one after the other.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator, Optional

from profannotate.core.annotation.models import Annotation
from profannotate.core.inference.postprocess import postprocess

# The model input is 640: decoding large JPEGs at reduced size (draft mode)
# costs no accuracy and saves seconds on weak CPUs.
DECODE_MAX_SIDE = 1280


def _prepare(engine, path: Path, max_side: int):
    from profannotate.utils.image import load_image_rgb

    rgb = load_image_rgb(path, max_side=max_side)
    if rgb is None:
        return None
    # Sizes MUST come from the decoded array: postprocess undoes the
    # letterbox that preprocess applied to exactly this array.
    h, w = rgb.shape[:2]
    return w, h, engine.preprocess(rgb)


def annotate_images(
    engine,
    paths: Iterable[Path],
    *,
    with_masks: bool = True,
    max_side: int = DECODE_MAX_SIDE,
    ahead: int = 2,
) -> Iterator[tuple[Path, Optional[list[Annotation]]]]:
    """(path, annotations) for each image, in order; annotations is None for
    an image that could not be decoded. `engine` must be loaded. Stop early
    by closing the generator (or breaking out of the loop): the helper
    threads finish their current item and exit."""
    source = iter(paths)
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="profannotate-annotate")
    prepared: deque[tuple[Path, Future]] = deque()
    finished: deque[tuple[Path, Optional[Future]]] = deque()

    def feed() -> None:
        while len(prepared) < ahead:
            path = next(source, None)
            if path is None:
                return
            prepared.append((path, pool.submit(_prepare, engine, path, max_side)))

    def ready() -> bool:
        # At most one postprocess may trail the inference in progress.
        head = finished[0][1]
        return len(finished) > 1 or head is None or head.done()

    try:
        feed()
        while prepared:
            path, job = prepared.popleft()
            item = job.result()
            feed()
            if item is None:
                finished.append((path, None))
            else:
                w, h, blob = item
                out = engine.run_blob(blob)
                finished.append((path, pool.submit(postprocess, out, w, h, with_masks=with_masks)))
            while finished and ready():
                done_path, post = finished.popleft()
                yield done_path, (None if post is None else post.result())
        while finished:
            done_path, post = finished.popleft()
            yield done_path, (None if post is None else post.result())
    finally:
        for _path, job in prepared:
            job.cancel()
        pool.shutdown(wait=True, cancel_futures=True)

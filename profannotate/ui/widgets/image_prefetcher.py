"""
profannotate/ui/widgets/image_prefetcher.py
Decodes images (and parses their labels) ahead of the annotator.

The canvas asks for one image at a time (`request`); the navigation
controller describes the images the arrow keys reach next (`set_window`).
Everything heavy runs on worker threads:

- the image is decoded with Pillow (JPEG draft mode, capped to about twice
  the screen) and converted to a `QImage` in the native 32-bit format, so the
  GUI thread only wraps it in a `QPixmap`;
- the label file is parsed into `ImageAnnotations` with the dataset's
  keypoint count.

Scheduling. Jobs wait in one priority queue: the foreground image first, then
the window's neighbours, nearest first and ahead of the travel direction
before behind it. Each navigation drops the queued jobs that left the window.
The queue is ours, not QThreadPool's: `QThreadPool.tryTake` hands a cancelled
runnable back to PySide, which never frees it (measured on PySide 6.12), and
priorities have to change on every step anyway. A few pool tasks drain the
queue and exit when it is empty.

Window. `size` neighbours, at most the configured window and at most what the
byte budget holds at the running average frame size. Moving forward it leans
ahead (3/4 ahead, 1/4 behind), backward the reverse; after a jump it is even.

Cache. Decoded frames are budgeted by bytes. When over budget, frames outside
the window go first (least recently used), then the window's farthest
neighbour; the foreground image is never evicted. Parsed labels are handed out
once (the canvas edits them in place) and carry the label file's size and
mtime, so a label written since it was parsed is read again.
"""

from __future__ import annotations

import heapq
import itertools
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QImage

logger = logging.getLogger(__name__)

FOREGROUND = 1_000_000  # priority of the image the canvas is waiting for
_NEIGHBOUR = 1_000  # neighbour of rank r gets _NEIGHBOUR - r

DEFAULT_WINDOW = 12
DEFAULT_BUDGET_MB = 256


def budget_mb_for_device() -> int:
    """Default cache budget by device class (used when the setting is 0)."""
    from profannotate.utils.ui_scaling import form_factor

    return {"tiny": 128, "small": 192, "medium": 256}.get(form_factor(), 384)


def default_worker_count() -> int:
    return 3 if (os.cpu_count() or 2) >= 8 else 2


LabelKey = tuple  # (num_keypoints, size, mtime_ns) or (num_keypoints, None, None)


def label_key(label_path: str, num_keypoints: int) -> LabelKey:
    try:
        st = os.stat(label_path)
    except OSError:
        return (num_keypoints, None, None)
    return (num_keypoints, st.st_size, st.st_mtime_ns)


def decode_qimage(path: str, max_side: int | None) -> Optional[QImage]:
    """Decode `path` to a QImage in the native 32-bit RGB format (off the GUI
    thread; QImage is reentrant). None if the image can't be read."""
    from profannotate.utils.image import load_image_rgb

    rgb = load_image_rgb(path, max_side=max_side)
    if rgb is None:
        return None
    h, w = rgb.shape[:2]
    # convertToFormat copies into a buffer the QImage owns, so the numpy
    # array may go; RGB32 is what QPixmap holds, so fromImage won't convert.
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return img.convertToFormat(QImage.Format.Format_RGB32)


# ── Jobs ──────────────────────────────────────────────────────────────────────


@dataclass(eq=False)
class _Job:
    path: str
    label_path: str
    num_keypoints: int
    want_image: bool
    want_label: bool
    max_side: int | None
    priority: int = 0
    dead: bool = False  # superseded or cancelled while queued


@dataclass
class _Result:
    path: str
    image: Optional[QImage] = None
    image_failed: bool = False
    label: Optional[tuple] = None  # (LabelKey, ImageAnnotations)
    want_image: bool = False


class _Queue:
    """Thread-safe priority queue of jobs, one live job per path."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._heap: list[tuple[int, int, _Job]] = []
        self._by_path: dict[str, _Job] = {}
        self._seq = itertools.count()

    def put(self, job: _Job) -> None:
        with self._lock:
            old = self._by_path.get(job.path)
            if old is not None:
                old.dead = True
                job.want_image |= old.want_image
                job.want_label |= old.want_label
            self._by_path[job.path] = job
            heapq.heappush(self._heap, (-job.priority, next(self._seq), job))

    def pop(self) -> Optional[_Job]:
        with self._lock:
            while self._heap:
                _, _, job = heapq.heappop(self._heap)
                if job.dead:
                    continue
                del self._by_path[job.path]
                return job
            return None

    def take(self, path: str) -> Optional[_Job]:
        """Remove and return `path`'s queued job (tests run it by hand)."""
        with self._lock:
            job = self._by_path.pop(path, None)
            if job is not None:
                job.dead = True  # its heap entry is skipped from now on
            return job

    def order(self) -> list[str]:
        """Queued paths, next to run first."""
        with self._lock:
            live = sorted((e for e in self._heap if not e[2].dead), key=lambda e: e[:2])
            return [e[2].path for e in live]

    def queued(self, path: str) -> Optional[_Job]:
        with self._lock:
            return self._by_path.get(path)

    def retain(self, keep: set[str]) -> int:
        """Drop queued jobs whose path is not in `keep`; returns how many."""
        with self._lock:
            dropped = [p for p in self._by_path if p not in keep]
            for p in dropped:
                self._by_path.pop(p).dead = True
            if len(self._heap) > 4 * (len(self._by_path) + 16):
                self._heap = [e for e in self._heap if not e[2].dead]
                heapq.heapify(self._heap)
            return len(dropped)

    def clear(self) -> None:
        with self._lock:
            for job in self._by_path.values():
                job.dead = True
            self._by_path.clear()
            self._heap.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_path)


class _Signals(QObject):
    result = Signal(object)  # _Result


class _Drain(QRunnable):
    """Pool task: runs queued jobs until the queue is empty. Taking a job and
    deciding to exit happen under the owner's drain lock, so a job queued
    while this task winds down is never left without a worker."""

    def __init__(self, owner: "ImagePrefetcher") -> None:
        super().__init__()
        self._queue = owner._queue
        self._signals = owner._signals
        self._lock = owner._drain_lock
        self._owner_count = owner._drain_count
        self.setAutoDelete(True)

    def run(self) -> None:  # noqa: D401
        while True:
            with self._lock:
                job = self._queue.pop()
                if job is None:
                    self._owner_count[0] -= 1
                    return
            res = _run_job(job)
            try:
                self._signals.result.emit(res)
            except RuntimeError:  # the prefetcher is gone (quitting)
                with self._lock:
                    self._owner_count[0] -= 1
                return


def _run_job(job: _Job) -> _Result:
    res = _Result(job.path, want_image=job.want_image)
    if job.want_label:
        from profannotate.core.annotation.parser import parse_label_file

        key = label_key(job.label_path, job.num_keypoints)
        try:
            ann = parse_label_file(job.path, job.label_path, job.num_keypoints)
            res.label = (key, ann)
        except Exception:  # never lose the image over a label
            logger.exception("Parsing %s failed", job.label_path)
    if job.want_image:
        try:
            res.image = decode_qimage(job.path, job.max_side)
        except Exception:
            logger.exception("Decoding %s failed", job.path)
            res.image = None
        res.image_failed = res.image is None
    return res


# ── Cache ─────────────────────────────────────────────────────────────────────


class FrameCache:
    """Decoded frames by path, budgeted by bytes, evicting outside the window
    first. GUI thread only."""

    def __init__(self, budget_bytes: int) -> None:
        self._frames: "OrderedDict[str, QImage]" = OrderedDict()
        self._budget = budget_bytes
        self._used = 0
        self.rank: dict[str, int] = {}  # window: path -> rank (0 = foreground)
        self.pinned: Optional[str] = None  # never evicted (the foreground)

    @property
    def budget(self) -> int:
        return self._budget

    @budget.setter
    def budget(self, value: int) -> None:
        self._budget = max(1, int(value))
        self._evict()

    @property
    def used(self) -> int:
        return self._used

    def get(self, path: str) -> Optional[QImage]:
        img = self._frames.get(path)
        if img is not None:
            self._frames.move_to_end(path)
        return img

    def put(self, path: str, img: QImage) -> None:
        old = self._frames.pop(path, None)
        if old is not None:
            self._used -= old.sizeInBytes()
        self._frames[path] = img
        self._used += img.sizeInBytes()
        self._evict()

    def discard(self, path: str) -> None:
        old = self._frames.pop(path, None)
        if old is not None:
            self._used -= old.sizeInBytes()

    def _victim(self) -> Optional[str]:
        for p in self._frames:  # least recently used first
            if p != self.pinned and p not in self.rank:
                return p
        cands = [p for p in self._frames if p != self.pinned]
        if not cands:
            return None
        return max(cands, key=lambda p: self.rank.get(p, 0))

    def _evict(self) -> None:
        while self._used > self._budget and len(self._frames) > 1:
            victim = self._victim()
            if victim is None:
                return
            self.discard(victim)

    def __contains__(self, path: str) -> bool:
        return path in self._frames

    def __len__(self) -> int:
        return len(self._frames)

    def clear(self) -> None:
        self._frames.clear()
        self._used = 0


# ── Prefetcher ────────────────────────────────────────────────────────────────


class ImagePrefetcher(QObject):
    """Owns the frame cache, the parsed-label cache and the decode workers."""

    #: The image `request` was waiting for: (path, QImage, (LabelKey, ann) | None)
    foreground_ready = Signal(str, object, object)
    foreground_failed = Signal(str)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        budget_mb: int = 0,
        window: int = DEFAULT_WINDOW,
        workers: int = 0,
        max_side: Callable[[], int | None] | int | None = None,
    ) -> None:
        super().__init__(parent)
        self._queue = _Queue()
        self._signals = _Signals()
        self._signals.result.connect(self._on_result, Qt.ConnectionType.QueuedConnection)
        self._pool: QThreadPool | None = None
        self._workers = workers or default_worker_count()
        self._drain_count = [0]  # running drain tasks (shared with them)
        self._drain_lock = threading.Lock()
        self._max_side_src = max_side
        self._max_side: int | None = None
        self._max_side_known = False

        self.frames = FrameCache((budget_mb or budget_mb_for_device()) * 2**20)
        self._labels: dict[str, tuple] = {}  # path -> (LabelKey, ann)
        self._window_setting = max(0, int(window))
        self._est_frame = 0.0  # running average frame size in bytes
        self._foreground: Optional[str] = None  # waiting for this path
        self._fg_label: Optional[tuple] = None  # (label_path, nk) of that request
        self._inflight: dict[str, _Job] = {}  # popped or queued, result not back
        self._failed: set[str] = set()  # undecodable: not prefetched again
        self.direction = 0

    # ── configuration ──

    def configure(self, *, budget_mb: int | None = None, window: int | None = None) -> None:
        if budget_mb is not None:
            self.frames.budget = (budget_mb or budget_mb_for_device()) * 2**20
        if window is not None:
            self._window_setting = max(0, int(window))

    @property
    def window_setting(self) -> int:
        return self._window_setting

    def window_size(self) -> int:
        """Neighbours to keep: the setting, capped by the byte budget."""
        size = self._window_setting
        if self._est_frame > 0:
            fits = int(self.frames.budget // self._est_frame) - 1  # one slot: foreground
            size = min(size, max(2, fits))
        return size

    def window_shape(self, direction: int) -> tuple[int, int]:
        """(ahead, behind) for the travel direction (+1, -1, 0 = jump)."""
        size = self.window_size()
        if direction == 0:
            ahead = (size + 1) // 2
            return ahead, size - ahead
        lead = (size * 3 + 3) // 4
        return (lead, size - lead) if direction > 0 else (size - lead, lead)

    def _decode_cap(self) -> int | None:
        if not self._max_side_known:
            src = self._max_side_src
            self._max_side = src() if callable(src) else src
            self._max_side_known = True
        return self._max_side

    # ── pool ──

    def _ensure_pool(self) -> QThreadPool:
        if self._pool is None:
            self._pool = QThreadPool(self)
            self._pool.setMaxThreadCount(self._workers)
        return self._pool

    def _kick(self) -> None:
        pool = self._ensure_pool()
        with self._drain_lock:
            want = max(0, min(self._workers, len(self._queue)) - self._drain_count[0])
            self._drain_count[0] += want
        for _ in range(want):
            pool.start(_Drain(self))

    def _submit(self, job: _Job) -> None:
        self._inflight[job.path] = job
        self._queue.put(job)
        self._kick()

    # ── foreground ──

    def request(self, entry, num_keypoints: int, *, want_label: bool = True):
        """The canvas wants `entry` now. Returns `(QImage, label)` when the
        frame is cached (label: `(LabelKey, ann)` or None); otherwise
        `(None, None)` and `foreground_ready`/`foreground_failed` follow."""
        path = entry.image_path
        self._foreground = path
        self.frames.pinned = path
        self.frames.rank[path] = 0
        img = self.frames.get(path)
        if img is not None:
            self._foreground = None
            label = self.take_label(path, entry.label_path, num_keypoints) if want_label else None
            return img, label
        # A parsed label stays cached until the frame lands (_on_result).
        self._fg_label = (entry.label_path, num_keypoints) if want_label else None
        job = self._inflight.get(path)
        if job is not None and job.want_image and self._queue.queued(path) is None:
            return None, None  # being decoded right now: its result is ours
        self._submit(
            _Job(
                path,
                entry.label_path,
                num_keypoints,
                want_image=True,
                want_label=want_label and path not in self._labels,
                max_side=self._decode_cap(),
                priority=FOREGROUND,
            )
        )
        return None, None

    def take_label(self, path: str, label_path: str, num_keypoints: int):
        """The parsed label for `path`, if still current; handed out once."""
        got = self._labels.pop(path, None)
        if got is None:
            return None
        if got[0] != label_key(label_path, num_keypoints):
            return None  # written (or a different keypoint count) since
        return got

    def forget_label(self, path: str) -> None:
        """`path`'s label was just written; a parsed copy is stale."""
        self._labels.pop(path, None)

    # ── window ──

    def set_window(
        self, rows: Sequence, pos: int, direction: int, num_keypoints: int
    ) -> list[str]:
        """`rows[pos]` is on the canvas; queue its neighbours (see the module
        docstring) and drop queued work that left the window. Returns the
        neighbour paths in priority order."""
        self.direction = direction
        n = len(rows)
        current = rows[pos].image_path if 0 <= pos < n else None
        ahead, behind = self.window_shape(direction)
        reach = {1: ahead, -1: behind}  # +1 = later rows
        fwd = 1 if direction >= 0 else -1  # at equal distance, travel side first
        order: list = []
        seen = {current}
        for d in range(1, max(ahead, behind) + 1):
            for sign in (fwd, -fwd):
                if d > reach[sign] or n == 0:
                    continue
                e = rows[(pos + sign * d) % n]
                if e.image_path not in seen:
                    seen.add(e.image_path)
                    order.append(e)
        rank = {e.image_path: r for r, e in enumerate(order, start=1)}
        if current is not None:
            rank[current] = 0
        self.frames.rank = rank
        keep = set(rank)
        if self._foreground:
            keep.add(self._foreground)
        self._queue.retain(keep)
        for p in [p for p, j in self._inflight.items() if j.dead]:
            del self._inflight[p]
        for p in [p for p in self._labels if p not in keep]:
            del self._labels[p]
        cap = self._decode_cap()
        for r, e in enumerate(order, start=1):
            path = e.image_path
            want_image = path not in self.frames and path not in self._failed
            want_label = path not in self._labels
            job = self._inflight.get(path)
            if job is not None:
                want_image &= not job.want_image
                want_label &= not job.want_label
            if not (want_image or want_label):
                continue
            self._submit(
                _Job(
                    path,
                    e.label_path,
                    num_keypoints,
                    want_image=want_image,
                    want_label=want_label,
                    max_side=cap,
                    priority=_NEIGHBOUR - r,
                )
            )
        return [e.image_path for e in order]

    # ── results ──

    def _on_result(self, res: _Result) -> None:
        if self._inflight.get(res.path) is not None and self._queue.queued(res.path) is None:
            del self._inflight[res.path]
        if res.image is not None:
            size = res.image.sizeInBytes()
            self._est_frame = size if not self._est_frame else 0.7 * self._est_frame + 0.3 * size
            self.frames.put(res.path, res.image)
        elif res.image_failed and len(self._failed) < 10_000:
            self._failed.add(res.path)
        want = self._fg_label
        if res.path != self._foreground or not res.want_image:
            if res.label is not None:
                self._labels[res.path] = res.label
            return
        # The image the canvas is waiting for.
        self._foreground = None
        if res.image is None:
            self.foreground_failed.emit(res.path)
            return
        label = res.label
        if want is None:
            if label is not None:
                self._labels[res.path] = label  # shown with unsaved edits
            label = None
        elif label is None:
            label = self.take_label(res.path, *want)
        elif label[0] != label_key(*want):
            label = None  # written while it was being parsed
        self.foreground_ready.emit(res.path, res.image, label)

    # ── state ──

    def is_cached(self, path: str) -> bool:
        return path in self.frames

    def pending(self) -> int:
        """Jobs queued or running."""
        return len(self._inflight)

    def clear(self) -> None:
        self._queue.clear()
        self._inflight.clear()
        self._labels.clear()
        self._failed.clear()
        self.frames.clear()
        self._foreground = None

    def shutdown(self, timeout_ms: int = 2000) -> None:
        self._queue.clear()
        if self._pool is not None:
            self._pool.waitForDone(timeout_ms)

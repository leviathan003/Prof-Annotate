"""
scripts/bench_index.py

Indexing, navigation and prefetch benchmark (plan 1.5; targets in plan 2.2).

Generates a synthetic structured YOLO pose dataset (tiny JPEGs, 19-keypoint
labels on a share of the images) and measures what the annotator feels:

  index     load_dataset / stream_dataset in-process; heap held by the index
  open      MainWindow open (offscreen): first image on screen and index
            complete, including whatever the app does to the labels folder
            on a first open
  reopen    the same dataset opened again
  nav       bookkeeping per arrow-key step and per explorer click, with the
            canvas I/O stubbed out, at the start, middle and end of the
            dataset (an O(N) scan shows up as cost growing with position)
  prefetch  real canvas: time to fill the neighbour window, display on a
            prefetch hit and on a miss
  memory    RSS after open, peak RSS, decoded-image cache use

    python scripts/bench_index.py                     # 10k and 100k, 64x48 JPEGs
    python scripts/bench_index.py --sizes 2000 --image-size 1920x1080
    python scripts/bench_index.py --json results.json

Datasets are generated once under --data-dir and reused. Labels the app adds
while opening (empty .txt files) are removed afterwards, so every run starts
from the same state. App settings, sessions and caches go to a throwaway HOME.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parent.parent
GEN_VERSION = 1  # bump when the generated layout changes
JPEG_VARIANTS = 8  # distinct encoded images, cycled over the dataset


# ── Dataset generation ────────────────────────────────────────────────────────


def _jpeg_payloads(size: tuple[int, int], count: int, seed: int) -> list[bytes]:
    """`count` distinct JPEGs: gradient + a few boxes, so large sizes decode
    like photos rather than flat colour."""
    import io

    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    w, h = size
    out = []
    for _ in range(count):
        base = Image.linear_gradient("L").resize((w, h))
        img = Image.merge(
            "RGB",
            (base, base.rotate(90).resize((w, h)), base.transpose(Image.Transpose.FLIP_TOP_BOTTOM)),
        )
        draw = ImageDraw.Draw(img)
        for _ in range(6):
            x0, y0 = rng.randrange(w), rng.randrange(h)
            x1, y1 = (
                min(w, x0 + rng.randrange(1, w // 2 + 2)),
                min(h, y0 + rng.randrange(1, h // 2 + 2)),
            )
            draw.rectangle(
                (x0, y0, x1, y1), outline=tuple(rng.randrange(256) for _ in range(3)), width=2
            )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        out.append(buf.getvalue())
    return out


def _label_text(rng: random.Random, n_kpts: int) -> str:
    lines = []
    for _ in range(rng.randint(1, 3)):
        cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
        bw, bh = rng.uniform(0.05, 0.3), rng.uniform(0.1, 0.4)
        parts = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]
        for _ in range(n_kpts):
            x = cx + rng.uniform(-bw / 2, bw / 2)
            y = cy + rng.uniform(-bh / 2, bh / 2)
            parts.append(f"{x:.6f} {y:.6f} {rng.choice((0, 1, 2, 2, 2))}")
        lines.append(" ".join(parts))
    return "\n".join(lines) + "\n"


def generate_dataset(
    root: Path,
    n: int,
    *,
    image_size: tuple[int, int] = (64, 48),
    val_frac: float = 0.1,
    labeled_frac: float = 0.6,
    seed: int = 1,
    force: bool = False,
) -> dict:
    """Create (or reuse) a structured dataset of `n` images under `root`.

    Images are `img_NNNNNNN.jpg`; the last `val_frac` go to val. A seeded
    `labeled_frac` of images get 1-3 person instances with 19 keypoints; the
    rest have no label file. Returns the generation metadata.
    """
    from profannotate.config.skeleton import BODY_19
    from profannotate.core.dataset.yaml_handler import save_yaml

    meta = {
        "version": GEN_VERSION,
        "n": n,
        "image_size": list(image_size),
        "val_frac": val_frac,
        "labeled_frac": labeled_frac,
        "seed": seed,
    }
    meta_path = root / ".bench.json"
    if not force and meta_path.is_file():
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")) == meta:
                return meta
        except (OSError, ValueError):
            pass
    if root.exists():
        shutil.rmtree(root)

    rng = random.Random(seed)
    payloads = _jpeg_payloads(image_size, JPEG_VARIANTS, seed)
    names = BODY_19.names_in_order()
    n_val = int(round(n * val_frac))
    n_train = n - n_val
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    for i in range(n):
        split = "train" if i < n_train else "val"
        stem = f"img_{i:07d}"
        with open(root / "images" / split / f"{stem}.jpg", "wb") as f:
            f.write(payloads[i % len(payloads)])
        if rng.random() < labeled_frac:
            text = _label_text(rng, len(names))
            with open(root / "labels" / split / f"{stem}.txt", "w", encoding="utf-8") as f:
                f.write(text)
    save_yaml(
        root,
        {"names": {0: "person"}, "nc": 1, "kpt_shape": [len(names), 3], "keypoint_names": names},
    )
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return meta


def drop_empty_labels(root: Path) -> int:
    """Remove 0-byte label files (the generator never writes any, so these
    were created by the app). Returns how many were removed."""
    removed = 0
    for split in ("train", "val"):
        d = root / "labels" / split
        if not d.is_dir():
            continue
        with os.scandir(d) as it:
            for e in it:
                if e.name.endswith(".txt") and e.is_file() and e.stat().st_size == 0:
                    os.unlink(e.path)
                    removed += 1
    return removed


def count_label_files(root: Path) -> int:
    return sum(
        1
        for split in ("train", "val")
        if (root / "labels" / split).is_dir()
        for name in os.listdir(root / "labels" / split)
        if name.endswith(".txt")
    )


# ── Small helpers ─────────────────────────────────────────────────────────────


def _ms(seconds: float) -> float:
    return round(seconds * 1000.0, 3)


def _summary(samples_ms: list[float]) -> dict:
    if not samples_ms:
        return {}
    s = sorted(samples_ms)
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    return {
        "n": len(s),
        "median_ms": round(statistics.median(s), 3),
        "p95_ms": round(p95, 3),
        "max_ms": round(s[-1], 3),
    }


def _rss_mb() -> float | None:
    try:
        import psutil  # optional

        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except ImportError:
        pass
    try:
        with open("/proc/self/statm", encoding="ascii") as f:
            pages = int(f.read().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / 2**20, 1)
    except (OSError, ValueError, AttributeError):
        return None


def _peak_rss_mb() -> float | None:
    try:
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(kb / 1024, 1)  # KiB on Linux
    except (ImportError, AttributeError):
        return None


# ── In-process index ──────────────────────────────────────────────────────────


def bench_index(root: Path, repeat: int = 3) -> dict:
    import gc
    import tracemalloc

    from profannotate.core.dataset.loader import load_dataset, stream_dataset

    load_ms = []
    for _ in range(repeat):
        gc.collect()
        t0 = perf_counter()
        idx = load_dataset(root)
        load_ms.append(_ms(perf_counter() - t0))
        total = idx.total
        del idx

    first_ms, stream_ms = [], []
    for _ in range(repeat):
        gc.collect()
        t0 = perf_counter()
        first = None
        for _index, is_final in stream_dataset(root):
            if first is None:
                first = perf_counter() - t0
            if is_final:
                break
        stream_ms.append(_ms(perf_counter() - t0))
        first_ms.append(_ms(first))

    gc.collect()
    tracemalloc.start()
    idx = load_dataset(root)
    heap, _peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del idx

    return {
        "images": total,
        "load_dataset_ms": round(statistics.median(load_ms), 1),
        "stream_first_chunk_ms": round(statistics.median(first_ms), 1),
        "stream_total_ms": round(statistics.median(stream_ms), 1),
        "index_heap_mb": round(heap / 2**20, 2),
    }


# ── GUI: open / nav / prefetch ────────────────────────────────────────────────


class _App:
    """The window's parts, whichever version of the app is running: since
    plan 2.3 the window has controllers (`dataset`, `nav`) and a canvas with an
    ImagePrefetcher; before, it all sat on the window and the canvas."""

    def __init__(self, win) -> None:
        self.win = win
        self.new = hasattr(win, "dataset") and hasattr(win, "nav")
        self.canvas = win.canvas if self.new else win._canvas
        self.stats = win.stats_panel if self.new else win._stats_panel

    @property
    def index(self):
        return self.win.dataset.index if self.new else self.win._dataset_index

    @property
    def current(self):
        return self.win.nav.current_entry if self.new else self.win._current_entry

    def start_load(self, root: Path) -> None:
        if self.new:
            self.win.dataset.start_index_load(root, flat=False, gen_yaml=False)
        else:
            self.win._start_index_load(root, flat=False, gen_yaml=False)

    def show_index(self, gpos: int) -> None:
        (self.win.nav.show_index if self.new else self.win._load_entry_by_index)(gpos)

    def select(self, entry) -> None:
        (self.win.nav.select_entry if self.new else self.win._on_entry_selected)(entry)

    def next(self) -> None:
        (self.win.nav.next if self.new else self.win._navigate_next)()

    def prev(self) -> None:
        (self.win.nav.prev if self.new else self.win._navigate_prev)()

    # decoded-image cache
    def cached(self, path: str) -> bool:
        if self.new:
            return self.canvas.prefetcher.is_cached(path)
        cache = getattr(self.canvas, "_rgb_cache", None)
        return cache is not None and path in cache

    def decoding(self) -> bool:
        if self.new:
            return self.canvas.prefetcher.pending() > 0
        return bool(getattr(self.canvas, "_inflight", None))

    def planned_window(self, entry, half: int = 10) -> list[str] | None:
        """The neighbours the app decided to decode around `entry` (new code),
        or the old fixed ±`half` window. None if unknown."""
        if self.new:
            rank = self.canvas.prefetcher.frames.rank
            return [p for p in rank if p != entry.image_path]
        return None

    def cache_mb(self) -> tuple[float | None, float | None]:
        if self.new:
            frames = self.canvas.prefetcher.frames
            return round(frames.used / 2**20, 1), round(frames.budget / 2**20, 1)
        cache = getattr(self.canvas, "_rgb_cache", None)
        if cache is None:
            return None, None
        return round(cache._used / 2**20, 1), round(cache._budget / 2**20, 1)

    def stub_canvas_io(self) -> list[str]:
        """Replace the canvas load and prefetch calls with no-ops; returns
        the attribute names to delete afterwards."""
        names = ["load_entry", "prefetch_window" if self.new else "prefetch_paths"]
        for name in names:
            setattr(self.canvas, name, lambda *a, **k: None)
        return names


class _Gui:
    """One offscreen MainWindow with modal dialogs answered automatically."""

    def __init__(self) -> None:
        from PySide6.QtWidgets import QApplication, QDialog

        from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog
        from profannotate.ui.dialogs.error_dialog import ErrorDialog
        from profannotate.ui.main_window import MainWindow

        self.app = QApplication.instance() or QApplication([])
        reject = int(QDialog.DialogCode.Rejected.value)
        self.dialogs: list[str] = []

        def _error(dlg) -> int:
            self.dialogs.append(type(dlg).__name__)
            return int(QDialog.DialogCode.Accepted.value)

        def _confirm(dlg) -> int:
            self.dialogs.append(dlg.windowTitle() or type(dlg).__name__)
            return reject

        self._restore = [
            (ErrorDialog, "exec", ErrorDialog.exec),
            (ConfirmDialog, "exec", ConfirmDialog.exec),
        ]
        ErrorDialog.exec = _error
        ConfirmDialog.exec = _confirm

        self.win = MainWindow()
        self.win.show()
        self.a = _App(self.win)
        self.rendered: dict[str, float] = {}  # path -> perf_counter of last render
        self.a.canvas.image_loaded.connect(
            lambda path, *_: self.rendered.__setitem__(path, perf_counter())
        )

    def close(self) -> None:
        self.win.close()
        self.win.deleteLater()
        self.pump(50)
        for cls, name, fn in self._restore:
            setattr(cls, name, fn)

    def pump(self, ms: float = 0) -> None:
        from PySide6.QtCore import QEventLoop

        end = perf_counter() + ms / 1000.0
        while True:
            self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 5)
            if perf_counter() >= end:
                return
            time.sleep(0.0005)

    def wait_until(self, pred, timeout_s: float, what: str) -> None:
        from PySide6.QtCore import QEventLoop

        deadline = perf_counter() + timeout_s
        while not pred():
            if perf_counter() > deadline:
                raise TimeoutError(f"timed out after {timeout_s:.0f}s waiting for {what}")
            self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 5)
            time.sleep(0.0005)

    # ── open ────────────────────────────────────────────────────────────────

    def open(self, root: Path, n: int, timeout_s: float) -> dict:
        marks: dict[str, float] = {}
        cleanup = self._tap_open(marks)
        self.rendered.clear()
        t0 = self._open_t0 = perf_counter()
        try:
            self.a.start_load(root)
            self.wait_until(lambda: "complete" in marks, timeout_s, "index complete")
            first_path = self.a.index.entries[0].image_path
            self.wait_until(lambda: first_path in self.rendered, timeout_s, "first image")
        finally:
            cleanup()
        return {
            "first_chunk_ms": _ms(marks["first_chunk"] - t0),
            "first_image_ms": _ms(self.rendered[first_path] - t0),
            "complete_ms": _ms(marks["complete"] - t0),
            "indexed": self.a.index.total,
            "expected": n,
        }

    def _tap_open(self, marks: dict[str, float]):
        """Record when the first chunk and the end of a load reach the GUI
        thread. Returns a function that removes the taps."""
        win = self.win
        if self.a.new:
            ds = win.dataset

            def _grew(_total) -> None:
                marks.setdefault("first_chunk", perf_counter())

            def _done() -> None:
                marks["complete"] = perf_counter()

            ds.index_grew.connect(_grew)
            ds.index_completed.connect(_done)

            def _untap() -> None:
                ds.index_grew.disconnect(_grew)
                ds.index_completed.disconnect(_done)

            return _untap

        from PySide6.QtCore import QObject, Slot

        cls = type(win)
        # Before 2.3 the window's own handlers were tapped; since 2.1 the
        # loader sends fresh chunks and a separate finished signal, before
        # that one handler took (index, is_final).
        streamed_chunks = hasattr(cls, "_on_index_chunk")

        class _Tap(QObject):
            # A QObject created on the GUI thread, so the worker's queued
            # signal is delivered here (a plain closure would run on the
            # worker thread).
            @Slot(int, object)
            def on_chunk(self, gen, chunk) -> None:
                marks.setdefault("first_chunk", perf_counter())
                cls._on_index_chunk(win, gen, chunk)

            @Slot(int)
            def on_finished(self, gen) -> None:
                cls._on_index_finished(win, gen)
                marks["complete"] = perf_counter()

            @Slot(object, bool)
            def on_chunk_old(self, index, is_final) -> None:
                marks.setdefault("first_chunk", perf_counter())
                cls._on_chunk_ready(win, index, is_final)
                if is_final:
                    marks["complete"] = perf_counter()

        tap = _Tap()
        # _start_index_load connects the window's bound handlers, so instance
        # attributes set first are what the worker's signals reach.
        taps = (
            {"_on_index_chunk": tap.on_chunk, "_on_index_finished": tap.on_finished}
            if streamed_chunks
            else {"_on_chunk_ready": tap.on_chunk_old}
        )
        for name, slot in taps.items():
            setattr(win, name, slot)

        def _untap_old() -> None:
            for name in taps:
                delattr(win, name)
            self._tap_keepalive = tap

        return _untap_old

    def settle(self, timeout_s: float = 120) -> float | None:
        """Let the background work an open starts finish before measuring:
        in-flight image decodes and the stats panel's label scan.

        Since 2.1 the panel reads each label's classes once after an open and
        never rescans; returns the time from the start of the open until the
        per-class counts were complete. Older code re-read every label on a
        debounce timer; that rescan is fired now and its duration returned.
        None if there was nothing to measure."""
        stats = self.a.stats
        idx = self.a.index

        def _scan_idle() -> bool:
            return getattr(stats, "_thread", None) is None

        if hasattr(idx, "classes_pending"):
            done: list[float] = []

            def _classes_done() -> bool:
                if not done and idx.classes_pending == 0 and _scan_idle():
                    done.append(perf_counter())
                return bool(done)

            self.wait_until(
                lambda: _classes_done() and not self.a.decoding(),
                timeout_s,
                "class counts and image decodes",
            )
            self.pump(20)
            return _ms(done[0] - self._open_t0)

        self.wait_until(
            lambda: _scan_idle() and not self.a.decoding(),
            timeout_s,
            "background work to finish",
        )
        scan_ms = None
        timer = getattr(stats, "_rescan_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
            t0 = perf_counter()
            stats._start_class_scan()
            self.wait_until(_scan_idle, timeout_s, "stats label scan")
            scan_ms = _ms(perf_counter() - t0)
        self.pump(20)
        return scan_ms

    # ── positions ───────────────────────────────────────────────────────────

    def positions(self) -> dict[str, int]:
        """Global positions to probe: an O(N) scan costs more further in."""
        idx = self.a.index
        n_train, total = len(idx.train_entries), idx.total
        # Each probe steps between p and p+1, so p+1 must stay in the split.
        pos = {
            "train_start": min(5, max(0, n_train - 2)),
            "train_mid": n_train // 2,
            "train_end": max(0, n_train - 2),
        }
        if total - n_train >= 2:
            pos["val_end"] = total - 2
        return pos

    # ── nav bookkeeping ─────────────────────────────────────────────────────

    def bench_nav(self, steps: int) -> dict:
        """Per-step cost of next/previous and an explorer click, with the
        canvas load and prefetch stubbed out."""
        a = self.a
        stubbed = a.stub_canvas_io()
        out: dict[str, dict] = {}
        try:
            entries = a.index.entries
            for name, gpos in self.positions().items():
                a.show_index(gpos)
                nxt, prv, sel = [], [], []
                # Alternate so every sample stays at this position (a run of
                # `next` from near the end would wrap to the cheap start).
                for _ in range(steps):
                    t0 = perf_counter()
                    a.next()
                    nxt.append(_ms(perf_counter() - t0))
                    t0 = perf_counter()
                    a.prev()
                    prv.append(_ms(perf_counter() - t0))
                assert a.current is entries[gpos]
                for k in range(steps):
                    entry = entries[gpos + (1 if k % 2 == 0 else 0)]
                    t0 = perf_counter()
                    a.select(entry)
                    sel.append(_ms(perf_counter() - t0))
                assert a.current is entries[gpos + (1 if (steps - 1) % 2 == 0 else 0)]
                out[name] = {
                    "next": _summary(nxt),
                    "prev": _summary(prv),
                    "select": _summary(sel),
                }
        finally:
            for attr in stubbed:
                delattr(a.canvas, attr)
        return out

    # ── prefetch ────────────────────────────────────────────────────────────

    def _window_paths(self, entry, half: int = 10) -> list[str]:
        planned = self.a.planned_window(entry, half)
        if planned is not None:
            return planned
        idx = self.a.index
        split = idx.train_entries if entry.split == "train" else idx.val_entries
        pos = self._split_pos[entry.image_path]
        n = len(split)
        return [split[(pos + d) % n].image_path for d in range(-half, half + 1) if d]

    def bench_prefetch(self, steps: int, misses: int, timeout_s: float = 30) -> dict:
        a = self.a
        idx = a.index
        self._split_pos = {}
        for split in (idx.train_entries, idx.val_entries):
            for i, e in enumerate(split):
                self._split_pos[e.image_path] = i
        entries = idx.entries

        def _show(entry, action) -> float:
            path = entry.image_path
            self.rendered.pop(path, None)
            t0 = perf_counter()
            action()
            self.wait_until(lambda: path in self.rendered, timeout_s, f"render {path}")
            return _ms(self.rendered[path] - t0)

        # Misses: jump to an image far from anything decoded so far.
        miss_ms, fill_ms, fill_complete, window_sizes = [], [], 0, []
        stride = max(1, len(entries) // (misses + 1))
        for k in range(misses):
            entry = entries[min(len(entries) - 1, (k + 1) * stride)]
            if a.cached(entry.image_path):
                continue
            self.settle(timeout_s)
            t_nav = perf_counter()
            miss_ms.append(_show(entry, lambda e=entry: a.select(e)))
            window = self._window_paths(entry)
            window_sizes.append(len(window))
            try:
                self.wait_until(lambda w=window: all(a.cached(p) for p in w), 5, "window fill")
                fill_ms.append(_ms(perf_counter() - t_nav))
                fill_complete += 1
            except TimeoutError:
                pass

        # Hits: step forward once the next image is decoded (or after 3 s).
        hit_ms, step_miss_ms = [], []
        start = entries[len(idx.train_entries) // 3]
        a.select(start)
        for _ in range(steps):
            cur = a.current
            split = idx.train_entries if cur.split == "train" else idx.val_entries
            nxt = split[(self._split_pos[cur.image_path] + 1) % len(split)]
            try:
                self.wait_until(lambda p=nxt.image_path: a.cached(p), 3, "next image prefetched")
            except TimeoutError:
                pass
            was_cached = a.cached(nxt.image_path)
            (hit_ms if was_cached else step_miss_ms).append(_show(nxt, a.next))
        self.settle(timeout_s)

        used_mb, budget_mb = a.cache_mb()
        return {
            "display_hit": _summary(hit_ms),
            "hit_rate": round(len(hit_ms) / steps, 3) if steps else None,
            "display_step_miss": _summary(step_miss_ms),
            "display_miss": _summary(miss_ms),
            "window_fill": _summary(fill_ms),
            "window_fill_completed": f"{fill_complete}/{len(miss_ms)}",
            "window_size": max(window_sizes) if window_sizes else None,
            "rgb_cache_mb": used_mb,
            "rgb_cache_budget_mb": budget_mb,
        }


def bench_gui(root: Path, n: int, *, steps: int, prefetch_steps: int, misses: int) -> dict:
    timeout_s = max(60.0, n / 1000.0)
    gui = _Gui()
    try:
        labels_before = count_label_files(root)
        first = gui.open(root, n, timeout_s)
        first["label_files_created"] = count_label_files(root) - labels_before
        first["rss_mb"] = _rss_mb()
        first["class_scan_ms"] = gui.settle()
        reopen = gui.open(root, n, timeout_s)
        reopen["class_scan_ms"] = gui.settle()
        nav = gui.bench_nav(steps)
        prefetch = gui.bench_prefetch(prefetch_steps, misses)
        return {
            "open": first,
            "reopen": reopen,
            "nav": nav,
            "prefetch": prefetch,
            "memory": {"rss_mb": _rss_mb(), "peak_rss_mb": _peak_rss_mb()},
            "unexpected_dialogs": gui.dialogs,
        }
    finally:
        gui.close()
        drop_empty_labels(root)


# ── Reporting ─────────────────────────────────────────────────────────────────


def _machine() -> dict:
    try:
        rev = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        rev = rev + ("+dirty" if dirty else "")
    except OSError:
        rev = "?"
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "git": rev,
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu": cpu,
        "cpus": os.cpu_count(),
    }


def _fmt(s: dict, key: str = "median_ms") -> str:
    return f"{s[key]:.2f}" if s else "-"


def print_report(res: dict) -> None:
    print(f"\n== {res['n']:,} images  {res['image_size']}  data: {res['root']}")
    ix = res["index"]
    print(
        f"index    load_dataset {ix['load_dataset_ms']:.0f} ms | stream: first chunk "
        f"{ix['stream_first_chunk_ms']:.0f} ms, total {ix['stream_total_ms']:.0f} ms | "
        f"heap {ix['index_heap_mb']:.1f} MB"
    )
    gui = res.get("gui")
    if not gui:
        return
    for key in ("open", "reopen"):
        o = gui[key]
        extra = f" | created {o['label_files_created']:,} label files" if key == "open" else ""
        if o.get("class_scan_ms") is not None:
            extra += f" | class counts {o['class_scan_ms']:.0f} ms"
        print(
            f"{key:<8} first image {o['first_image_ms']:.0f} ms | index complete "
            f"{o['complete_ms']:.0f} ms{extra}"
        )
    print("nav      position        next med/p95 ms    prev med/p95 ms    select med/p95 ms")
    for pos, r in gui["nav"].items():
        print(
            f"         {pos:<14} {_fmt(r['next']):>7} /{_fmt(r['next'], 'p95_ms'):>7}"
            f"   {_fmt(r['prev']):>7} /{_fmt(r['prev'], 'p95_ms'):>7}"
            f"   {_fmt(r['select']):>7} /{_fmt(r['select'], 'p95_ms'):>7}"
        )
    p = gui["prefetch"]
    print(
        f"prefetch hit display {_fmt(p['display_hit'])} ms (p95 {_fmt(p['display_hit'], 'p95_ms')}, "
        f"hit rate {p['hit_rate']}, next-not-ready {_fmt(p['display_step_miss'])} ms) | "
        f"jump (miss) display {_fmt(p['display_miss'])} ms | "
        f"window fill {_fmt(p['window_fill'])} ms ({p['window_fill_completed']}, "
        f"{p.get('window_size') or 20} images)"
    )
    m = gui["memory"]
    print(
        f"memory   RSS after open {gui['open']['rss_mb']} MB | RSS end {m['rss_mb']} MB | "
        f"peak {m['peak_rss_mb']} MB | rgb cache {p['rgb_cache_mb']}/{p['rgb_cache_budget_mb']} MB"
    )
    if gui["unexpected_dialogs"]:
        print(f"         dialogs shown: {gui['unexpected_dialogs']}")


# ── CLI ───────────────────────────────────────────────────────────────────────


def _default_data_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(Path.home(), ".cache")
    return Path(base) / "profannotate-bench"


def _isolate_app_home() -> Path:
    """Point HOME/XDG/APPDATA at a temp dir before profannotate is imported,
    so the benchmark never reads or writes the real settings and sessions."""
    home = Path(tempfile.mkdtemp(prefix="profannotate-bench-home-"))
    for var in ("HOME", "USERPROFILE"):
        os.environ[var] = str(home)
    for var, sub in (
        ("XDG_CONFIG_HOME", ".config"),
        ("XDG_CACHE_HOME", ".cache"),
        ("XDG_DATA_HOME", ".local/share"),
        ("XDG_STATE_HOME", ".local/state"),
        ("APPDATA", "AppData/Roaming"),
        ("LOCALAPPDATA", "AppData/Local"),
    ):
        os.environ[var] = str(home / sub)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return home


def run(
    n: int,
    data_dir: Path,
    *,
    image_size: tuple[int, int],
    repeat: int,
    steps: int,
    prefetch_steps: int,
    misses: int,
    gui: bool,
    regenerate: bool,
) -> dict:
    w, h = image_size
    root = data_dir / f"syn_{n}_{w}x{h}"
    t0 = perf_counter()
    generate_dataset(root, n, image_size=image_size, force=regenerate)
    print(f"[{n:,}] dataset ready in {perf_counter() - t0:.1f}s: {root}", flush=True)
    drop_empty_labels(root)  # leftovers from an interrupted run
    res = {"n": n, "image_size": f"{w}x{h}", "root": str(root)}
    res["index"] = bench_index(root, repeat)
    print(f"[{n:,}] index done", flush=True)
    if gui:
        res["gui"] = bench_gui(root, n, steps=steps, prefetch_steps=prefetch_steps, misses=misses)
        print(f"[{n:,}] gui done", flush=True)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1].strip())
    ap.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000])
    ap.add_argument("--image-size", default="64x48", help="WxH of generated JPEGs")
    ap.add_argument("--data-dir", type=Path, default=None, help="where datasets are generated")
    ap.add_argument("--repeat", type=int, default=3, help="in-process index repeats")
    ap.add_argument("--steps", type=int, default=50, help="nav steps per position")
    ap.add_argument("--prefetch-steps", type=int, default=30)
    ap.add_argument("--misses", type=int, default=8)
    ap.add_argument("--no-gui", action="store_true", help="index timings only")
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--json", type=Path, default=None, help="also write results here")
    args = ap.parse_args(argv)

    data_dir = (args.data_dir or _default_data_dir()).resolve()
    w, h = (int(v) for v in args.image_size.lower().split("x"))
    home = _isolate_app_home()
    sys.path.insert(0, str(REPO))
    try:
        results = {"machine": _machine(), "runs": []}
        for n in args.sizes:
            res = run(
                n,
                data_dir,
                image_size=(w, h),
                repeat=args.repeat,
                steps=args.steps,
                prefetch_steps=args.prefetch_steps,
                misses=args.misses,
                gui=not args.no_gui,
                regenerate=args.regenerate,
            )
            results["runs"].append(res)
            print_report(res)
        m = results["machine"]
        print(
            f"\n{m['date']}  git {m['git']}  {m['cpu']} ({m['cpus']} cpus)  {m['os']}  py {m['python']}"
        )
        if args.json:
            args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"wrote {args.json}")
    finally:
        shutil.rmtree(home, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

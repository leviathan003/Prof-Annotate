"""
profannotate/ui/controllers/index_loader.py
The worker that reads a dataset for the dataset controller (run with
ui.workers.start_worker).
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from profannotate.core.dataset.yaml_handler import generate_yaml

logger = logging.getLogger(__name__)


class DatasetIndexLoader(QObject):
    """Reads a dataset on a worker thread and hands the GUI thread what it
    found: the data.yaml config first, then fresh lists of entries, then the
    class histograms the index cache didn't have. The GUI thread owns the
    index and extends it, so nothing is shared while the load runs. Every
    signal carries the load's generation; the window drops signals from a
    load it has since replaced.

    No label files are created: a label is written when an image is first
    saved (or by the explicit "materialize empty labels" action)."""

    config_ready = Signal(int, object)  # (gen, DatasetConfig)
    chunk_ready = Signal(int, object)  # (gen, list[ImageEntry]) in no index yet
    index_complete = Signal(int)  # every entry has been sent
    classes_ready = Signal(int, object)  # (gen, list[(ImageEntry, ClassHist)])
    finished = Signal(int)  # the worker is done (or stopped): its thread may quit
    status = Signal(str)
    read_only = Signal()
    failed = Signal(int, str)  # (gen, message)

    chunk_size = 2000  # entries per scan step (and in the first chunk_ready)
    # After the first chunk (sent at once, so the first image shows early),
    # scan steps are merged and handed over at most this often. Every chunk
    # costs the GUI thread a model insert and, under an expanded split, a
    # tree relayout over all rows so far: 50 chunks of 2000 at 100k images
    # spent more GUI time there than the scan took.
    batch_interval = 0.08  # seconds; 0 sends every scan step as it comes

    def __init__(
        self, root: Path, flat: bool = False, gen_yaml: bool = False, gen: int = 0
    ) -> None:
        super().__init__()
        self._root = root
        self._flat = flat
        self._gen_yaml = gen_yaml
        self._gen = gen
        self._stop = False  # set from the GUI thread; checked between chunks and reads
        # With pace_classes() the histogram reads wait until the GUI thread has
        # taken every entry: reading 60k labels in Python competes for the GIL
        # with the GUI thread working through the queued chunks, which held up
        # a cold 100k open by seconds.
        self._index_taken: threading.Event | None = None
        # With pace_first_chunk() the scan waits after the first chunk until
        # the GUI thread has shown it (first_chunk_taken): its handler (rows,
        # stats, the first image) ran 5-10x slower while this thread held the
        # GIL scanning, which delayed the first image of a warm 100k reopen
        # by ~0.2 s.
        self._first_taken = threading.Event()
        self.first_chunk_wait = 0.0  # seconds at most; 0 = don't wait
        # Set once the worker has finished, its index cache saved.
        self.done = threading.Event()
        # Earlier loads of the same dataset that were still winding down when
        # this one started: their cache save comes first (see wait_for).
        self._after: list[threading.Event] = []

    def wait_for(self, earlier: list[threading.Event]) -> None:
        """Before start: scan only after these loads have finished. A load of
        the same dataset that was replaced (told to stop) still writes what it
        found to the index cache; scanning before that write lands would read
        every label again."""
        self._after = list(earlier)

    def pace_classes(self) -> None:
        """Before start: read class histograms only after `index_taken()`."""
        self._index_taken = threading.Event()

    def pace_first_chunk(self, timeout: float = 0.5) -> None:
        """Before start: after the first chunk, wait (at most `timeout`) for
        `first_chunk_taken()`."""
        self.first_chunk_wait = timeout

    def first_chunk_taken(self) -> None:
        """GUI thread: the first chunk is in (and its image on screen)."""
        self._first_taken.set()

    def index_taken(self) -> None:
        """GUI thread: every entry has been added to the index."""
        if self._index_taken is not None:
            self._index_taken.set()

    def _wait_first_taken(self) -> None:
        if self.first_chunk_wait <= 0:
            return
        deadline = time.monotonic() + self.first_chunk_wait
        while not self._stop and not self._first_taken.wait(0.01):
            if time.monotonic() > deadline:
                return

    def _wait_for_gui(self) -> None:
        taken = self._index_taken
        while taken is not None and not self._stop and not taken.wait(0.05):
            pass

    def run(self) -> None:
        try:
            self._run()
        except Exception as exc:
            self.failed.emit(self._gen, str(exc))
        finally:
            self.done.set()
            self.finished.emit(self._gen)

    def _stopped(self) -> bool:
        return self._stop

    def _run(self) -> None:
        from profannotate.core.annotation.writer import dataset_writable
        from profannotate.core.dataset.loader import read_dataset_config

        # generate_yaml scans every label file to detect classes/keypoints
        # — seconds of work on large datasets, so it must run here, not on
        # the GUI thread.
        if self._gen_yaml and not (self._root / "data.yaml").exists():
            generate_yaml(self._root)
        if not self._flat and not dataset_writable(self._root):
            # Viewing still works; the annotator is warned once indexed.
            self.read_only.emit()

        # The config comes first, so the first image is shown with the
        # dataset's keypoint count, not the schema's.
        self.config_ready.emit(self._gen, read_dataset_config(self._root))
        if self._flat:
            self._run_flat()
        else:
            self._run_structured()

    def _run_structured(self) -> None:
        from profannotate.core.dataset.index_cache import DatasetScan

        # Replaced loads stop within a fraction of a second; never wait long.
        deadline = time.monotonic() + 5.0
        for earlier in self._after:
            while not earlier.wait(0.05):
                if self._stop:
                    return
                if time.monotonic() > deadline:
                    logger.warning("An earlier load of %s is still running", self._root)
                    break
        scan = DatasetScan(self._root)
        try:
            pending: list = []
            sent_at = None  # nothing sent yet: the first chunk goes at once
            for chunk in scan.chunks(self.chunk_size):
                if self._stop:
                    return
                pending.extend(chunk)
                now = time.monotonic()
                if sent_at is None or now - sent_at >= self.batch_interval:
                    first = sent_at is None
                    self.chunk_ready.emit(self._gen, pending)
                    pending, sent_at = [], now
                    if first:
                        self._wait_first_taken()
                        sent_at = time.monotonic()
            if pending and not self._stop:
                self.chunk_ready.emit(self._gen, pending)
            self.index_complete.emit(self._gen)
            self._wait_for_gui()
            for batch in scan.read_classes(stop=self._stopped):
                self.classes_ready.emit(self._gen, batch)
        finally:
            # Also after a stop: what was scanned and read so far is still
            # worth keeping for the next open.
            scan.save()
            logger.info("Index scan of %s: %s", self._root, scan.stats)

    def _run_flat(self) -> None:
        from profannotate.core.dataset.loader import flat_entries, iter_class_batches

        entries = flat_entries(self._root)
        if self._stop:
            return
        if entries:
            self.chunk_ready.emit(self._gen, entries)
        self.index_complete.emit(self._gen)
        self._wait_for_gui()
        for batch in iter_class_batches(entries, stop=self._stopped):
            self.classes_ready.emit(self._gen, batch)

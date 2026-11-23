"""
profannotate/ui/widgets/stats_panel.py
Event-driven dataset statistics panel.

Every number comes from the DatasetIndex's running counters, so a render is
cheap and happens on every `set_index` / `refresh` call (main_window fires
them on load, per streamed chunk and on every save).

The per-class counts need each label's class histogram. A save hands the
index the new histogram directly. Histograms the index doesn't know yet (a
fresh open) are read once on a background thread, only for images that have
a label file, and fed into the index in batches.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from profannotate.core.dataset.loader import (
    NO_CLASSES,
    DatasetIndex,
    ImageEntry,
    read_label_classes,
)

_SCAN_BATCH = 500  # histograms per batch_ready emission
_RENDER_DELAY_MS = 200  # coalesces renders while scan batches arrive


class _ClassScanWorker(QObject):
    """Reads the class histogram of each queued entry's label file."""

    batch_ready = Signal(object)  # list[tuple[ImageEntry, ClassHist]]
    finished = Signal()

    def __init__(self, jobs: list[ImageEntry]) -> None:
        super().__init__()
        self._jobs = jobs
        self._stop = False  # set from the GUI thread

    def run(self) -> None:
        batch: list = []
        for e in self._jobs:
            if self._stop:
                break
            batch.append((e, read_label_classes(e.label_path)))
            if len(batch) >= _SCAN_BATCH:
                self.batch_ready.emit(batch)
                batch = []
        if batch and not self._stop:
            self.batch_ready.emit(batch)
        self.finished.emit()


class StatsPanel(QFrame):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("stats_panel")
        self._index: Optional[DatasetIndex] = None
        # Entries before this position have been queued for (or given) a
        # histogram. Entries are only ever appended, so new ones start here.
        self._scan_cursor = 0
        self._thread: Optional[QThread] = None
        self._worker: Optional[_ClassScanWorker] = None
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(_RENDER_DELAY_MS)
        self._render_timer.timeout.connect(self.refresh)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        hdr = QLabel("DATASET STATS")
        hdr.setObjectName("section_header")
        root_layout.addWidget(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(8, 6, 8, 6)
        self._content_layout.setSpacing(2)
        self._content_layout.addStretch()

        scroll.setWidget(self._content)
        root_layout.addWidget(scroll)

        self._rows: dict[str, QLabel] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def set_index(self, index: Optional[DatasetIndex]) -> None:
        """Show `index` (a new one, or the same one after it changed)."""
        if index is not self._index:
            self._cancel_scan()
            self._index = index
            self._scan_cursor = 0
        if index is None:
            return
        self.refresh()

    def refresh(self) -> None:
        """Re-render from the index's counters and read any histograms it
        still lacks."""
        self._render_timer.stop()
        if self._index is None:
            return
        self._start_class_scan()
        self._render(self._index)

    def clear(self) -> None:
        self._render_timer.stop()
        self._cancel_scan()
        self._index = None
        self._clear_rows()

    def shutdown(self) -> None:
        """Stop the scan and wait out its thread — a QThread wrapper GC'd
        while its thread runs hard-aborts the process."""
        self._render_timer.stop()
        self._cancel_scan()
        thread = self._thread
        if thread is None:
            return
        try:
            thread.quit()
            thread.wait(3000)
        except RuntimeError:
            pass  # already deleted via deleteLater

    # ── Class scan ────────────────────────────────────────────────────────────

    def _start_class_scan(self) -> None:
        idx = self._index
        if idx is None or self._thread is not None:
            return  # a running scan re-checks when it finishes
        entries = idx.entries
        if self._scan_cursor >= len(entries):
            return
        jobs: list[ImageEntry] = []
        no_label: list = []
        for e in entries[self._scan_cursor :]:
            if e.classes is None:
                if e.has_label:
                    jobs.append(e)
                else:
                    no_label.append((e, NO_CLASSES))
        self._scan_cursor = len(entries)
        if no_label:
            idx.fill_classes(no_label)
        if not jobs:
            return

        thread = self._thread = QThread()
        worker = self._worker = _ClassScanWorker(jobs)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.batch_ready.connect(self._on_scan_batch)
        worker.finished.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_scan_finished)
        thread.start()

    def _cancel_scan(self) -> None:
        if self._worker is not None:
            self._worker._stop = True

    def _on_scan_batch(self, batch: list) -> None:
        # A batch from a cancelled scan of another index is ignored by
        # fill_classes (its entries are not in this index).
        if self._index is not None and self._index.fill_classes(batch):
            if not self._render_timer.isActive():
                self._render_timer.start()

    def _on_scan_finished(self) -> None:
        self._thread = None
        self._worker = None
        self.refresh()  # entries streamed in meanwhile, or a new index

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _render(self, idx: DatasetIndex) -> None:
        """Rebuild the rows from the index's counters (all O(1) apart from
        one row per class)."""
        total = idx.total
        train = len(idx.train_entries)
        val = len(idx.val_entries)
        ann = idx.annotated_count
        unann = total - ann
        corrupted = idx.corrupted_count

        def pct(n: int) -> int:
            return round(n / total * 100) if total else 0

        self._clear_rows()
        self._add_row(
            "Train/Val Split",
            f"{train} / {val}  ({pct(train)}% / {pct(val)}%)",
        )
        self._add_row("Total Images", str(total))
        self._add_row("Annotated", f"{ann}  ({pct(ann)}%)", "green")
        self._add_row("Unannotated", str(unann), "red" if unann else "neutral")
        self._add_row("Corrupted", str(corrupted), "red" if corrupted else "neutral")
        self._render_classes(idx)

    def _render_classes(self, idx: DatasetIndex) -> None:
        counts = idx.class_counts()
        names = idx.class_names
        pending = idx.classes_pending
        total = idx.total
        status = f"reading labels {round((total - pending) / total * 100)}%" if pending else ""
        self._add_row("CLASSES", status, "neutral", header=True)

        ids = sorted(set(names) | set(counts))
        if not ids:
            self._add_row("none yet", "")
            return
        for cid in ids:
            inst, imgs = counts.get(cid, (0, 0))
            name = names.get(cid)
            if name is None:
                key, color = f"{cid} (not in data.yaml)", "red"
                tip = f"Class id {cid} appears in the labels but data.yaml has no name for it."
            else:
                key, color = f"{cid} {name}", "neutral"
                tip = f"Class {cid} ({name})"
            tip += f"\n{inst} instance(s) in {imgs} of {total} image(s)"
            self._add_row(key, f"{inst}  ·  {imgs} img", color, tooltip=tip)

    def _add_row(
        self,
        key: str,
        value: str,
        color: str = "neutral",
        *,
        tooltip: str | None = None,
        header: bool = False,
    ) -> None:
        row = QHBoxLayout()
        row.setSpacing(4)

        k = QLabel(key if header else f"• {key}")
        k.setObjectName("stat_section" if header else "stat_key")

        color_map = {
            "green": "stat_value_green",
            "yellow": "stat_value_yellow",
            "red": "stat_value_red",
            "neutral": "stat_value",
        }
        v = QLabel(value)
        v.setObjectName(color_map.get(color, "stat_value"))
        v.setAlignment(Qt.AlignmentFlag.AlignRight)
        if tooltip:
            k.setToolTip(tooltip)
            v.setToolTip(tooltip)

        row.addWidget(k)
        row.addStretch()
        row.addWidget(v)

        container = QWidget()
        container.setLayout(row)
        # Insert before the stretch
        self._content_layout.insertWidget(self._content_layout.count() - 1, container)
        self._rows[key] = v

    def _clear_rows(self) -> None:
        while self._content_layout.count() > 1:
            item = self._content_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._rows.clear()

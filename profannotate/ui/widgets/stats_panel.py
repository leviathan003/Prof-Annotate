"""
profannotate/ui/widgets/stats_panel.py
Event-driven dataset statistics panel.

Every number comes from the DatasetIndex's running counters, so a render is
cheap and happens on every `set_index` / `refresh` call (main_window fires
them on load, per streamed chunk and on every save).

The per-class counts come from each image's class histogram in the index.
The index cache supplies the histograms of unchanged labels, the loader
reads the rest once in the background (never for images without a label),
and a save hands the index the new histogram directly, so the panel itself
never reads a label file.

With progress marks (core/collab events) it also shows how many images are
done / in review / skipped / need a fix, and each annotator's marks and
claims.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from profannotate.core.collab.events import CollabState
from profannotate.core.dataset.loader import DatasetIndex

_RENDER_DELAY_MS = 200  # coalesces renders while class batches arrive


class StatsPanel(QFrame):
    # (done, total, what): "labelled" from the index, or "done" from the
    # progress marks of a shared dataset. Feeds the navigation strip.
    progress_changed = Signal(int, int, str)
    # ({status: images}, total) on a shared dataset, None otherwise.
    # Feeds the explorer's status chips.
    status_counts_changed = Signal(object, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("stats_panel")
        self._index: Optional[DatasetIndex] = None
        self._collab: Optional[CollabState] = None
        self._me = ""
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
        self._content_layout.setContentsMargins(10, 4, 10, 8)
        self._content_layout.setSpacing(0)
        self._content_layout.addStretch()

        scroll.setWidget(self._content)
        root_layout.addWidget(scroll)

        self._rows: dict[str, QLabel] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def set_index(self, index: Optional[DatasetIndex]) -> None:
        """Show `index` (a new one, or the same one after it changed)."""
        self._index = index
        if index is None:
            return
        self.refresh()

    def set_collab(self, state: Optional[CollabState], me: str = "") -> None:
        """Show progress marks from `state` (None: none) and re-render."""
        self._collab = state
        self._me = me
        self.refresh()

    def refresh(self) -> None:
        """Re-render from the index's counters now."""
        self._render_timer.stop()
        if self._index is None:
            return
        self._render(self._index)

    def refresh_soon(self) -> None:
        """Re-render shortly; calls in quick succession render once."""
        if not self._render_timer.isActive():
            self._render_timer.start()

    def clear(self) -> None:
        self._render_timer.stop()
        self._index = None
        self._clear_rows()
        self.progress_changed.emit(0, 0, "labelled")
        self.status_counts_changed.emit(None, 0)

    def shutdown(self) -> None:
        self._render_timer.stop()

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
        if self._collab is not None and len(self._collab):
            self._render_progress(self._collab, total)
        self._emit_progress(idx)

    def _emit_progress(self, idx: DatasetIndex) -> None:
        total = idx.total
        if self._collab is not None:
            counts = self._collab.status_counts()
            self.progress_changed.emit(counts.get("done", 0), total, "done")
            self.status_counts_changed.emit(counts, total)
        else:
            self.progress_changed.emit(idx.annotated_count, total, "labelled")
            self.status_counts_changed.emit(None, total)

    def _render_progress(self, state: CollabState, total: int) -> None:
        counts = state.status_counts()
        marked = sum(counts.values())
        self._add_row("PROGRESS", "", "neutral", header=True)
        for status, label, color in (
            ("done", "Done", "green"),
            ("review", "Review", "yellow"),
            ("needs_fix", "Needs fix", "red"),
            ("skip", "Skip", "neutral"),
        ):
            n = counts.get(status, 0)
            if n or status == "done":
                pct = f"  ({round(n / total * 100)}%)" if total else ""
                self._add_row(label, f"{n}{pct}", color if n else "neutral")
        self._add_row("Todo", str(max(0, total - marked)))

        people = state.annotators()
        if not people:
            return
        self._add_row("ANNOTATORS", "", "neutral", header=True)
        for who in sorted(people):
            c = people[who]
            name = f"{who} (me)" if who == self._me else who
            value = f"{c.get('done', 0)} done  ·  {c.get('claimed', 0)} claimed"
            tip = (
                f"{who}: {c.get('done', 0)} done, {c.get('review', 0)} review, "
                f"{c.get('skip', 0)} skip, {c.get('needs_fix', 0)} needs fix; "
                f"{c.get('claimed', 0)} image(s) claimed"
            )
            self._add_row(name, value, "neutral", tooltip=tip)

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
        row.setContentsMargins(0, 3, 0, 3)
        row.setSpacing(8)

        k = QLabel(key)
        k.setObjectName("stat_section" if header else "stat_key")
        # A narrow sidebar clips the label, never the number (the tooltip
        # keeps the whole label).
        k.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        k.setMinimumWidth(40)
        if not tooltip and not header:
            tooltip = key

        color_map = {
            "green": "stat_value_green",
            "yellow": "stat_value_yellow",
            "red": "stat_value_red",
            "neutral": "stat_value",
        }
        v = QLabel(value)
        v.setObjectName(color_map.get(color, "stat_value"))
        v.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        v.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
        if tooltip:
            k.setToolTip(tooltip)
            v.setToolTip(tooltip)

        row.addWidget(k, stretch=1)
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

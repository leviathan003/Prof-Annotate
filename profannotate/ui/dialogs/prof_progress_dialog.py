"""
profannotate/ui/dialogs/prof_progress_dialog.py
Prof. Annotate at work — a frameless modal that shows Prof.'s animated
portrait, an arcane title, and a live log feed of what the background
worker is doing.

Used by every long-running flow: dataset reshuffle, bulk auto-annotation,
dataset indexing, single-image auto-annotation, etc.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from profannotate.ui.dialogs._prof_layout import _screen_metrics
from profannotate.ui.dialogs.prof_dialog import ProfDialog
from profannotate.ui.prof_annotate import PROF_FRAMES
from profannotate.ui.theme import set_state


class ProfProgressDialog(ProfDialog):
    """Live progress popup. Prof. is animated; the caller streams log lines.

    The dialog is intentionally non-cancellable — the surrounding code is
    responsible for aborting the underlying worker if needed.
    """

    def __init__(
        self,
        title: str = "Prof. is at work, Annotator.",
        subtitle: str = "Patience — the best work is never rushed.",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent, width=(640, 360), margins=(22, 22, 22, 22))
        self.body.setSpacing(10)
        self._frame_idx = 0
        self._log_map: dict[str, QLabel] = {}
        self._build_ui(title, subtitle)
        self._start_animation()

    # ── UI ───────────────────────────────────────────────────────────────────

    def _build_ui(self, title: str, subtitle: str) -> None:
        # Prof.'s portrait animates: seed it with the first frame.
        self._portrait = self.portrait_column.findChild(QLabel, "prof_portrait")
        self._portrait.setText(PROF_FRAMES[0])

        self.add_title(title)
        self.add_text(subtitle)

        # ── Log feed (scrollable) ────────────────────────────────────────────
        self._log_frame = QFrame()
        self._log_frame.setObjectName("exec_log_frame")
        self._log_layout = QVBoxLayout(self._log_frame)
        self._log_layout.setContentsMargins(12, 10, 12, 10)
        self._log_layout.setSpacing(3)
        self._log_layout.addStretch(1)  # pushes new entries to the top

        metrics = _screen_metrics(self.screen_metrics_parent())
        self._scroll = self.add_scroll(
            self._log_frame,
            min_height=140,
            max_height=max(160, int(metrics.height * 0.45)),
        )

    # ── Animation ────────────────────────────────────────────────────────────

    def _start_animation(self) -> None:
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._timer.setInterval(600)
        self._timer.timeout.connect(self._tick)
        # Don't start yet — `showEvent` will kick it off, so a dialog that
        # is built but never shown costs zero CPU.

    def showEvent(self, event) -> None:  # noqa: D401
        super().showEvent(event)
        if hasattr(self, "_timer") and not self._timer.isActive():
            self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: D401
        super().hideEvent(event)
        if hasattr(self, "_timer"):
            self._timer.stop()

    def _tick(self) -> None:
        self._frame_idx = (self._frame_idx + 1) % len(PROF_FRAMES)
        self._portrait.setText(PROF_FRAMES[self._frame_idx])

    # ── Log API ──────────────────────────────────────────────────────────────

    def add_log(self, message: str, state: str = "active") -> QLabel:
        """Append a new log entry. Returns the QLabel so the caller can later
        flip its state via `update_log`."""
        lbl = QLabel(message)
        lbl.setObjectName("exec_log_line")
        lbl.setWordWrap(True)
        set_state(lbl, "state", state)
        # Insert above the stretch so newest line is at the bottom of the list.
        self._log_layout.insertWidget(self._log_layout.count() - 1, lbl)
        self._log_map[message] = lbl
        # Auto-scroll to bottom after Qt processes the layout.
        QTimer.singleShot(0, self._scroll_to_bottom)
        return lbl

    def update_log(self, message_or_label, state: str) -> None:
        """Flip the state ("active"/"done"/"error") of an existing log entry.
        Accepts either the original message string or the QLabel returned
        from `add_log`."""
        lbl = (
            self._log_map.get(message_or_label)
            if isinstance(message_or_label, str)
            else message_or_label
        )
        if lbl is None:
            return
        set_state(lbl, "state", state)

    def status(self, message: str, state: str = "active") -> QLabel:
        """Convenience: either add or update the log entry depending on
        whether the message has been seen before."""
        if message in self._log_map:
            self.update_log(message, state)
            return self._log_map[message]
        return self.add_log(message, state)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _scroll_to_bottom(self) -> None:
        bar = self._scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def closeEvent(self, event) -> None:  # noqa: D401
        # Stop the animation when the dialog is dismissed so Qt can GC us.
        if hasattr(self, "_timer"):
            self._timer.stop()
        super().closeEvent(event)

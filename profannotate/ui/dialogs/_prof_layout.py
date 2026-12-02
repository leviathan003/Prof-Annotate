"""
profannotate/ui/dialogs/_prof_layout.py
Shared helpers for Prof.-flavored popups.

Two responsibilities:
 - `screen_aware_size(...)`  — clamp dialog dimensions to the active screen.
 - `build_prof_column(...)`  — Prof.'s portrait with his name under it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

from profannotate.ui.prof_annotate import PROF_PORTRAIT

PORTRAIT_COLUMN_WIDTH = 112  # the portrait and "PROF. / ANNOTATE" under it

# ── Screen sampling ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _ScreenMetrics:
    width: int
    height: int


def _screen_metrics(parent: Optional[QWidget]) -> _ScreenMetrics:
    """Return availableGeometry of the screen `parent` lives on (or the primary
    screen if `parent` is None / not yet placed)."""
    screen = None
    if parent is not None:
        win = parent.window() if parent else None
        if win is not None:
            handle = win.windowHandle()
            if handle is not None:
                screen = handle.screen()
        if screen is None and parent.screen() is not None:
            screen = parent.screen()
    if screen is None:
        app = QApplication.instance()
        if app is not None:
            screen = app.primaryScreen()
    if screen is None:
        # Fallback for headless tests.
        return _ScreenMetrics(width=1280, height=720)
    geom = screen.availableGeometry()
    return _ScreenMetrics(width=geom.width(), height=geom.height())


# ── Adaptive sizing ──────────────────────────────────────────────────────────


def screen_aware_size(
    widget: QWidget,
    *,
    preferred_w: int,
    min_w: int = 320,
    max_w_pct: float = 0.88,
    max_h_pct: float = 0.88,
    parent: Optional[QWidget] = None,
) -> int:
    """Clamp `widget`'s size to a fraction of the active screen.

    - `preferred_w` is the design width on a comfortable display.
    - `min_w` is the floor so the widget never collapses unreadably.
    - `max_w_pct` / `max_h_pct` cap the widget to a percentage of the screen.

    The returned int is the width the caller should apply (already clamped).
    Height is left to layout — caller only gets a maximum-height cap applied.
    """
    metrics = _screen_metrics(parent or widget.parent())
    max_w = max(min_w, int(metrics.width * max_w_pct))
    max_h = max(240, int(metrics.height * max_h_pct))

    chosen_w = max(min_w, min(preferred_w, max_w))
    chosen_min_w = min(min_w, max_w)

    widget.setMinimumWidth(chosen_min_w)
    widget.setMaximumWidth(max_w)
    widget.setMaximumHeight(max_h)
    return chosen_w


# ── Prof. portrait column ────────────────────────────────────────────────────


def build_prof_column(
    parent: Optional[QWidget] = None,
    *,
    name_text: str = "PROF. ANNOTATE",
) -> tuple[QWidget, int]:
    """A fixed-width column: Prof.'s portrait, his name below it.
    Returns `(column_widget, column_width_px)`."""
    del parent  # one portrait at every screen size

    col_widget = QWidget()
    col_widget.setObjectName("prof_column")  # transparent: sits on the dialog's scroll
    col_layout = QVBoxLayout(col_widget)
    col_layout.setContentsMargins(0, 0, 0, 0)
    col_layout.setSpacing(4)

    portrait = QLabel(PROF_PORTRAIT)
    portrait.setObjectName("prof_portrait")
    portrait.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
    portrait.setTextFormat(Qt.TextFormat.PlainText)
    col_layout.addWidget(portrait)

    name = QLabel(name_text.replace(". ", ".\n", 1))  # "PROF." over "ANNOTATE"
    name.setObjectName("prof_name")
    name.setAlignment(Qt.AlignmentFlag.AlignHCenter)
    col_layout.addWidget(name)

    col_layout.addStretch(1)

    col_widget.setFixedWidth(PORTRAIT_COLUMN_WIDTH)
    return col_widget, PORTRAIT_COLUMN_WIDTH

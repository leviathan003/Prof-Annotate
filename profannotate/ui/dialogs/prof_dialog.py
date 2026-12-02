"""
profannotate/ui/dialogs/prof_dialog.py
The base of every dialog in the app (plan 4.1), and Prof.'s message popup.

`ProfDialog` gives a dialog its whole frame: a parent that is never None
(so tiling window managers float it, see _parent.py), the frameless
translucent overlay with Prof.'s scroll border, the screen-aware width, the
small portrait column, and the key handling (Esc rejects, Enter presses the
focused or default button). A subclass only fills `self.body` with its
content, using the builders (`add_title`, `add_text`, `add_scroll_text`,
`add_buttons`) so every dialog looks and behaves the same.

`ProfMessageDialog` is Prof. speaking: a message with a gold primary button
and an optional dim secondary one (the tutorial's intro and outro).
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from profannotate.ui.dialogs._parent import dialog_parent
from profannotate.ui.dialogs._prof_layout import build_prof_column, screen_aware_size

# Button roles → the stylesheet's object names.
_ROLE_STYLE = {
    "primary": "arcane_button",  # gold, Prof.'s default choice
    "secondary": "arcane_button_dim",  # dim, cancel / skip
    "danger": "arcane_button_danger",  # ember, destructive or error acknowledge
    "accent": "primary_button",  # green, a plain primary action
}


class ProfDialog(QDialog):
    """Frameless, modal, parented overlay dialog with Prof.'s portrait.

    Parameters
    ----------
    parent:
        The window it belongs to; None falls back to the active / main window.
    variant:
        "arcane" (gold border) or "error" (ember border).
    width:
        (preferred, minimum) frame width in px, fitted to the screen.
    portrait:
        Show Prof.'s small portrait column on the left.
    portrait_name:
        The name under the portrait.
    margins, spacing:
        The frame's inner margins and the portrait-to-body spacing.
    framed:
        Draw the scroll border; a dialog whose pages carry their own frame
        (the dataset wizard) passes False.
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        variant: str = "arcane",
        width: tuple[int, int] = (620, 340),
        portrait: bool = True,
        portrait_name: str = "PROF. ANNOTATE",
        margins: tuple[int, int, int, int] = (22, 20, 22, 20),
        spacing: int = 18,
        framed: bool = True,
    ) -> None:
        parent = dialog_parent(parent)  # never a parentless (tiled) window
        super().__init__(parent, Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # What window lists and bars show (else the bare app id); subclasses
        # with a heading of their own set it again.
        from profannotate.config.constants import APP_NAME

        self.setWindowTitle(APP_NAME)
        self._focus_target: Optional[QWidget] = None
        self._default_button: Optional[QPushButton] = None
        self._metrics_parent = parent

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.frame = QFrame()
        if not framed:
            self.frame.setObjectName("overlay_dialog_bare")
        else:
            self.frame.setObjectName("overlay_dialog_error" if variant == "error" else "overlay_dialog")
        preferred_w, min_w = width
        self.frame.setMinimumWidth(
            screen_aware_size(self.frame, preferred_w=preferred_w, min_w=min_w, parent=parent)
        )
        row = QHBoxLayout(self.frame)
        row.setContentsMargins(*margins)
        row.setSpacing(spacing)

        self.portrait_column: Optional[QWidget] = None
        if portrait:
            self.portrait_column, _ = build_prof_column(parent, name_text=portrait_name)
            row.addWidget(self.portrait_column)

        self.body = QVBoxLayout()
        self.body.setSpacing(12)
        row.addLayout(self.body, stretch=1)
        outer.addWidget(self.frame, alignment=Qt.AlignmentFlag.AlignCenter)

    # ── Builders ────────────────────────────────────────────────────────────

    def add_title(self, text: str, *, error: bool = False, center: bool = False) -> QLabel:
        label = QLabel(text)
        label.setObjectName("dialog_title_error" if error else "dialog_title")
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter if center else Qt.AlignmentFlag.AlignLeft)
        self.body.addWidget(label)
        return label

    def add_text(
        self,
        text: str,
        *,
        object_name: str = "dialog_body",
        center: bool = False,
        plain: bool = False,
    ) -> QLabel:
        label = QLabel(text)
        label.setObjectName(object_name)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter if center else Qt.AlignmentFlag.AlignLeft)
        if plain:
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.body.addWidget(label)
        return label

    def add_scroll_text(
        self,
        text: str,
        *,
        object_name: str = "dialog_body",
        min_height: int = 110,
        max_height: int = 360,
        plain: bool = False,
        framed: bool = False,
    ) -> QLabel:
        """A long message that scrolls instead of growing past the screen."""
        label = QLabel(text)
        label.setObjectName(object_name)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        label.setMinimumWidth(200)
        if plain:
            label.setTextFormat(Qt.TextFormat.PlainText)
        label.setContentsMargins(*((14, 12, 14, 12) if framed else (0, 4, 0, 4)))
        scroll = self.add_scroll(label, min_height=min_height, max_height=max_height)
        if framed:
            box = QFrame()
            box.setObjectName("prof_speech_frame")
            layout = QVBoxLayout(box)
            layout.setContentsMargins(0, 0, 0, 0)
            self.body.removeWidget(scroll)
            layout.addWidget(scroll)
            self.body.addWidget(box, stretch=1)
        return label

    def add_scroll(
        self, widget: QWidget, *, min_height: int = 110, max_height: int = 360
    ) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setObjectName("prof_speech_scroll")
        scroll.setWidget(widget)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setMinimumHeight(min_height)
        scroll.setMaximumHeight(max_height)
        self.body.addWidget(scroll, stretch=1)
        return scroll

    def add_buttons(
        self,
        buttons: Iterable[tuple[str, str, Callable[[], object]]],
        *,
        center: bool = False,
    ) -> list[QPushButton]:
        """A right-aligned (or centred) row of (text, role, slot) buttons.
        The first "primary", "danger" or "accent" button is the default one:
        Enter presses it and it has the focus when the dialog opens."""
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addStretch(1)
        made: list[QPushButton] = []
        for text, role, slot in buttons:
            btn = QPushButton(text)
            btn.setObjectName(_ROLE_STYLE.get(role, "arcane_button_dim"))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, s=slot: s())
            is_default = role != "secondary" and self._default_button is None
            btn.setDefault(is_default)
            btn.setAutoDefault(is_default)
            if is_default:
                self._default_button = btn
                self._focus_target = btn
            row.addWidget(btn)
            made.append(btn)
        if center:
            row.addStretch(1)
        self.body.addLayout(row)
        return made

    def set_focus_target(self, widget: Optional[QWidget]) -> None:
        self._focus_target = widget

    def screen_metrics_parent(self) -> Optional[QWidget]:
        """The window the dialog sizes itself against."""
        return self._metrics_parent

    # ── Keys and focus ──────────────────────────────────────────────────────

    def on_escape(self) -> None:
        self.reject()

    def on_enter(self) -> None:
        """Press the focused button, else the default one (as QDialog does)."""
        focused = self.focusWidget()
        if isinstance(focused, QPushButton) and focused.isEnabled():
            focused.click()
            return
        default = self._default_button or next(
            (b for b in self.findChildren(QPushButton) if b.isDefault() and b.isVisible()), None
        )
        if default is not None and default.isEnabled():
            default.click()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.on_escape()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.on_enter()
            return
        super().keyPressEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        # The default choice has the focus, so Enter takes it and the
        # annotator sees which one it is.
        if self._focus_target is not None:
            self._focus_target.setFocus(Qt.FocusReason.OtherFocusReason)


class ProfMessageDialog(ProfDialog):
    """Prof. speaks: `message` with a gold primary button and an optional dim
    secondary one. The callbacks run before the dialog accepts / rejects."""

    def __init__(
        self,
        message: str,
        title: str = "Prof. Annotate",
        primary_label: str = "> Continue",
        primary_callback: Optional[Callable[[], None]] = None,
        secondary_label: Optional[str] = None,
        secondary_callback: Optional[Callable[[], None]] = None,
        step_text: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent, width=(720, 360), portrait_name=title.upper(), spacing=20)
        self.body.setSpacing(10)
        self._primary_cb = primary_callback
        self._secondary_cb = secondary_callback
        if step_text:
            self.add_text(step_text.upper(), object_name="prof_step_counter")
        self.add_scroll_text(
            message, object_name="prof_speech", min_height=140, max_height=320, plain=True, framed=True
        )
        buttons = []
        if secondary_label:
            buttons.append((secondary_label, "secondary", self._on_secondary))
        buttons.append((primary_label, "primary", self._on_primary))
        self.add_buttons(buttons)

    def _on_primary(self) -> None:
        if self._primary_cb is not None:
            self._primary_cb()
        self.accept()

    def _on_secondary(self) -> None:
        if self._secondary_cb is not None:
            self._secondary_cb()
        self.reject()

    def on_escape(self) -> None:
        self._on_secondary()

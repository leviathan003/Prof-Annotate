"""
profannotate/ui/widgets/tool_strip.py
The slim strip above the canvas (plan 4.1): which modalities are shown,
the drawing tools, auto-annotate, undo/redo and save.

It only reflects and requests; the canvas and the controllers act. Its tool
buttons mirror the canvas's draw mode through `set_draw_mode`, so B/K/S on
the keyboard and a click here stay in step.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QToolButton, QWidget

from profannotate.config import shortcuts as SC
from profannotate.ui.theme import icons

# (mode, label, icon, shortcut action)
TOOLS: tuple[tuple[str, str, str, str], ...] = (
    ("bbox", "Box", "bbox", "draw.bbox"),
    ("kpts", "Keypoints", "keypoints", "draw.kpts"),
    ("seg", "Mask", "mask", "draw.seg"),
)


def _tip(text: str, action: str) -> str:
    sc = SC.BY_ACTION.get(action)
    return f"{text}  ({SC.keys_text(sc)})" if sc else text


def _separator() -> QFrame:
    sep = QFrame()
    sep.setObjectName("tool_sep")
    sep.setFrameShape(QFrame.Shape.NoFrame)
    return sep


def _button(icon: str, text: str, tooltip: str, *, checkable: bool = False) -> QToolButton:
    btn = QToolButton()
    btn.setObjectName("tool_button")
    btn.setIcon(icons.icon(icon, checked="accent"))
    btn.setText(text)
    btn.setToolTip(tooltip)
    btn.setCheckable(checkable)
    btn.setAutoRaise(True)
    # Icons only: the strip has to fit a laptop's canvas column; the
    # tooltips name each tool and its key.
    btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
    btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # clicks leave focus on the canvas
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    return btn


class ToolStrip(QFrame):
    tool_requested = Signal(str)  # "bbox" | "kpts" | "seg": toggle that mode
    auto_requested = Signal()
    undo_requested = Signal()
    redo_requested = Signal()
    save_requested = Signal()

    def __init__(self, modality_selector: QWidget, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("tool_strip")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 2)
        layout.setSpacing(2)

        modality_selector.setToolTip("Which annotations are shown")
        layout.addWidget(modality_selector)
        layout.addWidget(_separator())

        self.tool_buttons: dict[str, QToolButton] = {}
        for mode, text, icon, action in TOOLS:
            btn = _button(icon, text, _tip(f"Draw {text.lower()}", action), checkable=True)
            # The canvas decides whether the mode can start (a mask needs a
            # selected box); set_draw_mode puts the button right afterwards.
            btn.clicked.connect(lambda _c=False, m=mode: self._on_tool_clicked(m))
            layout.addWidget(btn)
            self.tool_buttons[mode] = btn
        layout.addWidget(_separator())

        self.auto_btn = _button("auto", "Auto", _tip("Auto-annotate this image", "annotate.auto"))
        self.auto_btn.clicked.connect(self.auto_requested)
        layout.addWidget(self.auto_btn)
        layout.addStretch(1)

        self.undo_btn = _button("undo", "", _tip("Undo", "edit.undo"))
        self.redo_btn = _button("redo", "", _tip("Redo", "edit.redo"))
        self.save_btn = _button("save", "Save", _tip("Save the label", "annotation.save"))
        self.undo_btn.clicked.connect(self.undo_requested)
        self.redo_btn.clicked.connect(self.redo_requested)
        self.save_btn.clicked.connect(self.save_requested)
        for btn in (self.undo_btn, self.redo_btn, self.save_btn):
            layout.addWidget(btn)
        self._mode = ""

    def _on_tool_clicked(self, mode: str) -> None:
        # Undo the button's own toggle; the canvas's answer sets it.
        self.set_draw_mode(self._mode)
        self.tool_requested.emit(mode)

    def set_draw_mode(self, mode: str) -> None:
        """Check the button of the canvas's draw mode ("" for none)."""
        self._mode = mode or ""
        for m, btn in self.tool_buttons.items():
            btn.setChecked(m == self._mode)

    def draw_mode(self) -> str:
        return self._mode

    def set_tool_enabled(self, mode: str, enabled: bool) -> None:
        btn = self.tool_buttons.get(mode)
        if btn is not None:
            btn.setEnabled(enabled)

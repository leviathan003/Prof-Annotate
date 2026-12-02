"""
profannotate/ui/theme/icons.py
The bundled SVG line icons (assets/icons/ui/*.svg), tinted with theme tokens.

Each SVG strokes with `currentColor`; `icon()` substitutes a token colour per
QIcon mode, renders through QSvgRenderer (QtSvg, no image-format plugin
needed in the packaged binary) and caches the result.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QIconEngine, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from profannotate.config.constants import ICONS_DIR
from profannotate.ui.theme import tokens

UI_ICONS_DIR = ICONS_DIR / "ui"


def icon_path(name: str) -> Path:
    return UI_ICONS_DIR / f"{name}.svg"


def available() -> list[str]:
    return sorted(p.stem for p in UI_ICONS_DIR.glob("*.svg"))


@lru_cache(maxsize=None)
def _svg(name: str) -> str:
    path = icon_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"no UI icon named {name!r} ({path})")
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=512)
def pixmap(name: str, color: str = "text_soft", px: int = 16) -> QPixmap:
    """Icon `name` drawn `px` device pixels square in colour token `color`."""
    data = QByteArray(_svg(name).replace("currentColor", tokens.color(color)).encode("utf-8"))
    renderer = QSvgRenderer(data)
    out = QPixmap(QSize(px, px))
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter)
    painter.end()
    return out


class _TintedSvgEngine(QIconEngine):
    """Renders icon `name` in the token colour for a mode and state only
    when Qt first asks for it (most icons are only ever drawn in one or two
    of their eight mode/state combinations, at one size)."""

    def __init__(self, name: str, colors: dict) -> None:
        super().__init__()
        self._name = name
        self._colors = colors  # (QIcon.Mode, QIcon.State) -> colour token

    def _pixmap(self, size: QSize, mode, state, scale: float = 1.0) -> QPixmap:
        px = max(1, round(max(size.width(), size.height()) * scale))
        out = QPixmap(pixmap(self._name, self._colors[(mode, state)], px))
        out.setDevicePixelRatio(scale)
        return out

    def pixmap(self, size, mode, state):  # noqa: D401 - Qt override
        return self._pixmap(size, mode, state)

    def scaledPixmap(self, size, mode, state, scale):  # noqa: N802 - Qt override
        return self._pixmap(size, mode, state, scale)

    def paint(self, painter, rect, mode, state) -> None:  # noqa: D401 - Qt override
        scale = painter.device().devicePixelRatioF() if painter.device() else 1.0
        painter.drawPixmap(rect, self._pixmap(rect.size(), mode, state, scale))

    def clone(self):  # noqa: D401 - Qt override
        twin = _TintedSvgEngine(self._name, self._colors)
        _ENGINES.append(twin)  # Qt owns it; Python must not collect it first
        return twin


_ENGINES: list = []  # the icons' engines stay referenced from Python as well


@lru_cache(maxsize=256)
def icon(
    name: str,
    color: str = "text_soft",
    active: str = "text_strong",
    checked: str | None = None,
    disabled: str = "text_disabled",
) -> QIcon:
    """A QIcon for `name`: `color` normally, `active` on hover/focus,
    `checked` (default `active`) for a checked button, `disabled` greyed.
    Pixmaps are rendered lazily, per size and device pixel ratio."""
    _svg(name)  # fail now on an unknown icon, not at first paint
    on = checked or active
    colors = {}
    for mode, off_color, on_color in (
        (QIcon.Mode.Normal, color, on),
        (QIcon.Mode.Active, active, on),
        (QIcon.Mode.Selected, active, on),
        (QIcon.Mode.Disabled, disabled, disabled),
    ):
        colors[(mode, QIcon.State.Off)] = off_color
        colors[(mode, QIcon.State.On)] = on_color
    engine = _TintedSvgEngine(name, colors)
    _ENGINES.append(engine)
    return QIcon(engine)

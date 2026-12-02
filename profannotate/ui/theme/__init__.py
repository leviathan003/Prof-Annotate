"""
profannotate/ui/theme
The look of the app in one place (plan 4.1): design tokens (tokens.py), the
stylesheet rendered from assets/styles/theme.qss.tmpl, and the bundled SVG
line icons (icons.py).

`render_stylesheet(scale)` fills the template's `{{kind.name}}` placeholders
from the tokens. Font sizes come from the type scale multiplied by the UI
scale, here and nowhere else (this replaced the regex that rewrote every
`font-size` of the old dark_theme.qss).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from profannotate.ui.theme import tokens

TEMPLATE_NAME = "theme.qss.tmpl"

# {{color.gold}} {{space.md}} {{radius.sm}} {{font.body}} {{rgba.overlay_wash}} {{family.stack}}
_PLACEHOLDER = re.compile(r"\{\{\s*([a-z]+)\.([a-z_0-9]+)\s*\}\}")


def template_path() -> Path:
    from profannotate.config.constants import STYLES_DIR

    return STYLES_DIR / TEMPLATE_NAME


def render_stylesheet(scale: float = 1.0, template: Optional[str] = None) -> str:
    """The app stylesheet at UI scale `scale`. Raises ValueError on a
    placeholder that names no token, so a typo can't ship silently."""
    text = template if template is not None else template_path().read_text(encoding="utf-8")

    def _value(match: "re.Match[str]") -> str:
        kind, name = match.group(1), match.group(2)
        try:
            if kind == "color":
                return tokens.color(name)
            if kind == "space":
                return str(tokens.SPACING[name])
            if kind == "radius":
                return str(tokens.RADII[name])
            if kind == "font":
                return str(tokens.font_px(name, scale))
            if kind == "rgba":
                return tokens.rgba(getattr(tokens, name.upper()))
            if kind == "family" and name == "stack":
                return tokens.FONT_STACK
        except (KeyError, AttributeError):
            pass
        raise ValueError(f"unknown theme token {{{{{kind}.{name}}}}}")

    out = _PLACEHOLDER.sub(_value, text)
    if "{{" in out or "}}" in out:
        raise ValueError("malformed theme placeholder left in the stylesheet")
    return out


def apply_theme(app, scale: float = 1.0) -> None:
    """Render the stylesheet and install it on the QApplication."""
    app.setStyleSheet(render_stylesheet(scale))


def repolish(widget) -> None:
    """Re-evaluate the stylesheet for `widget` after a dynamic property
    changed (QSS selectors like [state="error"] are matched at polish time)."""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def set_state(widget, prop: str, value: str) -> None:
    """Set dynamic property `prop` (styled by the template) and repolish,
    only when it changed."""
    if widget.property(prop) != value:
        widget.setProperty(prop, value)
        repolish(widget)

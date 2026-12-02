"""Design tokens, the stylesheet template and the bundled icons (plan 4.1)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import profannotate
from profannotate.ui import theme
from profannotate.ui.theme import tokens

PKG = Path(profannotate.__file__).parent
TOKENS_FILE = PKG / "ui" / "theme" / "tokens.py"
HEX = re.compile(r"#[0-9A-Fa-f]{6}\b")


def test_every_colour_token_is_a_hex_colour() -> None:
    for name, value in {**tokens.COLORS, **dict(enumerate(tokens.INSTANCE_PALETTE))}.items():
        assert re.fullmatch(r"#[0-9A-F]{6}", value), (name, value)


def test_no_hex_colour_outside_the_tokens() -> None:
    """Colours are read from the tokens; a literal elsewhere is a regression."""
    hits = [
        f"{py.relative_to(PKG.parent)}:{n}"
        for py in sorted(PKG.rglob("*.py"))
        if py != TOKENS_FILE
        for n, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1)
        if HEX.search(line)
    ]
    assert hits == []


def test_no_inline_stylesheets() -> None:
    """Widgets are styled by object name and dynamic properties in the
    template, never with setStyleSheet (the app sets it once, in theme)."""
    hits = [
        f"{py.relative_to(PKG.parent)}:{n}"
        for py in sorted(PKG.rglob("*.py"))
        if py.parent.name != "theme"
        for n, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1)
        if ".setStyleSheet(" in line
    ]
    assert hits == []


def test_the_template_renders_completely() -> None:
    css = theme.render_stylesheet(1.0)
    assert "{{" not in css and "}}" not in css
    assert tokens.color("gold") in css
    assert HEX.search(theme.template_path().read_text(encoding="utf-8")) is None, (
        "the template refers to colour tokens, never to a literal"
    )


def test_font_sizes_follow_the_ui_scale() -> None:
    template = "a { font-size: {{font.body}}px; } b { font-size: {{font.micro}}px; }"
    assert theme.render_stylesheet(1.0, template) == "a { font-size: 12px; } b { font-size: 9px; }"
    assert theme.render_stylesheet(2.0, template) == "a { font-size: 24px; } b { font-size: 18px; }"
    small = theme.render_stylesheet(0.5, template)
    assert "font-size: 8px" in small  # never below MIN_FONT_PX


@pytest.mark.parametrize(
    "bad", ["{{color.no_such_colour}}", "{{space.huge}}", "{{nope.gold}}", "{{color.gold"]
)
def test_an_unknown_or_broken_placeholder_fails_loudly(bad) -> None:
    with pytest.raises(ValueError):
        theme.render_stylesheet(1.0, f"a {{ color: {bad}; }}")


def test_every_template_object_name_is_used_by_the_app() -> None:
    """A selector for a name no widget has is dead styling."""
    css = theme.template_path().read_text(encoding="utf-8")
    names = set(re.findall(r"#([a-z_]+)", css))
    source = "\n".join(py.read_text(encoding="utf-8") for py in PKG.rglob("*.py"))
    unused = sorted(n for n in names if f'"{n}"' not in source)
    assert unused == []


def test_dynamic_state_is_applied(qtbot) -> None:
    from PySide6.QtWidgets import QLabel

    label = QLabel("x")
    qtbot.addWidget(label)
    theme.set_state(label, "state", "bad")
    assert label.property("state") == "bad"


# ── Icons ────────────────────────────────────────────────────────────────────

USED_ICONS = {
    "plus", "folder", "book", "keyboard", "settings", "help",  # top bar
    "bbox", "keypoints", "mask", "auto", "undo", "redo", "save",  # tool strip
    "chevron-left", "chevron-right", "chevron-down", "skip-forward",  # nav / workshop
    "list", "file-code", "braces", "history", "branch", "image",  # inspector, empty states
}  # fmt: skip


def test_the_icons_the_ui_uses_are_bundled() -> None:
    from profannotate.ui.theme import icons

    assert USED_ICONS <= set(icons.available())


def test_every_bundled_icon_is_a_valid_tintable_svg(qtbot) -> None:
    from PySide6.QtCore import QByteArray
    from PySide6.QtSvg import QSvgRenderer

    from profannotate.ui.theme import icons

    for name in icons.available():
        text = icons.icon_path(name).read_text(encoding="utf-8")
        assert "currentColor" in text and HEX.search(text) is None, name
        assert QSvgRenderer(QByteArray(text.encode())).isValid(), name
        pm = icons.pixmap(name, "gold", 24)
        assert not pm.isNull() and pm.width() == 24
        assert not icons.icon(name).isNull()


def test_an_unknown_icon_is_an_error() -> None:
    from profannotate.ui.theme import icons

    with pytest.raises(FileNotFoundError):
        icons._svg("no-such-icon")

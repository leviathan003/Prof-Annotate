"""
profannotate/ui/theme/tokens.py
Design tokens: the one place the app's colours, spacing, radii and type
sizes are written down (plan 4.1).

The stylesheet template (assets/styles/theme.qss.tmpl) refers to them as
`{{color.gold}}`, `{{space.md}}`, `{{radius.sm}}` and `{{font.body}}`; Python
code reads them through `color()` and the dicts below. No other module holds
a hex colour literal (tests/ui/test_theme.py checks the source).

Plain Python on purpose: config and core code may import it without Qt.
"""

from __future__ import annotations

from types import MappingProxyType

# ── Colours ──────────────────────────────────────────────────────────────────
# Grouped by role. Prof. gold, violet and teal stay the accents of the
# arcane surfaces (dialogs, splash, tutorial, workshop); the terminal green
# marks the primary action and "done".
_COLORS = {
    # Surfaces, darkest first
    "abyss": "#04020A",  # Prof.'s feed well
    "night": "#07050D",  # Prof.'s speech frame, splash
    # The neutrals lean faintly violet, toward Prof.'s palette.
    "bg_sunken": "#08080A",  # canvas, status bar
    "editor": "#09090C",  # text editors
    "chrome": "#0A0A0D",  # top bar, section headers, strips
    "bg": "#0D0D10",  # window
    "surface": "#0F0F13",  # panels, inputs
    "surface_alt": "#131317",  # alternate rows, tabs, popups
    "surface_raised": "#17171C",  # buttons
    "surface_hover": "#1F1F26",
    "scroll_bg": "#0F0A18",  # Prof.'s dialog parchment
    # Lines
    "border": "#1C1C23",
    "border_strong": "#2E2E38",
    "border_hover": "#4A4A57",
    # Text, brightest first
    "text_strong": "#FFFFFF",
    "text": "#E8E8EE",
    "text_soft": "#D0D0D8",
    "text_muted": "#9A9AA6",
    "text_dim": "#767682",
    "text_disabled": "#4E4E58",
    # Selection
    "selection": "#264F78",
    "selection_row": "#1C2D1C",
    # Semantic
    "accent": "#00FF88",
    "accent_soft": "#66FFAA",
    "accent_muted": "#1F8F5A",  # checked but locked (a required choice)
    "accent_bg": "#0A1A0F",
    "accent_bg_hover": "#0D2214",
    "success": "#00FF88",
    "warning": "#FFD700",
    "warning_bg": "#1A1A00",
    "warning_line": "#5A5A00",
    "danger": "#FF4444",
    "danger_soft": "#FF7777",
    "danger_bg": "#1A0000",
    "info": "#00CFFF",
    "info_dim": "#0099CC",
    "orange": "#FF9C33",
    # Prof. Annotate
    "gold": "#D4AF37",
    "gold_bright": "#FFE166",
    "gold_dim": "#8A7128",
    "gold_faint": "#6A5520",
    "gold_bg": "#1A1208",
    "gold_line": "#2A2418",
    "violet": "#9D4EDD",
    "violet_soft": "#BD7EFE",
    "violet_deep": "#3A1A55",
    "violet_ink": "#2A1340",
    "violet_feed": "#6A4090",
    "teal": "#00CFA0",
    "parchment": "#E8D5A0",
    "ink": "#1A0F22",
    "shadow": "#08040C",
    "ember": "#FF6644",
    "ember_soft": "#FF8866",
    "ember_bg": "#180A0A",
    # Annotation overlays
    "bbox": "#00CFFF",
    "keypoint": "#FFD700",
    "skeleton": "#FF8800",
    "mask": "#CC44FF",
    "diff_old": "#FF4444",
    "diff_new": "#00FF88",
    "handle": "#FFFFFF",
    "handle_outline": "#000000",
    "label_text": "#FFFFFF",
    "muted_mark": "#787878",
    # Explorer rows and status chips
    "status_annotated": "#00FF88",
    "status_partial": "#FFD700",
    "status_unannotated": "#FF4444",
    "status_group": "#E0E0E0",
    "status_todo": "#9A9A9A",
    "status_done": "#00FF88",
    "status_review": "#B48CFF",
    "status_skip": "#7A7A7A",
    "status_needs_fix": "#FF9F43",
    # Code highlighting (data.yaml, label JSON)
    "syntax_key": "#9CDCFE",
    "syntax_string": "#CE9178",
    "syntax_number": "#B5CEA8",
    "syntax_keyword": "#569CD6",
    "syntax_comment": "#6A9955",
    "syntax_punct": "#FFD700",
}
COLORS = MappingProxyType(_COLORS)

# Per-class colours, cycled for class ids past the end.
INSTANCE_PALETTE: tuple[str, ...] = (
    "#00CFFF",
    "#FF6B6B",
    "#FFD700",
    "#00FF88",
    "#CC44FF",
    "#FF8800",
    "#00FFFF",
    "#FF44AA",
    "#88FF00",
    "#4488FF",
    "#FF4444",
    "#44FFAA",
    "#FFAA44",
    "#AA44FF",
    "#44AAFF",
)

# RGBA washes (QSS rgba() and QColor(r, g, b, a)).
OVERLAY_WASH: tuple[int, int, int, int] = (4, 2, 8, 210)  # behind overlays and the tutorial
LABEL_PLATE: tuple[int, int, int, int] = (0, 0, 0, 180)  # behind text drawn on the image

# ── Spacing, radii, type scale (px at 100 % UI scale) ────────────────────────
SPACING = MappingProxyType({"xxs": 2, "xs": 4, "sm": 6, "md": 8, "lg": 12, "xl": 16, "xxl": 22})
RADII = MappingProxyType({"none": 0, "sm": 2, "md": 4, "lg": 6, "pill": 9})
FONT_PX = MappingProxyType(
    {
        "micro": 9,
        "caption": 10,
        "small": 11,
        "body": 12,
        "title": 14,
        "heading": 16,
        "display": 26,
    }
)
FONT_STACK = '"Ubuntu Sans Mono", "Cascadia Code", "JetBrains Mono", "Consolas", "Courier New", monospace'
MIN_FONT_PX = 8

# Icon sizes (px) for the tool strip, top bar and nav strip.
ICON_PX = MappingProxyType({"sm": 14, "md": 16, "lg": 20})


def color(name: str) -> str:
    """The hex value of colour token `name` (KeyError for an unknown one)."""
    return _COLORS[name]


def rgba(rgba_tuple: tuple[int, int, int, int]) -> str:
    r, g, b, a = rgba_tuple
    return f"rgba({r}, {g}, {b}, {a})"


def font_px(name: str, scale: float = 1.0) -> int:
    """Type-scale entry `name` at UI scale `scale`, never below MIN_FONT_PX."""
    return max(MIN_FONT_PX, round(FONT_PX[name] * scale))

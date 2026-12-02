"""
profannotate/ui/prof_annotate.py
The arcane mascot of Prof Annotate — Prof. Annotate.

Pixel-art portrait + voice lines + colour tokens + presence manager
for every surface Prof. inhabits (splash, tutorial, alerts, his workshop).
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from profannotate.ui.theme import tokens as _tokens

# ── Colour tokens (arcane palette) ───────────────────────────────────────────
# Aliases of the design tokens (profannotate/ui/theme/tokens.py).
PROF_GOLD = _tokens.color("gold")
PROF_GOLD_DIM = _tokens.color("gold_dim")
PROF_VIOLET = _tokens.color("violet")
PROF_VIOLET_DEEP = _tokens.color("violet_deep")
PROF_TEAL = _tokens.color("teal")
PROF_PARCHMENT = _tokens.color("parchment")
PROF_INK = _tokens.color("ink")
PROF_SHADOW = _tokens.color("shadow")

# ── ASCII pixel-art portrait ─────────────────────────────────────────────────
# Rendered in a monospace label. Prof. wears this one portrait everywhere:
# dialogs, splash, tutorial and his workshop (the larger ones were dropped,
# the small one reads best at every size).
PROF_PORTRAIT = r"""
  ▐█▌
 ▐███▌
 ░◉  ◉░
 ░╰──╯░
 █████
▐▌╔══╗▐▌
▐▌╚══╝▐▌
""".strip("\n")


# ── Prof.'s voice ────────────────────────────────────────────────────────────
# Reusable lines for the rest of the app to draw on. Tone: arcane, wise,
# slightly theatrical. Always addresses the user as "Annotator".

GREETINGS: list[str] = [
    "Ah, Annotator — you return to the workshop.",
    "The runes are ready, Annotator. Shall we begin?",
    "I sensed your arrival, Annotator. The dataset awaits.",
]

FAREWELLS: list[str] = [
    "Until the next annotation, Annotator.",
    "The labels are sealed. Rest well, Annotator.",
]

SPLASH_LINES: list[str] = [
    "✦ GPL V2 ✦",
    "An arcane workbench for those who tame raw data.",
    "I am Prof. Annotate — your guide through the labelling craft.",
]

TUTORIAL_INTRO = (
    "Welcome, Annotator. I am Prof. Annotate — keeper of bounding "
    "boxes, weaver of keypoints, and conjurer of masks.\n\n"
    "Shall I walk you through the workshop? Skip if you already "
    "know the craft."
)

TUTORIAL_OUTRO = (
    "The tour is concluded, Annotator. The dataset is yours to shape.\n\n"
    "Should you ever forget a binding, the Keys button in the top bar "
    "opens the tome of every one."
)


# ── Animation frames for Prof.'s workshop ────────────────────────────────────
# Four subtly different portraits cycled in the workshop section so Prof.
# appears alive — blinking, focusing, casting. Every line is the same width.

PROF_FRAMES: list[str] = [
    # A — normal
    r"""
  ▐█▌
 ▐███▌
 ░◉  ◉░
 ░╰──╯░
 █████
▐▌╔══╗▐▌
▐▌╚══╝▐▌
""".strip("\n"),
    # B — looking up
    r"""
  ▐█▌
 ▐███▌
 ░◔  ◔░
 ░╰──╯░
 █████
▐▌╔══╗▐▌
▐▌╚══╝▐▌
""".strip("\n"),
    # C — focused
    r"""
  ▐█▌
 ▐███▌
 ░◎  ◎░
 ░╰──╯░
 █████
▐▌╔══╗▐▌
▐▌╚══╝▐▌
""".strip("\n"),
    # D — blinking
    r"""
  ▐█▌
 ▐███▌
 ░─  ─░
 ░╰──╯░
 █████
▐▌╔══╗▐▌
▐▌╚══╝▐▌
""".strip("\n"),
]

# Status lines Prof. cycles through while he "works".
PROF_TASKS: list[str] = [
    "Tracing keypoints…",
    "Drawing wards of containment…",
    "Sealing the segmentation mask…",
    "Whispering to the data.yaml…",
    "Aligning the skeleton…",
    "Polishing label files…",
    "Consulting ancient annotations…",
    "Reading between the pixels…",
    "Charting class boundaries…",
    "Inscribing the keypoints…",
]

# Glyphs scrolled across the work-feed to convey arcane activity.
PROF_GLYPHS: str = "◆◇◈⚡✦✧⟁◉⊙⊕⊗⊘∴∵·"


# ── Presence manager ─────────────────────────────────────────────────────────
# Tracks whether Prof. is currently in his workshop section or has been
# "summoned" by a popup. Reference-counted so nested dialogs are safe.


class _ProfPresence(QObject):
    """Singleton coordinator. Emits `visibility_changed(True)` when Prof.
    returns to the workshop and `visibility_changed(False)` when he is
    summoned by a popup."""

    visibility_changed = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self._away_count = 0

    def summon(self) -> None:
        """A popup is taking Prof. — hide him from the workshop."""
        was_present = self._away_count == 0
        self._away_count += 1
        if was_present:
            self.visibility_changed.emit(False)

    def release(self) -> None:
        """The popup is done — Prof. may return to the workshop."""
        if self._away_count == 0:
            return
        self._away_count -= 1
        if self._away_count == 0:
            self.visibility_changed.emit(True)

    def force_reset(self) -> None:
        """Coerce Prof. back to the workshop unconditionally. Last-resort
        recovery if presence ever gets stuck (should not normally be needed —
        the dialog watcher uses three independent release triggers)."""
        was_absent = self._away_count > 0
        self._away_count = 0
        if was_absent:
            self.visibility_changed.emit(True)

    @property
    def is_in_workshop(self) -> bool:
        return self._away_count == 0


_PRESENCE = _ProfPresence()


def presence() -> _ProfPresence:
    """Return the module-level singleton."""
    return _PRESENCE

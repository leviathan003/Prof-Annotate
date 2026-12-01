"""
profannotate/config/shortcuts.py
The shortcut registry: every key binding, its action id and its label.

- `window` shortcuts become QShortcuts on the main window; the window maps
  each action id to its handler (`MainWindow._shortcut_handlers`) and a test
  checks none is missing.
- `canvas` shortcuts are read by the canvas's key handler through
  `canvas_actions(event)`, because they depend on what is selected (arrow
  keys nudge a selected point, otherwise they change image).
- `mouse` entries are documentation only.

The keybindings dialog lists `SHORTCUT_GROUPS`, built from the same table, so
the dialog can't drift from the bindings. Never hard-code a key elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QKeyCombination, Qt
from PySide6.QtGui import QKeySequence


@dataclass(frozen=True)
class Shortcut:
    action: str
    label: str
    group: str
    keys: tuple[str, ...]  # QKeySequence text ("Ctrl+O"), or a mouse gesture
    scope: str = "window"  # "window" | "canvas" | "mouse"
    hint: str = ""  # dialog text when the keys alone would mislead


_D, _M, _N, _E, _V = "Dataset", "Drawing Modes", "Navigation", "Selection & Editing", "View Toggles"
_C = "Progress & Collaboration"

SHORTCUTS: tuple[Shortcut, ...] = (
    # Dataset
    Shortcut("dataset.create", "Create New Dataset", _D, ("Ctrl+Shift+N",)),
    Shortcut("dataset.open", "Open Dataset Folder", _D, ("Ctrl+O",)),
    Shortcut("dataset.open_image", "Open Single Image", _D, ("Ctrl+F",)),
    Shortcut("annotation.save", "Save Annotation", _D, ("Ctrl+S",)),
    Shortcut("edit.undo", "Undo", _D, ("Ctrl+Z",), "canvas"),
    Shortcut("edit.redo", "Redo", _D, ("Ctrl+Shift+Z",), "canvas"),
    Shortcut("dataset.bulk_kpt", "Bulk Keypoint Removal", _D, ("Ctrl+Del",)),
    Shortcut(
        "dataset.materialize", "Create Empty Label Files (for training)", _D, ("Ctrl+Shift+M",)
    ),
    Shortcut("dataset.export", "Export for Training (data.local.yaml)", _D, ("Ctrl+Shift+E",)),
    Shortcut("dataset.link_images", "Link the Images Folder", _D, ("Ctrl+Shift+L",)),
    Shortcut("app.settings", "Settings", _D, ("Ctrl+,",)),
    # Drawing modes
    Shortcut("draw.bbox", "Draw BBox", _M, ("B",), "canvas"),
    Shortcut("draw.kpts", "Draw Keypoints (bbox first)", _M, ("K",), "canvas"),
    Shortcut("draw.seg", "Draw Segmentation (bbox first)", _M, ("S",), "canvas"),
    Shortcut("annotate.auto", "Auto-annotate Current Image", _M, ("Ctrl+Shift+A", "Ctrl+Y"), "canvas"),
    Shortcut("draw.seg_close", "Close Segmentation Mask", _M, ("Double-click",), "mouse"),
    Shortcut("draw.kpt_skip", "Skip Current Keypoint", _M, ("Right-click",), "mouse"),
    Shortcut(
        "draw.seg_undo_point", "Undo Last Segmentation Point", _M, ("Ctrl+Z",), "mouse",
        hint="Ctrl+Z (in S mode)",
    ),
    # Navigation
    Shortcut("nav.next", "Next Image", _N, ("D", "Right"), "canvas"),
    Shortcut("nav.prev", "Previous Image", _N, ("A", "Left"), "canvas"),
    Shortcut("explorer.filter", "Filter Images in Explorer", _N, ("Ctrl+P",)),
    Shortcut("view.pan", "Pan Canvas", _N, ("Middle Mouse",), "mouse"),
    Shortcut("view.zoom", "Zoom Canvas", _N, ("Scroll Wheel",), "mouse"),
    # Selection & editing
    Shortcut("edit.select", "Select Annotation", _E, ("Left Click",), "mouse"),
    Shortcut("edit.nudge", "Nudge Selected Point", _E, ("Up", "Down", "Left", "Right"), "canvas",
             hint="Arrow Keys"),
    Shortcut("edit.delete", "Delete Selected Point / Instance", _E, ("Del",), "canvas"),
    Shortcut("edit.escape", "Deselect / Exit Mode / Reject Diff", _E, ("Esc",), "canvas"),
    Shortcut("diff.accept", "Accept Auto-annotate Diff", _E, ("Return", "Enter"), "canvas",
             hint="Enter"),
    # Progress & collaboration
    Shortcut("collab.mark_done", "Mark Done, Go to Next Todo", _C, ("Ctrl+Return", "Ctrl+Enter"),
             hint="Ctrl+Enter"),
    Shortcut("collab.mark_skip", "Mark Skip, Go to Next Todo", _C, ("Ctrl+Shift+X",)),
    Shortcut("collab.mark_review", "Mark for Review", _C, ("Ctrl+Shift+R",)),
    Shortcut("collab.mark_needs_fix", "Mark Needs Fix", _C, ("Ctrl+Shift+F",)),
    Shortcut("collab.mark_todo", "Clear the Mark (back to todo)", _C, ("Ctrl+Shift+U",)),
    Shortcut("collab.next_todo", "Next Todo in My Batch", _C, ("N",), "canvas"),
    Shortcut("collab.claim_next", "Claim the Next Batch of Todo Images", _C, ("Ctrl+Shift+C",)),
    Shortcut("collab.release", "Release My Unfinished Claims", _C, ("Ctrl+Shift+J",)),
    Shortcut("scm.sync", "Sync (commit, pull, push)", _C, ("Ctrl+Shift+S",)),
    # View toggles
    Shortcut("view.toggle_bbox", "Toggle BBox Visibility", _V, ("Ctrl+1",)),
    Shortcut("view.toggle_kpts", "Toggle Keypoint Visibility", _V, ("Ctrl+2",)),
    Shortcut("view.toggle_seg", "Toggle Segmentation Visibility", _V, ("Ctrl+3",)),
)

BY_ACTION: dict[str, Shortcut] = {s.action: s for s in SHORTCUTS}


def window_shortcuts() -> list[Shortcut]:
    return [s for s in SHORTCUTS if s.scope == "window"]


def keys_text(sc: Shortcut) -> str:
    """How the dialog shows the keys: "D  /  →"."""
    if sc.hint:
        return sc.hint
    pretty = {"Right": "→", "Left": "←", "Up": "↑", "Down": "↓"}
    return "  /  ".join(pretty.get(k, k) for k in sc.keys)


def _groups() -> list[tuple[str, list[tuple[str, str]]]]:
    out: dict[str, list[tuple[str, str]]] = {}
    for sc in SHORTCUTS:
        out.setdefault(sc.group, []).append((sc.label, keys_text(sc)))
    return list(out.items())


SHORTCUT_GROUPS: list[tuple[str, list[tuple[str, str]]]] = _groups()
SHORTCUT_LABELS: dict[str, str] = {
    label: keys for _, items in SHORTCUT_GROUPS for label, keys in items
}


# ── Canvas key lookup ─────────────────────────────────────────────────────────

_MOD_MASK = (
    Qt.KeyboardModifier.ShiftModifier
    | Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)


def _combined(mods, key: int) -> int:
    mods = Qt.KeyboardModifier(int(mods.value if hasattr(mods, "value") else mods) & int(_MOD_MASK.value))
    return QKeyCombination(mods, Qt.Key(key)).toCombined()


def _build_canvas_map() -> dict[int, tuple[str, ...]]:
    table: dict[int, list[str]] = {}
    for sc in SHORTCUTS:
        if sc.scope != "canvas":
            continue
        for text in sc.keys:
            seq = QKeySequence(text)
            if seq.isEmpty():
                raise ValueError(f"unparsable key {text!r} for {sc.action}")
            combo = seq[0]
            table.setdefault(_combined(combo.keyboardModifiers(), combo.key().value), []).append(
                sc.action
            )
    return {k: tuple(v) for k, v in table.items()}


_CANVAS_MAP: dict[int, tuple[str, ...]] | None = None


def canvas_actions(event) -> tuple[str, ...]:
    """Canvas action ids bound to a key event, in registry order (keypad and
    other modifiers outside Shift/Ctrl/Alt/Meta are ignored)."""
    global _CANVAS_MAP
    if _CANVAS_MAP is None:
        _CANVAS_MAP = _build_canvas_map()
    return _CANVAS_MAP.get(_combined(event.modifiers(), event.key()), ())

"""The shortcut registry is the single source of key bindings (plan 2.3)."""

from __future__ import annotations

from collections import Counter

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent, QKeySequence

from profannotate.config import shortcuts as SC

pytestmark = pytest.mark.gui


def test_every_window_action_has_a_handler(main_window) -> None:
    handlers = main_window._shortcut_handlers()
    actions = {s.action for s in SC.window_shortcuts()}
    assert actions == set(handlers), "registry and window handlers must match"


def test_every_window_key_is_bound_once(main_window) -> None:
    bound = Counter(sc.key().toString() for sc in main_window._shortcuts)
    expected = Counter(
        QKeySequence(k).toString() for s in SC.window_shortcuts() for k in s.keys
    )
    assert bound == expected
    assert max(bound.values()) == 1, "a key bound twice is ambiguous in Qt"


def test_keys_parse_and_do_not_clash() -> None:
    seen: dict[str, str] = {}
    for s in SC.SHORTCUTS:
        if s.scope == "mouse":
            continue
        for k in s.keys:
            seq = QKeySequence(k).toString()
            assert seq, f"{s.action}: {k!r} does not parse"
            other = seen.get(seq)
            # The arrows both nudge a selected point and change image.
            allowed = {other, s.action} <= {"edit.nudge", "nav.next", "nav.prev"}
            assert other is None or allowed, f"{k} bound to {other} and {s.action}"
            seen[seq] = s.action


def test_keybindings_dialog_lists_the_registry(qapp) -> None:
    labels = [label for _, items in SC.SHORTCUT_GROUPS for label, _ in items]
    assert labels == [s.label for s in SC.SHORTCUTS]
    assert SC.SHORTCUT_LABELS["Next Image"] == "D  /  →"
    assert SC.SHORTCUT_LABELS["Redo"] == "Ctrl+Shift+Z"


def _key(canvas, key, mods=Qt.KeyboardModifier.NoModifier) -> bool:
    return canvas._handle_key(QKeyEvent(QEvent.Type.KeyPress, key, mods))


def test_canvas_keys_come_from_the_registry(main_window, open_dataset, make_dataset) -> None:
    from .conftest import BBOX_YAML

    root = make_dataset(train=3, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    canvas = win.canvas
    assert _key(canvas, Qt.Key.Key_B) and canvas._active_draw_mode == "bbox"
    assert _key(canvas, Qt.Key.Key_Escape) and canvas._active_draw_mode is None
    assert not _key(canvas, Qt.Key.Key_B, Qt.KeyboardModifier.ShiftModifier)
    first = win.nav.current_entry
    assert _key(canvas, Qt.Key.Key_D)
    assert win.nav.current_entry is not first
    assert _key(canvas, Qt.Key.Key_Left, Qt.KeyboardModifier.KeypadModifier)
    assert win.nav.current_entry is first


def test_redo_key_reapplies_an_undone_edit(main_window, open_dataset, make_dataset) -> None:
    from profannotate.core.annotation.models import Annotation, BBox

    from .conftest import BBOX_YAML

    root = make_dataset(train=2, yaml=BBOX_YAML)
    win = main_window
    open_dataset(win, root)
    canvas = win.canvas
    canvas._on_bbox_drawn(BBox(0.5, 0.5, 0.2, 0.2), 0)
    assert len(canvas.annotations().instances) == 1
    ctrl = Qt.KeyboardModifier.ControlModifier
    assert _key(canvas, Qt.Key.Key_Z, ctrl)
    assert canvas.annotations().instances == []
    assert _key(canvas, Qt.Key.Key_Z, ctrl | Qt.KeyboardModifier.ShiftModifier)
    assert len(canvas.annotations().instances) == 1
    assert isinstance(canvas.annotations().instances[0], Annotation)

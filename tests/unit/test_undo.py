"""Per-image undo/redo (plan 2.3)."""

from __future__ import annotations

from profannotate.core.annotation.models import Annotation, BBox, ImageAnnotations
from profannotate.core.annotation.undo import UndoStack


def _ann(n: int) -> ImageAnnotations:
    return ImageAnnotations(
        "a.jpg", "a.txt", [Annotation(0, bbox=BBox(0.5, 0.5, 0.1, 0.1)) for _ in range(n)]
    )


def test_undo_then_redo_round_trips() -> None:
    stack = UndoStack()
    stack.push(_ann(0))  # before adding one instance
    current = _ann(1)
    back = stack.undo(current)
    assert len(back.instances) == 0
    assert stack.can_redo
    fwd = stack.redo(back)
    assert len(fwd.instances) == 1
    assert stack.can_undo and not stack.can_redo


def test_a_new_edit_drops_the_redo_history() -> None:
    stack = UndoStack()
    stack.push(_ann(0))
    stack.undo(_ann(1))
    stack.push(_ann(0))
    assert not stack.can_redo
    assert stack.redo(_ann(0)) is None


def test_states_are_copies() -> None:
    stack = UndoStack()
    state = _ann(1)
    stack.push(state)
    state.instances.clear()
    assert len(stack.undo(state).instances) == 1


def test_history_is_bounded_both_ways() -> None:
    stack = UndoStack(max_size=3)
    for i in range(5):
        stack.push(_ann(i))
    assert stack.depth == 3
    for i in range(5):
        stack.undo(_ann(9))
    assert len(stack._redo) == 3


def test_clear_drops_both() -> None:
    stack = UndoStack()
    stack.push(_ann(0))
    stack.undo(_ann(1))
    stack.push(_ann(2))
    stack.undo(_ann(3))
    stack.clear()
    assert not stack.can_undo and not stack.can_redo

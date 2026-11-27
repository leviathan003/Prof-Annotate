"""
profannotate/core/annotation/undo.py
Per-image undo/redo history (UNDO_HISTORY_SIZE steps each way). Cleared on
save and when another image is shown. Dataset-wide operations (bulk keypoint
removal) keep their own undo in the dataset controller.

`push(state)` records the state *before* an edit. `undo(current)` returns
the previous state and keeps `current` for `redo(...)`; a new edit (push)
drops the redo history, as in every editor. States are deep copies, so the
caller may keep mutating what it holds. Both deques have a `maxlen`, so the
oldest step falls off in O(1).
"""

from __future__ import annotations

import copy
import threading
from collections import deque
from typing import Optional

from profannotate.config.constants import UNDO_HISTORY_SIZE
from profannotate.core.annotation.models import ImageAnnotations


class UndoStack:
    def __init__(self, max_size: int = UNDO_HISTORY_SIZE) -> None:
        self._stack: deque[ImageAnnotations] = deque(maxlen=max_size)
        self._redo: deque[ImageAnnotations] = deque(maxlen=max_size)
        self._lock = threading.Lock()

    def push(self, state: ImageAnnotations) -> None:
        with self._lock:
            self._stack.append(copy.deepcopy(state))
            self._redo.clear()

    def undo(self, current: ImageAnnotations | None = None) -> Optional[ImageAnnotations]:
        """The state before the last edit, or None. `current` (the state
        being left) becomes redoable."""
        with self._lock:
            if not self._stack:
                return None
            if current is not None:
                self._redo.append(copy.deepcopy(current))
            return self._stack.pop()

    def redo(self, current: ImageAnnotations) -> Optional[ImageAnnotations]:
        """The state the last undo left, or None. `current` becomes undoable."""
        with self._lock:
            if not self._redo:
                return None
            self._stack.append(copy.deepcopy(current))
            return self._redo.pop()

    def clear(self) -> None:
        with self._lock:
            self._stack.clear()
            self._redo.clear()

    @property
    def can_undo(self) -> bool:
        return len(self._stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo) > 0

    @property
    def depth(self) -> int:
        return len(self._stack)

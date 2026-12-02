"""
profannotate/ui/controllers/layout_controller.py
Splitter sizes and window geometry: restored from the settings on start,
proportional to the screen on the very first run, saved on quit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from profannotate.utils import settings
from profannotate.utils.ui_scaling import horizontal_splitter_sizes, right_splitter_sizes

if TYPE_CHECKING:
    from profannotate.ui.main_window import MainWindow


class LayoutController:
    def __init__(self, window: "MainWindow") -> None:
        self._w = window
        self._restored = False
        self._shown = False

    def restore(self) -> None:
        w = self._w
        try:
            sizes = settings.get("layout/splitter")
            if len(sizes) == 3 and sum(sizes) > 0:
                w.splitter.setSizes(sizes)
                self._restored = True
            right = settings.get("layout/right_splitter")
            if len(right) == 2 and sum(right) > 0:  # (a 1.1 three-pane value is dropped)
                w.right_splitter.setSizes(right)
            tab = settings.get("layout/inspector_tab")
            if 0 <= tab < w.inspector.count():
                w.inspector.setCurrentIndex(tab)
            w.workshop.set_collapsed(settings.get("layout/workshop_collapsed"))
            geometry = settings.get("layout/geometry")
            if geometry:
                w.restoreGeometry(bytes.fromhex(geometry))
        except (ValueError, TypeError):
            pass  # a hand-edited value: keep the defaults

    def on_show(self) -> None:
        """First show only: size the splitters to the real window, unless the
        annotator's own layout was restored."""
        if self._shown:
            return
        self._shown = True
        if self._restored:
            return
        w = self._w
        w.splitter.setSizes(list(horizontal_splitter_sizes(w.width())))
        w.right_splitter.setSizes(list(right_splitter_sizes(w.height())))

    def save(self) -> None:
        w = self._w
        try:
            settings.set("layout/splitter", w.splitter.sizes())
            settings.set("layout/right_splitter", w.right_splitter.sizes())
            settings.set("layout/geometry", w.saveGeometry().toHex().data().decode())
            settings.set("layout/inspector_tab", w.inspector.currentIndex())
            settings.set("layout/workshop_collapsed", w.workshop.is_collapsed())
        except Exception:
            pass  # best effort: a read-only home must not break quitting

    # ── Inspector and workshop ────────────────────────────────────────────────

    def open_instance_json(self, idx: int) -> None:
        """Double-click on the Instances tab: select it, show its JSON."""
        w = self._w
        w.canvas.select_instance(idx)
        w.inspector.setCurrentWidget(w.json_editor)

    def on_yaml_dirty(self, dirty: bool) -> None:
        w = self._w
        w.inspector.set_title(w.yaml_editor, "data.yaml •" if dirty else "data.yaml")

    def on_workshop_collapsed(self, collapsed: bool) -> None:
        if collapsed:
            return
        # Give the unfolded workshop its share back.
        w = self._w
        total = sum(w.right_splitter.sizes())
        prof = min(right_splitter_sizes(w.height())[1], max(0, total - 200))
        w.right_splitter.setSizes([total - prof, prof])

"""
profannotate/ui/dialogs/kpt_selection_dialog.py
Standalone modal that asks which keypoints should be active for a dataset.
Used when opening an images-only dataset that has no recorded kpt config yet.

Wraps the shared click-to-choose `KeypointSelectionPanel` (pick any number of
keypoints on a live skeleton diagram). `selected_names()` returns the chosen
list in canonical order, or None if cancelled.
"""

from __future__ import annotations

from profannotate.ui.dialogs.prof_dialog import ProfDialog
from profannotate.ui.widgets.kpt_selection_panel import KeypointSelectionPanel


class KptSelectionDialog(ProfDialog):
    """Lets the user choose which keypoints to annotate.

    `selected_names()` returns the chosen list (always in canonical order),
    or None if the dialog was cancelled.
    """

    def __init__(self, parent=None, preselected: list[str] | None = None) -> None:
        super().__init__(parent, width=(720, 480), portrait=False, margins=(28, 24, 28, 24))
        self.body.setSpacing(14)
        self._selected: list[str] | None = None
        self.add_title("Select Keypoints to Annotate", center=True)
        self.add_text(
            "This dataset has no recorded keypoint configuration yet, Annotator. "
            "Click the keypoints you'll annotate on the diagram below (or use the "
            "presets) — the choice is written to data.yaml and used everywhere from "
            "auto-annotation to the skeleton overlay.",
            center=True,
        )
        self._panel = KeypointSelectionPanel(preselected=preselected)
        self._panel.proceeded.connect(self._on_proceeded)
        self._panel.cancelled.connect(self.reject)
        self.body.addWidget(self._panel)

    def _on_proceeded(self, names) -> None:
        # None = "use all keypoints" → expand to the full active schema.
        if names is None:
            from profannotate.config.skeleton import get_active_schema

            self._selected = get_active_schema().names_in_order()
        else:
            self._selected = list(names)
        self.accept()

    def selected_names(self) -> list[str] | None:
        return self._selected

"""
profannotate/ui/dialogs/modality_prompt.py
Checkbox prompt for selecting annotation modalities — Prof. presents the
choice and adapts to the active screen.
"""

from __future__ import annotations

from PySide6.QtWidgets import QCheckBox

from profannotate.config.constants import AUTOANNOTATE_HUMAN_WARNING
from profannotate.core.annotation.models import Modality
from profannotate.ui.dialogs.prof_dialog import ProfDialog

# (modality, label, required). The checkbox takes its overlay colour from
# the stylesheet: QCheckBox#modality_check[modality=...].
MODALITY_CHOICES: tuple[tuple[Modality, str, bool], ...] = (
    # BBox is compulsory — keypoints/masks only exist alongside a box.
    (Modality.BBOX, "> BBox (required)", True),
    (Modality.KEYPOINTS, "> Keypoints", False),
    (Modality.SEGMENTATION, "> Mask", False),
)


def modality_checkbox(modality: Modality, label: str, required: bool) -> QCheckBox:
    cb = QCheckBox(label)
    cb.setObjectName("modality_check")
    cb.setProperty("modality", modality.name.lower())
    cb.setChecked(True)
    if required:
        cb.setEnabled(False)  # stays checked; cannot be deselected
        cb.setToolTip("A bounding box is required.")
    return cb


class ModalityPrompt(ProfDialog):
    def __init__(self, title: str, show_warning: bool = False, parent=None) -> None:
        super().__init__(parent, width=(600, 340))
        self.add_title(title)
        if show_warning:
            self.add_text(AUTOANNOTATE_HUMAN_WARNING, object_name="dialog_warning")

        self._checks: dict[Modality, QCheckBox] = {}
        for modality, label, required in MODALITY_CHOICES:
            cb = modality_checkbox(modality, label, required)
            self.body.addWidget(cb)
            self._checks[modality] = cb
        self.body.addStretch(1)
        self.add_buttons([("Cancel", "secondary", self.reject), ("> Proceed", "primary", self.accept)])

    def selected_modalities(self) -> set[Modality]:
        selected = {m for m, cb in self._checks.items() if cb.isChecked()}
        selected.add(Modality.BBOX)  # compulsory — never omit it
        return selected

    def on_enter(self) -> None:
        self.accept()

"""
profannotate/ui/dialogs/error_dialog.py
Prof.-flavored error overlay dialog. Adapts to the active screen.
"""

from __future__ import annotations

from profannotate.ui.dialogs.prof_dialog import ProfDialog


class ErrorDialog(ProfDialog):
    def __init__(self, message: str, parent=None) -> None:
        super().__init__(parent, variant="error", width=(600, 340))
        self.add_title("A disturbance, Annotator.", error=True)
        self.message_label = self.add_scroll_text(message)
        self.add_buttons([("> Acknowledged", "danger", self.reject)])

    def on_enter(self) -> None:
        self.reject()  # one button: Enter and Esc both acknowledge

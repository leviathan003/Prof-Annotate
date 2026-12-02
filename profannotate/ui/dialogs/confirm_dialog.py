"""
profannotate/ui/dialogs/confirm_dialog.py
Prof.-flavored confirmation dialog. Adapts to the active screen.
"""

from __future__ import annotations

from profannotate.ui.dialogs.prof_dialog import ProfDialog


class ConfirmDialog(ProfDialog):
    def __init__(
        self,
        title: str,
        body: str,
        confirm_text: str = "> Confirm, proceed",
        cancel_text: str = "No, cancel",
        parent=None,
    ) -> None:
        super().__init__(parent, width=(620, 340))
        self.setWindowTitle(title)  # what the compositor (and a test) sees
        self.add_title(title)
        self.add_scroll_text(body)
        self.add_buttons([(cancel_text, "secondary", self.reject), (confirm_text, "primary", self.accept)])

    def on_enter(self) -> None:
        self.accept()  # Enter confirms, as before (the confirm button is the default)

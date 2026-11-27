"""
profannotate/ui/controllers/progress.py
The one progress dialog long operations share (index load, reshuffle,
conversion, auto-annotation). Opening a new one closes the previous one.
"""

from __future__ import annotations

from PySide6.QtWidgets import QWidget


class ProgressHost:
    def __init__(self, window: QWidget) -> None:
        self._window = window
        self.dialog = None

    def open(self, title: str, subtitle: str):
        from profannotate.ui.dialogs.prof_progress_dialog import ProfProgressDialog

        self.close()
        self.dialog = ProfProgressDialog(title=title, subtitle=subtitle, parent=self._window)
        self.dialog.show()
        return self.dialog

    def ensure(self, title: str, subtitle: str):
        """The open dialog, or a new one."""
        return self.dialog if self.dialog is not None else self.open(title=title, subtitle=subtitle)

    def log(self, message: str, state: str = "done") -> None:
        if self.dialog is not None:
            self.dialog.add_log(message, state)

    def status(self, message: str, state: str = "active") -> None:
        if self.dialog is not None:
            self.dialog.status(message, state)

    def update(self, message: str, state: str) -> None:
        if self.dialog is not None:
            self.dialog.update_log(message, state)

    def close(self) -> None:
        dlg, self.dialog = self.dialog, None
        if dlg is None:
            return
        try:
            dlg.accept()
            # Every load makes a new one; a hidden one left behind piles up
            # and can linger as Qt's "active window" (see dialog_parent).
            dlg.deleteLater()
        except RuntimeError:
            pass

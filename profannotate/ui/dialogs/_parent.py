"""
profannotate/ui/dialogs/_parent.py
Parent resolution for the app's dialogs.

A dialog built without a parent has no transient parent. On Wayland it is
then an ordinary toplevel, and tiling window managers (Hyprland, sway, KDE
tiling, i3 on X11) tile it beside the main window instead of floating it on
top. Every call site should pass the window the dialog belongs to; this is the
safety net for one that doesn't.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtWidgets import QApplication, QMainWindow, QWidget


def dialog_parent(parent: Optional[QWidget]) -> Optional[QWidget]:
    """`parent` if given; else the open modal dialog, the active window, or
    the visible main window, in that order (None only when there is none)."""
    if parent is not None:
        return parent
    if QApplication.instance() is None:
        return None
    found = QApplication.activeModalWidget() or QApplication.activeWindow()
    if found is not None:
        return found
    for w in QApplication.topLevelWidgets():
        if isinstance(w, QMainWindow) and w.isVisible():
            return w
    return None

"""Prof. wears one portrait everywhere: the small 7-line one (2026-11-29)."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QLabel

from profannotate.ui import prof_annotate as prof

pytestmark = pytest.mark.gui


def test_one_portrait_and_its_frames() -> None:
    art = [name for name in dir(prof) if name.startswith("PROF_PORTRAIT") or name.startswith("PROF_FRAMES")]
    assert sorted(art) == ["PROF_FRAMES", "PROF_PORTRAIT"]
    assert prof.PROF_FRAMES[0] == prof.PROF_PORTRAIT
    assert len(prof.PROF_FRAMES) == 4
    shape = {(len(f.splitlines()), max(len(line) for line in f.splitlines())) for f in prof.PROF_FRAMES}
    assert shape == {(7, 8)}, "frames must share the portrait's size, or Prof. jitters"


def _portraits(widget) -> list[str]:
    return [lbl.text() for lbl in widget.findChildren(QLabel, "prof_portrait")]


def test_every_surface_shows_that_portrait(main_window, qtbot) -> None:
    from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog
    from profannotate.ui.dialogs.prof_progress_dialog import ProfProgressDialog
    from profannotate.ui.dialogs.splash_screen import SplashScreen

    frames = set(prof.PROF_FRAMES)
    dlg = ConfirmDialog("Title", "Body", parent=main_window)
    qtbot.addWidget(dlg)
    assert _portraits(dlg) == [prof.PROF_PORTRAIT]
    progress = ProfProgressDialog(parent=main_window)
    qtbot.addWidget(progress)
    assert set(_portraits(progress)) <= frames
    splash = SplashScreen(duration_ms=10)
    qtbot.addWidget(splash)
    assert _portraits(splash) == [prof.PROF_PORTRAIT]
    assert set(_portraits(main_window.prof_widget)) <= frames


def test_the_workshop_portrait_is_never_clipped(main_window, qtbot) -> None:
    shop = main_window.prof_widget
    label = shop.findChild(QLabel, "prof_portrait")
    qtbot.waitUntil(lambda: shop.height() > 0, timeout=2000)
    assert label.height() >= label.sizeHint().height() - 2

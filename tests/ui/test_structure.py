"""Plan 2.3 structure: the window composes controllers; nothing outside the
canvas touches its private state."""

from __future__ import annotations

import re
from pathlib import Path

import profannotate

PKG = Path(profannotate.__file__).parent


def test_main_window_is_composition_only() -> None:
    lines = (PKG / "ui" / "main_window.py").read_text(encoding="utf-8").count("\n")
    assert lines < 400, f"main_window.py has {lines} lines; move behaviour to a controller"


def test_no_private_widget_access_outside_the_widget() -> None:
    pattern = re.compile(r"\b(canvas|json_editor|file_explorer|stats_panel)\._[a-z]")
    hits = []
    for py in PKG.rglob("*.py"):
        if py.name in {"canvas.py", "json_editor.py", "file_explorer.py", "stats_panel.py"}:
            continue
        for n, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{py.relative_to(PKG)}:{n}: {line.strip()}")
    assert hits == []


def test_threads_are_started_through_ui_workers() -> None:
    hits = [
        str(py.relative_to(PKG))
        for py in PKG.rglob("*.py")
        if py.name != "workers.py" and "QThread()" in py.read_text(encoding="utf-8")
    ]
    assert hits == []

"""Message windows float over the app instead of opening as tiles (plan 2.3).

A dialog built without a parent has no transient parent, so on Wayland it is
an ordinary toplevel and Hyprland tiled it beside the main window. That
happened to the "Remove Annotation Instance?" prompt. Two layers keep it from
coming back:

- every call site passes a parent (checked over the source, for every dialog
  class in the package, so a new dialog is covered automatically);
- the dialog classes fall back to the active / main window when a caller
  passes none, so a missed call site still floats.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog

import profannotate

from .conftest import BBOX_YAML

pytestmark = pytest.mark.gui

PKG = Path(profannotate.__file__).parent


def _app_dialog_classes() -> dict[str, type[QDialog]]:
    for m in pkgutil.walk_packages(profannotate.__path__, prefix="profannotate."):
        if m.name.startswith("profannotate.ui"):
            importlib.import_module(m.name)
    found: dict[str, type[QDialog]] = {}
    todo = list(QDialog.__subclasses__())
    while todo:
        cls = todo.pop()
        todo.extend(cls.__subclasses__())
        if cls.__module__.startswith("profannotate."):
            found[cls.__name__] = cls
    return found


DIALOGS = _app_dialog_classes()


def _parent_position(cls: type) -> int:
    params = [p for p in inspect.signature(cls.__init__).parameters if p != "self"]
    return params.index("parent")


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _parentless_calls() -> list[str]:
    positions = {name: _parent_position(cls) for name, cls in DIALOGS.items()}
    hits: list[str] = []
    for py in sorted(PKG.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
            where = f"{py.relative_to(PKG.parent)}:{node.lineno} {name}"
            if name in positions:
                kw = {k.arg: k.value for k in node.keywords}
                pos = positions[name]
                parent = kw.get("parent", node.args[pos] if len(node.args) > pos else None)
                if parent is None or _is_none(parent):
                    hits.append(where)
            elif isinstance(f, ast.Attribute) and ast.unparse(f.value) == "QFileDialog":
                # Static helpers (getOpenFileName, ...) take the parent first.
                first = (
                    node.args[0] if node.args else node.keywords[0].value if node.keywords else None
                )
                if first is None or _is_none(first):
                    hits.append(where)
    return hits


def test_every_dialog_call_passes_a_parent() -> None:
    assert len(DIALOGS) >= 10, sorted(DIALOGS)  # the scan found the dialog classes
    assert _parentless_calls() == []


# ── Runtime: the fallback and the window the compositor sees ─────────────────


def _factories(tmp: Path) -> dict:
    return {
        "ConfirmDialog": lambda: DIALOGS["ConfirmDialog"]("Title", "Body"),
        "ErrorDialog": lambda: DIALOGS["ErrorDialog"]("Message"),
        "ProfDialog": lambda: DIALOGS["ProfDialog"](),
        "ProfMessageDialog": lambda: DIALOGS["ProfMessageDialog"]("Message"),
        "ProfProgressDialog": lambda: DIALOGS["ProfProgressDialog"](),
        "KptSelectionDialog": lambda: DIALOGS["KptSelectionDialog"](),
        "KptBulkEditDialog": lambda: DIALOGS["KptBulkEditDialog"](tmp),
        "KeybindingsDialog": lambda: DIALOGS["KeybindingsDialog"](),
        "ModalityPrompt": lambda: DIALOGS["ModalityPrompt"]("Title"),
        "AutoAnnotatePrompt": lambda: DIALOGS["AutoAnnotatePrompt"](),
        "DatasetWizard": lambda: DIALOGS["DatasetWizard"]([tmp], tmp.parent),
        "SettingsDialog": lambda: DIALOGS["SettingsDialog"](),
    }


def test_every_dialog_class_has_a_runtime_check(tmp_path) -> None:
    """A new dialog class must be added to _factories (and so checked below)."""
    assert set(_factories(tmp_path)) == set(DIALOGS)


@pytest.mark.parametrize("name", sorted(DIALOGS))
def test_parentless_dialog_floats_over_the_main_window(
    name, main_window, make_dataset, qtbot
) -> None:
    root = make_dataset(train=1, yaml=BBOX_YAML)
    dlg = _factories(root)[name]()  # no parent given
    qtbot.addWidget(dlg)
    assert dlg.parentWidget() is main_window, "fell back to the main window"
    assert dlg.windowType() == Qt.WindowType.Dialog
    assert dlg.isWindow()
    dlg.show()
    handle = dlg.windowHandle()
    assert handle is not None and handle.transientParent() is main_window.windowHandle()
    dlg.close()


def test_an_explicit_parent_wins(main_window, qtbot) -> None:
    outer = DIALOGS["ConfirmDialog"]("Outer", "Body", parent=main_window)
    qtbot.addWidget(outer)
    inner = DIALOGS["ErrorDialog"]("Inner", parent=outer)
    qtbot.addWidget(inner)
    assert inner.parentWidget() is outer


def test_delete_prompt_is_parented(main_window, open_dataset, make_dataset, monkeypatch) -> None:
    """The prompt that opened as its own Hyprland tile."""
    root = make_dataset(train=1, yaml=BBOX_YAML, labels={"train/img_000": "0 0.5 0.5 0.4 0.4\n"})
    win = main_window
    open_dataset(win, root)
    canvas = win.canvas
    assert len(canvas._annotations.instances) == 1

    seen: list = []

    def _exec(self) -> int:
        seen.append((self.windowTitle(), self.parentWidget()))
        return int(QDialog.DialogCode.Rejected.value)

    monkeypatch.setattr(DIALOGS["ConfirmDialog"], "exec", _exec)
    canvas._selected_instance = 0
    canvas._selected_kpt_idx = None
    canvas._selected_pt_idx = None
    assert canvas._delete_selected() is False  # rejected: nothing removed
    assert [parent for _, parent in seen] == [win]
    assert len(canvas._annotations.instances) == 1


def test_a_hidden_active_window_is_not_a_parent(main_window, qtbot, monkeypatch) -> None:
    """Qt can report a window as active after it was hidden (shown and closed
    before the activation event arrived). The fallback skips it; this made
    the tests above fail when an earlier test's quick reopen left its closed
    progress dialog "active"."""
    from PySide6.QtWidgets import QApplication

    from profannotate.ui.dialogs import _parent

    stale = DIALOGS["ProfMessageDialog"]("Closed already", parent=main_window)
    qtbot.addWidget(stale)
    assert not stale.isVisible()

    class _App:
        instance = staticmethod(QApplication.instance)
        topLevelWidgets = staticmethod(QApplication.topLevelWidgets)
        activeModalWidget = staticmethod(lambda: stale)
        activeWindow = staticmethod(lambda: stale)

    monkeypatch.setattr(_parent, "QApplication", _App)
    dlg = DIALOGS["ConfirmDialog"]("Title", "Body")
    qtbot.addWidget(dlg)
    assert dlg.parentWidget() is main_window


def test_closed_progress_dialogs_are_deleted(
    main_window, open_dataset, make_dataset, qtbot
) -> None:
    import shiboken6

    root = make_dataset(train=2, yaml=BBOX_YAML)
    made: list = []
    real = main_window.progress.open

    def _spy(**kw):
        made.append(real(**kw))
        return made[-1]

    main_window.progress.open = _spy
    open_dataset(main_window, root)
    open_dataset(main_window, root)
    assert len(made) == 2
    qtbot.waitUntil(lambda: not any(shiboken6.isValid(d) for d in made), timeout=2000)


def test_every_dialog_subclasses_prof_dialog() -> None:
    """Plan 4.1: one frame, parent fallback and key handling for all."""
    from profannotate.ui.dialogs.prof_dialog import ProfDialog

    assert sorted(n for n, cls in DIALOGS.items() if not issubclass(cls, ProfDialog)) == []

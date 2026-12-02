"""Settings dialog and the settings it applies (plan 2.4)."""

from __future__ import annotations

import pytest

from profannotate.utils import settings

pytestmark = pytest.mark.gui


@pytest.fixture
def isolated_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    settings._forget_store()
    yield tmp_path
    settings._forget_store()


def test_save_writes_every_field(qtbot, main_window, isolated_settings) -> None:
    from profannotate.ui.dialogs.settings_dialog import SettingsDialog

    dlg = SettingsDialog(main_window)
    qtbot.addWidget(dlg)
    dlg.name_edit.setText("Ada")
    dlg.email_edit.setText("ada@example.org")
    dlg.scale_spin.setValue(1.5)
    dlg.font_spin.setValue(13)
    dlg.threads_spin.setValue(1)
    dlg.budget_spin.setValue(512)
    dlg.window_spin.setValue(20)
    dlg._save()
    assert dlg.result() == dlg.DialogCode.Accepted
    settings._forget_store()
    assert settings.get("general/annotator_name") == "Ada"
    assert settings.get("appearance/ui_scale") == 1.5
    assert settings.get("appearance/font_size") == 13
    assert settings.get("performance/inference_threads") == 1
    assert settings.get("performance/cache_budget_mb") == 512
    assert settings.get("performance/prefetch_window") == 20


def test_cancel_writes_nothing(qtbot, main_window, isolated_settings) -> None:
    from profannotate.ui.dialogs.settings_dialog import SettingsDialog

    dlg = SettingsDialog(main_window)
    qtbot.addWidget(dlg)
    dlg.window_spin.setValue(30)
    dlg.reject()
    assert settings.get("performance/prefetch_window") == 12


def test_performance_settings_apply_at_once(main_window, isolated_settings) -> None:
    settings.set("performance/prefetch_window", 4)
    settings.set("performance/cache_budget_mb", 64)
    main_window.apply_settings()
    p = main_window.canvas.prefetcher
    assert p.window_setting == 4
    assert p.frames.budget == 64 * 2**20


def test_model_info_loads_when_the_tab_opens(
    qtbot, main_window, isolated_settings, monkeypatch
) -> None:
    import profannotate.core.inference.engine as engine
    from profannotate.ui.dialogs.settings_dialog import SettingsDialog

    calls: list[str] = []

    def _info(path):
        calls.append(str(path))
        return {
            "path": str(path),
            "size_mb": 1.0,
            "input": "1x3x640x640",
            "keypoints": 133,
            "nc": "1",
        }

    monkeypatch.setattr(engine, "model_info", _info)
    monkeypatch.setattr(engine, "ONNX_MODEL_PATH", engine.ONNX_MODEL_PATH)
    dlg = SettingsDialog(main_window)
    qtbot.addWidget(dlg)
    assert calls == [], "not read until the Model tab is opened"
    if not engine.ONNX_MODEL_PATH.is_file():
        pytest.skip("bundled model not present")
    dlg.tabs.setCurrentIndex(dlg._model_tab_index)
    qtbot.waitUntil(lambda: "Keypoints: 133" in dlg.model_info.text(), timeout=3000)
    assert len(calls) == 1


def test_integration_tab_installs_and_removes(
    qtbot, main_window, isolated_settings, monkeypatch
) -> None:
    from profannotate.ui.dialogs.settings_dialog import SettingsDialog
    from profannotate.utils import desktop_integration as di

    if not di.supported():
        pytest.skip("Linux only")
    monkeypatch.setattr(di, "_refresh_caches", lambda: None)
    dlg = SettingsDialog(main_window)
    qtbot.addWidget(dlg)
    dlg._install_integration()
    assert di.is_installed() and "In the menu" in dlg.integration_status.text()
    dlg._remove_integration()
    assert not di.is_installed() and not dlg.integration_check.isChecked()


def test_layout_is_kept_in_settings(qtbot, isolated_settings, dialogs) -> None:
    from profannotate.ui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    win.show()
    win.splitter.setSizes([210, 700, 290])
    win.close()
    assert settings.get("layout/splitter")
    other = MainWindow()
    qtbot.addWidget(other)
    assert other.layout_ctl._restored
    assert settings.get("layout/geometry")


def test_app_identity(qapp) -> None:
    from PySide6.QtGui import QGuiApplication

    from profannotate.app import configure_identity
    from profannotate.config.constants import APP_ID

    configure_identity(qapp)
    assert QGuiApplication.desktopFileName() == APP_ID  # Wayland app_id
    assert qapp.applicationName() == APP_ID  # X11 WM_CLASS class = StartupWMClass
    assert not qapp.windowIcon().isNull()
    assert qapp.organizationName()


# ── Model picker and keep-loaded setting (plan 4.2) ──


def _user_models(isolated_settings):
    folder = isolated_settings / "share" / "profannotate" / "models"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _combo_settings(dlg) -> list[str]:
    return [dlg.model_combo.itemData(i) for i in range(dlg.model_combo.count())]


def test_model_picker_lists_bundled_and_user_models(qtbot, main_window, isolated_settings) -> None:
    from profannotate.ui.dialogs.settings_dialog import SettingsDialog

    folder = _user_models(isolated_settings)
    (folder / "mine.onnx").write_bytes(b"x")
    (folder / "notes.txt").write_text("not a model")
    dlg = SettingsDialog(main_window)
    qtbot.addWidget(dlg)
    entries = _combo_settings(dlg)
    assert entries[0] == "", "the bundled default comes first"
    assert str(folder / "mine.onnx") in entries
    assert not any(e.endswith("notes.txt") for e in entries)
    assert dlg.model_combo.currentIndex() == 0

    # A model dropped into the folder appears when the Model tab opens.
    (folder / "dropped.onnx").write_bytes(b"x")
    dlg.tabs.setCurrentIndex(dlg._model_tab_index)
    assert str(folder / "dropped.onnx") in _combo_settings(dlg)


def test_model_picker_saves_the_choice(qtbot, main_window, isolated_settings, monkeypatch) -> None:
    import profannotate.core.inference.engine as engine
    from profannotate.ui.dialogs.settings_dialog import SettingsDialog

    monkeypatch.setattr(engine, "model_info", lambda p: {"path": str(p), "size_mb": 0.0})
    folder = _user_models(isolated_settings)
    mine = folder / "mine.onnx"
    mine.write_bytes(b"x")
    dlg = SettingsDialog(main_window)
    qtbot.addWidget(dlg)
    dlg.model_combo.setCurrentIndex(_combo_settings(dlg).index(str(mine)))
    from profannotate.utils.paths import display_path

    assert dlg.model_path_label.text() == display_path(mine)
    dlg.keep_model_spin.setValue(0)
    dlg._save()
    settings._forget_store()
    assert settings.get("model/path") == str(mine)
    assert settings.get("performance/keep_model_minutes") == 0

    again = SettingsDialog(main_window)
    qtbot.addWidget(again)
    assert again.model_combo.currentData() == str(mine), "the saved model is selected"
    again._use_bundled_model()
    again._save()
    settings._forget_store()
    assert settings.get("model/path") == ""


def test_choose_adds_a_file_from_anywhere(
    qtbot, main_window, isolated_settings, monkeypatch
) -> None:
    import profannotate.core.inference.engine as engine
    from profannotate.ui.dialogs import settings_dialog
    from profannotate.ui.dialogs.settings_dialog import SettingsDialog

    monkeypatch.setattr(engine, "model_info", lambda p: {"path": str(p), "size_mb": 0.0})
    elsewhere = isolated_settings / "elsewhere" / "far.onnx"
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(b"x")
    monkeypatch.setattr(
        settings_dialog.QFileDialog, "getOpenFileName", lambda *a, **k: (str(elsewhere), "")
    )
    dlg = SettingsDialog(main_window)
    qtbot.addWidget(dlg)
    dlg._choose_model()
    assert dlg.model_combo.currentData() == str(elsewhere)
    assert "chosen file" in dlg.model_combo.currentText()
    dlg._save()
    settings._forget_store()
    assert settings.get("model/path") == str(elsewhere)


def test_model_info_shows_the_contract(qtbot, main_window, isolated_settings, monkeypatch) -> None:
    import profannotate.core.inference.engine as engine
    from profannotate.ui.dialogs.settings_dialog import SettingsDialog

    info = {
        "path": "/m/bad.onnx",
        "size_mb": 1.0,
        "keypoints": 7,
        "contract": ["no schema for K=7"],
    }
    monkeypatch.setattr(engine, "model_info", lambda p: dict(info, path=str(p)))
    folder = _user_models(isolated_settings)
    (folder / "bad.onnx").write_bytes(b"x")
    settings.set("model/path", str(folder / "bad.onnx"))
    dlg = SettingsDialog(main_window)
    qtbot.addWidget(dlg)
    dlg.tabs.setCurrentIndex(dlg._model_tab_index)
    qtbot.waitUntil(lambda: "contract" in dlg.model_info.text(), timeout=3000)
    assert "NOT met" in dlg.model_info.text() and "K=7" in dlg.model_info.text()


def test_paths_are_shown_without_the_home_folder(qtbot, main_window, isolated_settings) -> None:
    """The bundled model by name, everything else with ~ for the home
    folder: no user name in a screenshot or a screen share."""
    from pathlib import Path

    from profannotate.ui.dialogs.settings_dialog import SettingsDialog
    from profannotate.utils.paths import display_path

    assert display_path(Path.home() / "a" / "b.onnx") == str(Path("~") / "a" / "b.onnx")
    assert display_path("/elsewhere/c.onnx") == "/elsewhere/c.onnx"
    dlg = SettingsDialog(main_window)
    qtbot.addWidget(dlg)
    dlg.model_combo.setCurrentIndex(0)  # the bundled model
    assert dlg.model_path_label.text().startswith("Bundled with Prof Annotate: ")
    assert str(Path.home()) not in dlg.model_path_label.text()


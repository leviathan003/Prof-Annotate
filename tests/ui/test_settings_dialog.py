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


def test_model_info_loads_when_the_tab_opens(qtbot, main_window, isolated_settings, monkeypatch) -> None:
    import profannotate.core.inference.engine as engine
    from profannotate.ui.dialogs.settings_dialog import SettingsDialog

    calls: list[str] = []

    def _info(path):
        calls.append(str(path))
        return {"path": str(path), "size_mb": 1.0, "input": "1x3x640x640", "keypoints": 133, "nc": "1"}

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


def test_integration_tab_installs_and_removes(qtbot, main_window, isolated_settings, monkeypatch) -> None:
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

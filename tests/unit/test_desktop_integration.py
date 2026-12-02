"""Linux desktop integration: the .desktop entry and hicolor icons that give
the portable binary its menu entry and Wayland icon (plan 2.4)."""

from __future__ import annotations

import configparser

import pytest

from profannotate.config.constants import APP_ID
from profannotate.utils import desktop_integration as di
from profannotate.utils import settings


@pytest.fixture
def data_home(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(di, "_refresh_caches", lambda: None)
    settings._forget_store()
    yield tmp_path / "share"
    settings._forget_store()


def _entry(text: str) -> dict[str, str]:
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    cp.optionxform = str
    cp.read_string(text)
    return dict(cp["Desktop Entry"])


def test_template_names_the_app_id() -> None:
    entry = _entry(di.template_file().read_text(encoding="utf-8"))
    assert entry["Icon"] == APP_ID
    assert entry["StartupWMClass"] == APP_ID
    assert entry["Type"] == "Application"
    assert "Graphics" in entry["Categories"]
    # One main category, or menus may list the app more than once.
    main = {"AudioVideo", "Audio", "Video", "Development", "Education", "Game", "Graphics",
            "Network", "Office", "Science", "Settings", "System", "Utility"}
    assert len([c for c in entry["Categories"].split(";") if c in main]) == 1


def test_exec_quoting_follows_the_spec() -> None:
    assert di._exec_arg("/opt/app/ProfAnnotate") == "/opt/app/ProfAnnotate"
    # A space needs quotes; the string-value layer doubles the backslash-free text as is.
    assert di._exec_arg("/home/a b/ProfAnnotate") == '"/home/a b/ProfAnnotate"'
    # $ is escaped inside quotes, then that backslash is doubled for the file.
    assert di._exec_arg("/x/$HOME/app") == '"/x/\\\\$HOME/app"'
    assert di._exec_arg("/x/100%/app") == "/x/100%%/app"


def test_render_fills_exec_tryexec_and_version() -> None:
    entry = _entry(di.render_entry(["/opt/My Apps/ProfAnnotate-linux-x86_64"]))
    assert entry["Exec"] == '"/opt/My Apps/ProfAnnotate-linux-x86_64"'
    assert entry["TryExec"] == "/opt/My Apps/ProfAnnotate-linux-x86_64"
    assert "@" not in "".join(entry.values())


def test_install_is_current_and_uninstall(data_home) -> None:
    cmd = ["/opt/ProfAnnotate"]
    assert not di.is_installed()
    written = di.install(cmd)
    assert (data_home / "applications" / f"{APP_ID}.desktop") in written
    for size in (16, 48, 256, 512):
        assert (data_home / "icons" / "hicolor" / f"{size}x{size}" / "apps" / f"{APP_ID}.png").is_file()
    assert di.is_current(cmd)
    assert not di.is_current(["/elsewhere/ProfAnnotate"]), "a moved binary needs a new entry"
    di.uninstall()
    assert not di.is_installed()
    assert not list((data_home / "icons").rglob("*.png"))


def test_auto_integrate_only_for_the_packaged_binary(data_home, monkeypatch) -> None:
    import profannotate.utils.logger as logger_mod

    monkeypatch.setattr(di, "supported", lambda: True)
    monkeypatch.setattr(logger_mod, "is_packaged", lambda: False)
    assert di.auto_integrate() is False and not di.is_installed()

    monkeypatch.setattr(logger_mod, "is_packaged", lambda: True)
    monkeypatch.setattr(di, "_binary_path", lambda: "/opt/ProfAnnotate-linux-x86_64")
    assert di.auto_integrate() is True
    assert "Exec=/opt/ProfAnnotate-linux-x86_64" in di.desktop_file().read_text()
    assert di.auto_integrate() is False, "already current: nothing to write"

    monkeypatch.setattr(di, "_binary_path", lambda: "/new/place/ProfAnnotate-linux-x86_64")
    assert di.auto_integrate() is True, "the binary moved"
    assert "/new/place/" in di.desktop_file().read_text()


def test_auto_integrate_respects_the_setting(data_home, monkeypatch) -> None:
    import profannotate.utils.logger as logger_mod

    monkeypatch.setattr(di, "supported", lambda: True)
    monkeypatch.setattr(logger_mod, "is_packaged", lambda: True)
    settings.set("integration/enabled", False)
    assert di.auto_integrate() is False and not di.is_installed()


def test_source_runs_launch_main_py(monkeypatch) -> None:
    import profannotate.utils.logger as logger_mod

    monkeypatch.setattr(logger_mod, "is_packaged", lambda: False)
    cmd = di.launch_command()
    assert cmd[1].endswith("main.py")


def test_bundled_icon_has_every_size(qapp) -> None:
    icon = di.bundled_icon()
    assert not icon.isNull()
    sizes = {s.width() for s in icon.availableSizes()}
    assert {16, 32, 48, 256} <= sizes

"""Per-user locations follow XDG on Linux and APPDATA/LOCALAPPDATA on Windows
(plan 2.4)."""

from __future__ import annotations

from pathlib import Path

from profannotate.utils import paths


def _home(monkeypatch, home: Path) -> None:
    """Path.home() reads HOME on POSIX and USERPROFILE on Windows."""
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))


def test_linux_locations_follow_xdg(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(paths.sys, "platform", "linux")
    for var, sub in (
        ("XDG_CONFIG_HOME", "c"),
        ("XDG_STATE_HOME", "s"),
        ("XDG_CACHE_HOME", "k"),
        ("XDG_DATA_HOME", "d"),
    ):
        monkeypatch.setenv(var, str(tmp_path / sub))
    assert paths.user_config_dir() == tmp_path / "c" / "profannotate"
    assert paths.user_state_dir() == tmp_path / "s" / "profannotate"
    assert paths.user_cache_dir() == tmp_path / "k" / "profannotate"
    assert paths.user_data_home() == tmp_path / "d"
    assert paths.sessions_dir() == tmp_path / "s" / "profannotate" / "sessions"
    assert paths.settings_file() == tmp_path / "c" / "profannotate" / "settings.ini"


def test_linux_defaults_and_relative_xdg_ignored(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(paths.sys, "platform", "linux")
    _home(monkeypatch, tmp_path)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", "relative/state")  # invalid per spec
    assert paths.user_config_dir() == tmp_path / ".config" / "profannotate"
    assert paths.user_state_dir() == tmp_path / ".local" / "state" / "profannotate"


def test_windows_locations(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(paths.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    assert paths.user_config_dir() == tmp_path / "Roaming" / "ProfAnnotate"
    assert paths.user_state_dir() == tmp_path / "Local" / "ProfAnnotate" / "state"
    assert paths.user_cache_dir() == tmp_path / "Local" / "ProfAnnotate" / "cache"


def test_legacy_dir_is_home_dot_profannotate(monkeypatch, tmp_path) -> None:
    _home(monkeypatch, tmp_path)
    assert paths.legacy_dir() == Path(tmp_path) / ".profannotate"

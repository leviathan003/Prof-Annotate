"""
profannotate/utils/paths.py
Per-user locations, in the places each platform expects:

  what        Linux / other POSIX                      Windows
  settings    $XDG_CONFIG_HOME/profannotate            %APPDATA%\\ProfAnnotate
  state       $XDG_STATE_HOME/profannotate             %LOCALAPPDATA%\\ProfAnnotate\\state
              (crash sessions, logs)
  cache       $XDG_CACHE_HOME/profannotate             %LOCALAPPDATA%\\ProfAnnotate\\cache
              (index cache: always safe to delete)
  data home   $XDG_DATA_HOME                           (unused)
              (.desktop file and icons, Linux only)

XDG defaults: ~/.config, ~/.local/state, ~/.cache, ~/.local/share. These are
the locations QStandardPaths gives (AppConfigLocation, AppLocalDataLocation,
CacheLocation); they are read from the environment on every call instead, so
a test or benchmark that redirects HOME / XDG_* / APPDATA / LOCALAPPDATA gets
its own directories on every platform (QStandardPaths ignores %APPDATA% on
Windows). Nothing here creates a directory.

Before v2 everything lived in ~/.profannotate (`LEGACY_DIR`);
utils.settings.migrate_legacy moves it over once.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _win_base(var: str, *fallback: str) -> Path:
    return Path(os.environ.get(var) or str(Path.home().joinpath(*fallback)))


def _xdg(var: str, *fallback: str) -> Path:
    value = os.environ.get(var, "")
    # The XDG spec says relative paths are invalid and must be ignored.
    return Path(value) if value and os.path.isabs(value) else Path.home().joinpath(*fallback)


def user_config_dir() -> Path:
    if sys.platform == "win32":
        return _win_base("APPDATA", "AppData", "Roaming") / "ProfAnnotate"
    return _xdg("XDG_CONFIG_HOME", ".config") / "profannotate"


def user_state_dir() -> Path:
    if sys.platform == "win32":
        return _win_base("LOCALAPPDATA", "AppData", "Local") / "ProfAnnotate" / "state"
    return _xdg("XDG_STATE_HOME", ".local", "state") / "profannotate"


def user_cache_dir() -> Path:
    """The app's cache directory (not created)."""
    if sys.platform == "win32":
        return _win_base("LOCALAPPDATA", "AppData", "Local") / "ProfAnnotate" / "cache"
    return _xdg("XDG_CACHE_HOME", ".cache") / "profannotate"


def user_data_home() -> Path:
    """$XDG_DATA_HOME: where .desktop files and hicolor icons are installed."""
    return _xdg("XDG_DATA_HOME", ".local", "share")


def sessions_dir() -> Path:
    """Crash-recovery sessions, one JSON file per dataset."""
    return user_state_dir() / "sessions"


def log_dir() -> Path:
    return user_state_dir()


def settings_file() -> Path:
    return user_config_dir() / "settings.ini"


def legacy_dir() -> Path:
    """Where v1 kept preferences, layout, sessions and logs."""
    return Path.home() / ".profannotate"

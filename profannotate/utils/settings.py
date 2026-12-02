"""
profannotate/utils/settings.py
Application settings: one INI file read and written through QSettings, at
utils.paths.settings_file() (~/.config/profannotate/settings.ini on Linux,
%APPDATA%\\ProfAnnotate\\settings.ini on Windows).

Every key has a default in `DEFAULTS`, which also fixes its type: `get`
always returns that type (INI stores text; a hand-edited or broken value
falls back to the default). Lists of ints are stored as "1,2,3".

`migrate_legacy()` runs once at startup: it brings v1's ~/.profannotate
preferences.json and layout.json into the settings and moves its crash
sessions to the state directory. The old directory is left in place.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from profannotate.utils.paths import legacy_dir, sessions_dir, settings_file

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    # General
    "general/annotator_name": "",
    "general/annotator_email": "",
    "general/claim_batch": 25,  # images taken by "Claim the next batch"
    # Appearance (applied at startup)
    "appearance/ui_scale": 1.0,  # multiplies the platform scale factor
    "appearance/font_size": 0,  # base point size; 0 = from the screen's DPI
    # Performance
    "performance/inference_threads": 0,  # 0 = onnxruntime's default
    "performance/cache_budget_mb": 0,  # decoded-image cache; 0 = by device class
    "performance/prefetch_window": 12,  # neighbours decoded ahead
    # Model kept loaded after an auto-annotate (~200 MB while loaded); 0 = unload.
    "performance/keep_model_minutes": 2,
    # Model
    "model/path": "",  # "" = the bundled default; "bundled:<file>" or an absolute path
    # Linux desktop integration (.desktop + icons in ~/.local/share)
    "integration/enabled": True,
    # App state
    "app/tutorial_seen": False,
    "app/legacy_migrated": False,
    # Window layout
    "layout/splitter": [],
    "layout/right_splitter": [],
    "layout/geometry": "",
    "layout/workshop_collapsed": False,  # Prof.'s workshop folded away
    "layout/inspector_tab": 0,  # the inspector tab shown last
}

_qsettings = None
_qsettings_path: Path | None = None


def _store():
    """The QSettings object for the current settings file."""
    global _qsettings, _qsettings_path
    from PySide6.QtCore import QSettings

    path = settings_file()
    if _qsettings is None or _qsettings_path != path:
        _qsettings = QSettings(str(path), QSettings.Format.IniFormat)
        _qsettings_path = path
    return _qsettings


def _coerce(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    try:
        if isinstance(default, bool):
            if isinstance(raw, str):
                return raw.strip().lower() in ("1", "true", "yes", "on")
            return bool(raw)
        if isinstance(default, int):
            return int(float(raw))
        if isinstance(default, float):
            return float(raw)
        if isinstance(default, list):
            if isinstance(raw, (list, tuple)):
                items = raw
            else:
                items = [p for p in str(raw).split(",") if p.strip()]
            return [int(float(x)) for x in items]
        return str(raw)
    except (TypeError, ValueError):
        return default


def get(key: str) -> Any:
    """The value of `key` (one of DEFAULTS), typed like its default."""
    default = DEFAULTS[key]
    return _coerce(_store().value(key), default)


def set(key: str, value: Any) -> None:  # noqa: A001 - module-level API
    """Store `value` under `key` and write the file at once."""
    if key not in DEFAULTS:
        raise KeyError(key)
    default = DEFAULTS[key]
    if isinstance(default, list):
        value = ",".join(str(int(v)) for v in value)
    elif isinstance(default, bool):
        value = "true" if value else "false"
    store = _store()
    store.setValue(key, value)
    store.sync()


def reset(key: str) -> None:
    store = _store()
    store.remove(key)
    store.sync()


def is_set(key: str) -> bool:
    return _store().contains(key)


def status_ok() -> bool:
    """False when the settings file couldn't be written or read."""
    from PySide6.QtCore import QSettings

    return _store().status() == QSettings.Status.NoError


def _forget_store() -> None:
    """Tests: drop the cached QSettings so the next access re-reads the file."""
    global _qsettings, _qsettings_path
    _qsettings = None
    _qsettings_path = None


# ── git identity (default annotator) ──────────────────────────────────────────


def git_identity() -> tuple[str, str]:
    """(user.name, user.email) from the global git config, '' when unknown."""
    out = []
    for key in ("user.name", "user.email"):
        try:
            res = subprocess.run(
                ["git", "config", "--global", "--get", key],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            out.append(res.stdout.strip() if res.returncode == 0 else "")
        except (OSError, subprocess.SubprocessError):
            out.append("")
    return out[0], out[1]


def annotator() -> tuple[str, str]:
    """The annotator's name and email: the settings, else git's identity."""
    name, email = get("general/annotator_name"), get("general/annotator_email")
    if name and email:
        return name, email
    git_name, git_email = git_identity()
    return name or git_name, email or git_email


# ── v1 migration ──────────────────────────────────────────────────────────────


def migrate_legacy() -> list[str]:
    """Bring ~/.profannotate's preferences, layout and sessions over, once.
    Returns what was migrated (for the log)."""
    if get("app/legacy_migrated"):
        return []
    done: list[str] = []
    old = legacy_dir()
    try:
        prefs = _read_json(old / "preferences.json")
        if prefs.get("tutorial_seen") and not is_set("app/tutorial_seen"):
            set("app/tutorial_seen", True)
            done.append("preferences")
        layout = _read_json(old / "layout.json")
        for src, key in (
            ("splitter", "layout/splitter"),
            ("right_splitter", "layout/right_splitter"),
            ("geometry", "layout/geometry"),
        ):
            if src in layout and not is_set(key):
                set(key, layout[src])
                done.append(f"layout.{src}")
        moved = _move_sessions(old / "sessions", sessions_dir())
        if moved:
            done.append(f"{moved} session(s)")
    except Exception:  # never block startup over an old file
        logger.exception("Migrating %s failed", old)
    set("app/legacy_migrated", True)
    if done:
        logger.info("Migrated from %s: %s", old, ", ".join(done))
    return done


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _move_sessions(src: Path, dst: Path) -> int:
    if not src.is_dir():
        return 0
    moved = 0
    for f in sorted(src.glob("*.json")):
        target = dst / f.name
        if target.exists():
            continue
        try:
            dst.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(target))
            moved += 1
        except OSError:
            logger.warning("Could not move session %s", f)
    return moved

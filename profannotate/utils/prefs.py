"""
profannotate/utils/prefs.py
Tiny JSON preferences store at PREFS_FILE — used for first-run flags
and other small bits of app state that aren't worth a config module.
"""

from __future__ import annotations

import json
from typing import Any

from profannotate.config.constants import APP_CACHE_DIR, PREFS_FILE
from profannotate.utils.fs import atomic_write_text


def load_prefs() -> dict[str, Any]:
    if not PREFS_FILE.exists():
        return {}
    try:
        data = json.loads(PREFS_FILE.read_text(encoding="utf-8"))
        # valid JSON that isn't a mapping (null, [], "x") would crash get/set
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_prefs(data: dict[str, Any]) -> None:
    try:
        APP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_text(PREFS_FILE, json.dumps(data, indent=2))
    except OSError:
        pass


def get_pref(key: str, default: Any = None) -> Any:
    return load_prefs().get(key, default)


def set_pref(key: str, value: Any) -> None:
    data = load_prefs()
    data[key] = value
    save_prefs(data)

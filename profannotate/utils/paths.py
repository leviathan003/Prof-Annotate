"""
profannotate/utils/paths.py
Per-user directories for data the app can rebuild at any time.

Resolved on every call from the environment, so a test or benchmark that
redirects HOME / XDG / LOCALAPPDATA before calling gets its own directory.
Plan step 2.4 moves settings and sessions to the platform locations; caches
already live there:

  Linux / other POSIX   $XDG_CACHE_HOME/profannotate   (default ~/.cache/profannotate)
  Windows               %LOCALAPPDATA%\\ProfAnnotate\\cache
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def user_cache_dir() -> Path:
    """The app's cache directory (not created)."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "ProfAnnotate" / "cache"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "profannotate"

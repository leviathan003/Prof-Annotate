#!/usr/bin/env python3
"""
build/build_windows.py — Windows build entry point (compatibility shim).

All Nuitka configuration lives in build/nuitka_build.py, shared with the Linux
build. Produces ProfAnnotate-windows-x64.exe (CPU-only, app icon embedded) in
the repo root.

Usage (from an activated env with `pip install -e .` plus nuitka, ordered-set,
zstandard installed):
    python build\\build_windows.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nuitka_build import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

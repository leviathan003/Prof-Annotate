"""Entry point wiring: the app must be launchable from the installed package."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_console_script_target_is_importable() -> None:
    tomllib = pytest.importorskip("tomllib")  # stdlib on 3.11+
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
    module, func = scripts["profannotate"].split(":")
    mod = importlib.import_module(module)
    assert callable(getattr(mod, func))


def test_app_module_does_not_depend_on_repo_main_py() -> None:
    src = (ROOT / "profannotate" / "app.py").read_text()
    assert "main.py" not in src.split('"""', 2)[2], "app.py must not load the repo-root main.py"


def test_main_py_shim_delegates_to_package() -> None:
    src = (ROOT / "main.py").read_text()
    assert "from profannotate.app import main" in src


def test_app_id_is_reverse_dns() -> None:
    from profannotate.config.constants import APP_ID

    parts = APP_ID.split(".")
    assert len(parts) >= 3 and all(parts), APP_ID
    assert " " not in APP_ID


def test_python_version_supported() -> None:
    assert sys.version_info >= (3, 10)

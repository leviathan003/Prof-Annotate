"""Every module in the package must import cleanly (catches broken refactors,
missing imports after lint fixes, and circular imports)."""

from __future__ import annotations

import importlib
import pkgutil

import pytest

import profannotate

MODULES = sorted(
    m.name for m in pkgutil.walk_packages(profannotate.__path__, prefix="profannotate.")
)


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)

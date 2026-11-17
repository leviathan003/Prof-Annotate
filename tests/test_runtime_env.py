"""In-process replacement for the old AppImage AppRun environment setup."""

from __future__ import annotations

import sys

import pytest

from profannotate import app

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux-only env")


def test_wayland_session_prefers_wayland_with_xcb_fallback(monkeypatch) -> None:
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    app._configure_runtime_env()
    assert app.os.environ["QT_QPA_PLATFORM"] == "wayland;xcb"


def test_x11_session_uses_xcb(monkeypatch) -> None:
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    app._configure_runtime_env()
    assert app.os.environ["QT_QPA_PLATFORM"] == "xcb"


def test_explicit_platform_is_respected(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    app._configure_runtime_env()
    assert app.os.environ["QT_QPA_PLATFORM"] == "offscreen"

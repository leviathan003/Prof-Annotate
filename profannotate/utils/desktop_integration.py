"""
profannotate/utils/desktop_integration.py
The app's icon, and on Linux its desktop entry.

An ELF binary can't carry an icon the way a Windows exe does, and Wayland has
no per-window icon: Hyprland, KDE and GNOME look up the .desktop file named
after the window's app_id (`APP_ID`, set by app.py with setDesktopFileName)
and show its `Icon=`. So the app installs, in $XDG_DATA_HOME
(~/.local/share):

  applications/<APP_ID>.desktop               from packaging/linux/<APP_ID>.desktop
  icons/hicolor/<N>x<N>/apps/<APP_ID>.png     from assets/icons/profannotate-<N>.png

The packaged binary does this on its first run, and again whenever the entry
no longer matches (the binary moved, a new version), unless switched off in
Settings > Integration. From source, the same tab installs it on request,
with Exec= pointing at this Python and main.py.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from profannotate.config.constants import APP_ID, APP_VERSION, ICONS_DIR, PACKAGING_DIR
from profannotate.utils.fs import atomic_write_text
from profannotate.utils.paths import user_data_home

logger = logging.getLogger(__name__)

ICON_SIZES = (16, 24, 32, 48, 64, 128, 256, 512)

# Characters that make the Desktop Entry spec require a quoted argument.
_RESERVED = set(" \t\n\"'\\><~|&;$*?#()`")


# ── icon ──────────────────────────────────────────────────────────────────────


def bundled_icon():
    """The app icon from the PNGs shipped in assets/icons (SVG as fallback)."""
    from PySide6.QtGui import QIcon

    icon = QIcon()
    for size in ICON_SIZES:
        png = ICONS_DIR / f"profannotate-{size}.png"
        if png.is_file():
            icon.addFile(str(png))
    svg = ICONS_DIR / "profannotate.svg"
    if icon.isNull() and svg.is_file():
        icon = QIcon(str(svg))
    return icon


def app_icon():
    """The installed theme icon when there is one, else the bundled one."""
    from PySide6.QtGui import QIcon

    return QIcon.fromTheme(APP_ID, bundled_icon())


# ── desktop entry (Linux) ─────────────────────────────────────────────────────


def supported() -> bool:
    return sys.platform.startswith("linux")


def desktop_file() -> Path:
    return user_data_home() / "applications" / f"{APP_ID}.desktop"


def icon_file(size: int) -> Path:
    return user_data_home() / "icons" / "hicolor" / f"{size}x{size}" / "apps" / f"{APP_ID}.png"


def template_file() -> Path:
    return PACKAGING_DIR / "linux" / f"{APP_ID}.desktop"


def _binary_path() -> str:
    """The packaged binary as the annotator started it. Nuitka onefile keeps
    the binary's own path in sys.argv[0] (sys.executable is the unpacked
    runtime, deleted at exit)."""
    argv0 = sys.argv[0] if sys.argv and sys.argv[0] else sys.executable
    if os.sep not in argv0:
        argv0 = shutil.which(argv0) or argv0
    return os.path.realpath(argv0)


def launch_command() -> list[str]:
    """How a launcher should start this copy of the app."""
    from profannotate.utils.logger import is_packaged

    if is_packaged():
        return [_binary_path()]
    main_py = Path(__file__).resolve().parents[2] / "main.py"
    return [os.path.realpath(sys.executable), str(main_py)]


def _exec_arg(arg: str) -> str:
    """One Exec= argument, quoted and escaped as the Desktop Entry spec says:
    reserved characters need double quotes, inside which ", `, $ and \\ are
    backslash-escaped; then the string-value escape doubles every backslash;
    a literal % is written %%."""
    arg = arg.replace("%", "%%")
    if any(c in _RESERVED for c in arg):
        inner = "".join("\\" + c if c in '"`$\\' else c for c in arg)
        arg = f'"{inner}"'
    return arg.replace("\\", "\\\\")


def render_entry(command: list[str] | None = None) -> str:
    command = command or launch_command()
    text = template_file().read_text(encoding="utf-8")
    return (
        text.replace("@EXEC@", " ".join(_exec_arg(a) for a in command))
        .replace("@TRYEXEC@", command[0].replace("\\", "\\\\"))
        .replace("@VERSION@", APP_VERSION)
    )


def is_installed() -> bool:
    return desktop_file().is_file()


def is_current(command: list[str] | None = None) -> bool:
    """The entry and every icon are in place and match this copy."""
    try:
        if desktop_file().read_text(encoding="utf-8") != render_entry(command):
            return False
    except OSError:
        return False
    for size in ICON_SIZES:
        src, dst = ICONS_DIR / f"profannotate-{size}.png", icon_file(size)
        if src.is_file() and (not dst.is_file() or dst.stat().st_size != src.stat().st_size):
            return False
    return True


def install(command: list[str] | None = None) -> list[Path]:
    """Write the icons and the desktop entry; returns what was written.
    Raises OSError when ~/.local/share isn't writable."""
    written: list[Path] = []
    for size in ICON_SIZES:
        src = ICONS_DIR / f"profannotate-{size}.png"
        if not src.is_file():
            continue
        dst = icon_file(size)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        written.append(dst)
    entry = desktop_file()
    atomic_write_text(entry, render_entry(command), mkdir=True)
    written.append(entry)
    _refresh_caches()
    logger.info("Desktop integration installed: %s", entry)
    return written


def uninstall() -> list[Path]:
    removed: list[Path] = []
    for path in [desktop_file(), *(icon_file(s) for s in ICON_SIZES)]:
        try:
            path.unlink()
            removed.append(path)
        except FileNotFoundError:
            pass
    if removed:
        _refresh_caches()
        logger.info("Desktop integration removed (%d files)", len(removed))
    return removed


def _refresh_caches() -> None:
    """Best effort, in the background: launchers that cache the menu or the
    icon theme pick the change up sooner. Never blocks startup."""
    data = user_data_home()
    jobs = []
    if shutil.which("update-desktop-database"):
        jobs.append(["update-desktop-database", "-q", str(data / "applications")])
    hicolor = data / "icons" / "hicolor"
    if shutil.which("gtk-update-icon-cache") and (hicolor / "index.theme").is_file():
        jobs.append(["gtk-update-icon-cache", "-q", "-t", "-f", str(hicolor)])
    if not jobs:
        return

    def _run() -> None:
        for cmd in jobs:
            try:
                subprocess.run(cmd, timeout=10, check=False, capture_output=True)
            except (OSError, subprocess.SubprocessError):
                pass

    threading.Thread(target=_run, name="desktop-cache-refresh", daemon=True).start()


def auto_integrate() -> bool:
    """First run of the packaged Linux binary (or after it moved): install
    the desktop entry and icons. True when something was written."""
    from profannotate.utils import settings
    from profannotate.utils.logger import is_packaged

    if not (supported() and is_packaged() and settings.get("integration/enabled")):
        return False
    if is_current():
        return False
    try:
        install()
    except OSError as exc:
        logger.warning("Desktop integration failed: %s", exc)
        return False
    return True

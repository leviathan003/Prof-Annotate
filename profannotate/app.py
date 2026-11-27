"""
profannotate/app.py
Application entry point.

Used by the `profannotate` console script (pyproject `[project.scripts]`), by
`python -m profannotate.app`, and by the thin `main.py` shim at the repo root
that the Nuitka builds compile. Living inside the package means wheel / AUR /
Flatpak installs work without the repo checkout next to them.
"""

import os
import sys
from pathlib import Path


def _setup_paths() -> None:
    import sys

    # _MEIPASS is PyInstaller-only; Nuitka builds set sys.frozen without it.
    meipass = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and meipass:
        root = Path(meipass)
    else:
        # profannotate/app.py -> repo (or bundle) root
        root = Path(__file__).resolve().parent.parent

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _preload_pil() -> None:
    """Force PIL.Image and all plugins to load in the main thread
    before any worker threads start. Prevents frozen-import races."""
    try:
        import PIL.BmpImagePlugin
        import PIL.GifImagePlugin
        import PIL.Image
        import PIL.JpegImagePlugin
        import PIL.PngImagePlugin
        import PIL.PpmImagePlugin
        import PIL.TiffImagePlugin
        import PIL.WebPImagePlugin

        PIL.Image.init()  # registers all format plugins
    except Exception:
        pass


def _redirect_output_to_launch_log() -> None:
    """Packaged builds started from a launcher/file manager have no terminal:
    stdout/stderr are closed (Windows GUI exe) or go nowhere. Send them — at the
    Python *and* C level — to launch.log in the state directory
    (~/.local/state/profannotate on Linux, %LOCALAPPDATA%\\ProfAnnotate\\state
    on Windows) so native crashes and uncaught tracebacks are recoverable (CI's
    smoke test greps this file)."""
    from profannotate.utils.paths import log_dir

    try:
        if sys.stdout is not None and sys.stdout.isatty():
            return  # launched from a terminal: keep output visible there
    except (AttributeError, ValueError):
        pass
    try:
        log_dir().mkdir(parents=True, exist_ok=True)
        log = open(log_dir() / "launch.log", "a", buffering=1, encoding="utf-8")  # noqa: SIM115
    except OSError:
        return
    try:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    except OSError:
        pass  # no fds 1/2 (Windows GUI subsystem) — Python-level redirect below still works
    sys.stdout = sys.stderr = log


def _configure_runtime_env() -> None:
    """Environment the old AppImage AppRun used to provide, now done in-process
    so the bare binary behaves identically on Hyprland / KDE / GNOME / X11."""
    os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")
    if sys.platform.startswith("linux"):
        if not os.environ.get("QT_QPA_PLATFORM"):
            # Native Wayland when available, with an automatic xcb fallback if
            # the wayland plugin can't connect (e.g. a broken compositor setup).
            os.environ["QT_QPA_PLATFORM"] = (
                "wayland;xcb" if os.environ.get("WAYLAND_DISPLAY") else "xcb"
            )
        from profannotate.utils.logger import is_packaged

        if is_packaged() and os.path.isdir("/etc/fonts"):
            os.environ.setdefault("FONTCONFIG_PATH", "/etc/fonts")


def configure_identity(app) -> None:
    """Names, app id and icon, so every desktop matches the window to its
    .desktop file (and so to its icon):

    - Wayland: the app_id is the desktop file name (Hyprland reports it as
      the window class; KDE and GNOME look the entry up by it);
    - X11 / XWayland: Qt sends the application name as the WM_CLASS class,
      which the entry's StartupWMClass must match, so it is the app id too.
      Nothing user-facing reads the application name (titles use APP_NAME).

    No applicationDisplayName: Qt would append it to every window title
    ("Prof Annotate v2 — Prof Annotate")."""
    from PySide6.QtGui import QGuiApplication

    from profannotate.config.constants import (
        APP_ID,
        APP_ORGANIZATION,
        APP_ORGANIZATION_DOMAIN,
        APP_VERSION,
    )
    from profannotate.utils.desktop_integration import app_icon

    app.setApplicationName(APP_ID)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName(APP_ORGANIZATION)
    app.setOrganizationDomain(APP_ORGANIZATION_DOMAIN)
    if QGuiApplication.desktopFileName() != APP_ID:
        QGuiApplication.setDesktopFileName(APP_ID)
    if sys.platform == "win32":
        # Groups the taskbar button under the exe's own icon, not python's.
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except (AttributeError, OSError):
            pass
    app.setWindowIcon(app_icon())


def _apply_ui_scale(factor: float) -> None:
    """Settings > Appearance > UI scale, on top of the platform's own scale.
    Must run before the QApplication exists. An explicit QT_SCALE_FACTOR in
    the environment wins."""
    if factor and abs(factor - 1.0) > 1e-3 and "QT_SCALE_FACTOR" not in os.environ:
        os.environ["QT_SCALE_FACTOR"] = f"{max(0.5, min(3.0, factor)):.2f}"


def _dpi_font_size(app) -> int:
    base_pt = 11
    screen = app.primaryScreen()
    if screen:
        dpi = screen.logicalDotsPerInch()
        if dpi >= 192:
            base_pt = 15
        elif dpi >= 144:
            base_pt = 13
        elif dpi >= 120:
            base_pt = 12
    return base_pt


def main() -> int:
    _setup_paths()

    from profannotate.utils.logger import is_packaged

    if is_packaged():
        _redirect_output_to_launch_log()
    _configure_runtime_env()
    _preload_pil()

    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication

    from profannotate.config.constants import (
        FONTS_DIR,
        STYLES_DIR,
        WINDOW_MIN_HEIGHT,
        WINDOW_MIN_WIDTH,
    )
    from profannotate.utils import settings

    settings.migrate_legacy()  # v1's ~/.profannotate, once
    _apply_ui_scale(settings.get("appearance/ui_scale"))

    # Before the QApplication: Qt registers the app id with the desktop
    # portal while it starts, and a second id later is refused.
    from PySide6.QtGui import QGuiApplication

    from profannotate.config.constants import APP_ID

    QGuiApplication.setDesktopFileName(APP_ID)
    app = QApplication(sys.argv)
    configure_identity(app)

    base_pt = settings.get("appearance/font_size")
    if base_pt <= 0:
        base_pt = _dpi_font_size(app)
    scale = base_pt / 11.0

    # Load Ubuntu Sans Mono — only the variable fonts (one upright + one
    # italic). The variable font covers every weight, so loading the 8 static
    # TTFs as well is pure startup overhead. This trims 5–8× the font-parse
    # cost on cold launch.
    ubuntu_mono_dir = FONTS_DIR / "Ubuntu_Sans_Mono"
    font_family = None

    if ubuntu_mono_dir.exists():
        variable_fonts = [
            ubuntu_mono_dir / "UbuntuSansMono-VariableFont_wght.ttf",
            ubuntu_mono_dir / "UbuntuSansMono-Italic-VariableFont_wght.ttf",
        ]
        for ttf in variable_fonts:
            if not ttf.exists():
                continue
            fid = QFontDatabase.addApplicationFont(str(ttf))
            if fid != -1 and font_family is None:
                families = QFontDatabase.applicationFontFamilies(fid)
                if families:
                    font_family = families[0]

    base_font = None
    if font_family:
        base_font = QFont(font_family, base_pt)
    else:
        for family in (
            "Ubuntu Sans Mono",
            "Cascadia Code",
            "JetBrains Mono",
            "Consolas",
            "Courier New",
        ):
            if QFontDatabase.hasFamily(family):
                base_font = QFont(family, base_pt)
                break
    if base_font is not None:
        base_font.setWeight(QFont.Weight.Medium)
        app.setFont(base_font)

    # Apply QSS theme — scale font-size declarations to match the chosen base.
    qss_path = STYLES_DIR / "dark_theme.qss"
    if qss_path.exists():
        import re

        qss_text = qss_path.read_text(encoding="utf-8")

        def _scale_px(match: "re.Match[str]") -> str:
            px = int(match.group(1))
            return f"font-size: {max(8, round(px * scale))}px"

        qss_text = re.sub(r"font-size:\s*(\d+)px", _scale_px, qss_text)
        app.setStyleSheet(qss_text)

    from profannotate.utils.desktop_integration import auto_integrate

    auto_integrate()  # packaged Linux binary: menu entry + icon, first run

    from profannotate.ui.dialogs.splash_screen import SplashScreen
    from profannotate.ui.main_window import MainWindow
    from profannotate.ui.prof_watcher import install_prof_watcher

    # Holds a hard reference so Qt doesn't garbage-collect the filter.
    _prof_watcher = install_prof_watcher(app)  # noqa: F841

    window = MainWindow()
    window.setMinimumSize(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)

    splash = SplashScreen(duration_ms=1400)

    def _reveal_main_window() -> None:
        window.show()
        window.raise_()
        window.activateWindow()
        # Tutorial fires only on first run (or via the in-app replay button).
        window.maybe_show_first_run_tutorial()

    splash.start(on_dismiss=_reveal_main_window)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

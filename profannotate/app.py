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


SPLASH_MIN_MS = 600  # the splash is readable, never a fixed delay on top of the build

_USAGE = """usage: ProfAnnotate [--version | --self-test | --integrate | --remove-integration]

Without an option the app starts.
  --self-test           check the model, image decoding and Qt load (no window)
On Linux:
  --integrate           add the menu entry and icon now (install.sh runs this)
  --remove-integration  remove them, and stop adding them on start"""


def _cli(argv: list[str]) -> int | None:
    """Commands that run without the GUI; None means start the app."""
    args = [a for a in argv if a.startswith("-")]
    if not args:
        return None
    from profannotate.config.constants import APP_NAME, APP_VERSION

    if args[0] in ("-h", "--help"):
        print(_USAGE)
        return 0
    if args[0] in ("-V", "--version"):
        print(f"{APP_NAME} {APP_VERSION}")
        return 0
    if args[0] == "--self-test":
        from profannotate import selftest

        return selftest.run()
    if args[0] in ("--integrate", "--remove-integration"):
        from profannotate.utils import desktop_integration as di
        from profannotate.utils import settings

        if not di.supported():
            print("Desktop integration is for Linux; Windows reads the exe's own icon.")
            return 1
        if args[0] == "--integrate":
            try:
                written = di.install()
            except OSError as exc:
                print(f"Could not write the menu entry: {exc}", file=sys.stderr)
                return 1
            settings.set("integration/enabled", True)
            print(f"Menu entry: {di.desktop_file()} ({len(written)} files)")
        else:
            removed = di.uninstall()
            settings.set("integration/enabled", False)
            print(f"Removed {len(removed)} file(s); the app won't add them again on start.")
        return 0
    # Unknown options (Qt's own, like -platform) go to the QApplication.
    return None


def _prune_old_unpacks_in_background() -> None:
    import threading

    from profannotate.utils.paths import prune_old_unpacks

    threading.Thread(target=prune_old_unpacks, name="prune-unpacks", daemon=True).start()


def main() -> int:
    _setup_paths()
    code = _cli(sys.argv[1:])
    if code is not None:
        return code

    from profannotate.utils.logger import is_packaged

    if is_packaged():
        _redirect_output_to_launch_log()
    _configure_runtime_env()

    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication

    from profannotate.config.constants import (
        FONTS_DIR,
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

    # The stylesheet is rendered from the design tokens at this UI scale
    # (profannotate/ui/theme, assets/styles/theme.qss.tmpl).
    from profannotate.ui.theme import apply_theme

    apply_theme(app, scale)

    from profannotate.utils.desktop_integration import auto_integrate

    auto_integrate()  # packaged Linux binary: menu entry + icon, first run

    from profannotate.ui.dialogs.splash_screen import SplashScreen
    from profannotate.ui.prof_watcher import install_prof_watcher

    # Holds a hard reference so Qt doesn't garbage-collect the filter.
    _prof_watcher = install_prof_watcher(app)  # noqa: F841

    # The splash goes up first and the window is built behind it: the
    # annotator sees Prof. at once instead of waiting on a blank screen, and
    # the window shows as soon as it is ready (the splash stays at least
    # SPLASH_MIN_MS so it can be read, instead of a fixed wait after the build).
    splash = SplashScreen(duration_ms=SPLASH_MIN_MS)
    splash.start()
    # Behind the splash, still before any worker thread exists.
    _preload_pil()

    from profannotate.ui.main_window import MainWindow

    window = MainWindow()
    window.setMinimumSize(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)

    def _reveal_main_window() -> None:
        window.show()
        window.raise_()
        window.activateWindow()
        # Tutorial fires only on first run (or via the in-app replay button).
        window.maybe_show_first_run_tutorial()
        if is_packaged():  # unpacks of older builds, later and off the GUI thread
            QTimer.singleShot(15_000, _prune_old_unpacks_in_background)

    splash.finish(_reveal_main_window)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

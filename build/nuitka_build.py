#!/usr/bin/env python3
"""
build/nuitka_build.py — the single Nuitka build driver for both release targets.

    Linux   -> ProfAnnotate-linux-<arch>        (portable onefile ELF binary)
    Windows -> ProfAnnotate-windows-x64.exe     (portable onefile exe, icon embedded)

Both are CPU-only (onnxruntime CPU wheel). The artifact is written to the repo
root, where CI's smoke test and artifact upload pick it up.

Linux builds should run through build/build_linux.sh (or the manylinux
container wrapper build/build_in_container.sh), which handle patchelf and the
low-glibc toolchain; Windows builds run this file directly (build_windows.py is
a compatibility shim).

Usage:
    python build/nuitka_build.py            # build for the current platform
    python build/nuitka_build.py --dry-run  # print the Nuitka command only
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_icons import make_icons  # noqa: E402

IS_WINDOWS = sys.platform == "win32"
DIST = ROOT / ("dist_nuitka_win" if IS_WINDOWS else "dist_nuitka")
ICON_DIR = ROOT / "build" / "icons"


def log(msg: str) -> None:
    print(f"==> {msg}", flush=True)


def read_constant(name: str) -> str:
    """Read a string constant from profannotate/config/constants.py without
    importing the package (keeps the build independent of runtime imports)."""
    src = (ROOT / "profannotate" / "config" / "constants.py").read_text(encoding="utf-8")
    m = re.search(rf'^{name}\s*=\s*"([^"]+)"', src, re.MULTILINE)
    if not m:
        raise SystemExit(f"constant {name} not found in constants.py")
    return m.group(1)


def numeric_version(version: str) -> str:
    """'1.1.0' / '2.0.0-beta.1' -> '1.1.0.0' / '2.0.0.0' (Windows version resources)."""
    nums = [int(x) for x in re.findall(r"\d+", version.split("-")[0])][:4]
    return ".".join(str(n) for n in nums + [0] * (4 - len(nums)))


def ensure_cpu_onnxruntime() -> None:
    """v2 is CPU-only. A leftover onnxruntime-gpu would shadow the CPU wheel's
    `onnxruntime` module and get bundled instead — refuse to build with it."""
    probe = subprocess.run(
        [sys.executable, "-m", "pip", "show", "onnxruntime-gpu"],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0:
        raise SystemExit(
            "onnxruntime-gpu is installed in this environment. v2 builds are CPU-only:\n"
            f"  {sys.executable} -m pip uninstall -y onnxruntime-gpu\n"
            f'  {sys.executable} -m pip install --force-reinstall "onnxruntime>=1.17.0"'
        )
    device = subprocess.run(
        [sys.executable, "-c", "import onnxruntime as o; print(o.get_device(), o.__version__)"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    print(f"  onnxruntime: {device or 'NOT IMPORTABLE'}")
    if not device:
        raise SystemExit("onnxruntime is not importable in the build environment")


def _conda_without_static_libpython() -> bool:
    """Nuitka wants a static libpython on conda (`conda install libpython-static`).
    Detect when it's missing so local conda builds still work (the manylinux /
    CI builds are not conda and are unaffected)."""
    # base_prefix: a venv made from a conda Python is still a conda Python.
    base = Path(sys.base_prefix)
    if IS_WINDOWS or not (base / "conda-meta").is_dir():
        return False
    import sysconfig

    libdir = Path(sysconfig.get_config_var("LIBDIR") or base / "lib")
    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    return not any(libdir.glob(f"libpython{ver}*.a"))


def desktop_template() -> Path:
    """The .desktop template the binary installs on its first run (Linux)."""
    return ROOT / "packaging" / "linux" / f"{read_constant('APP_ID')}.desktop"


def output_name() -> str:
    if IS_WINDOWS:
        return "ProfAnnotate-windows-x64"
    arch = platform.machine() or "x86_64"
    return f"ProfAnnotate-linux-{arch}"


UNPACK_DIR = "ProfAnnotate"


def build_stamp() -> str:
    """UTC time of this build, e.g. 20261129T171500."""
    import time

    return time.strftime("%Y%m%dT%H%M%S", time.gmtime())


def nuitka_args(icons: dict[str, Path], out_name: str) -> list[str]:
    version = read_constant("APP_VERSION")
    app_name = read_constant("APP_NAME")
    args = [
        "--standalone",
        "--onefile",
        # Unpack once into the user cache and reuse it: without this every
        # launch extracted ~200 MB to a fresh temp folder first. One folder
        # per build, so a rebuilt binary never runs a stale unpack; the app
        # prunes the older ones (utils/paths.prune_old_unpacks).
        f"--onefile-tempdir-spec={{CACHE_DIR}}/{UNPACK_DIR}/{version}-{build_stamp()}",
        "--onefile-cache-mode=cached",
        f"--output-dir={DIST}",
        f"--output-filename={out_name}",
        "--enable-plugin=pyside6",
        "--enable-plugin=numpy",
        "--include-package=profannotate",
        "--include-package=PIL",
        "--include-package-data=PIL",
        "--include-package=PIL.Image",
        "--include-package=PIL.ImageFile",
        "--include-package=PIL.ImageOps",
        "--include-package=PIL.ImageFilter",
        "--include-package=PIL.JpegImagePlugin",
        "--include-package=PIL.Jpeg2KImagePlugin",
        "--include-package=PIL.PngImagePlugin",
        "--include-package=PIL.BmpImagePlugin",
        "--include-package=PIL.WebPImagePlugin",
        "--include-package=PIL.TiffImagePlugin",
        "--include-package=PIL.GifImagePlugin",
        "--include-package=PIL.PpmImagePlugin",
        "--include-package=PIL.IcoImagePlugin",
        "--include-package=PIL.TgaImagePlugin",
        "--include-package=PIL.MpoImagePlugin",
        "--include-package=cv2",
        "--include-package-data=cv2",
        # No --include-package-data=onnxruntime: Nuitka >= 4 bundles the onnxruntime
        # native libs via its own package config, and listing them as data too
        # aborts the build ("data file ... conflicts with dll").
        "--include-package=onnxruntime",
        "--include-package=numpy",
        "--include-package=yaml",
        # assets/ carries the icon PNGs the window and the Linux first-run
        # desktop integration use at runtime (assets/icons).
        f"--include-data-dir={ROOT / 'assets'}=assets",
        f"--include-data-dir={ROOT / 'models'}=models",
        f"--include-data-files={desktop_template()}=packaging/linux/{desktop_template().name}",
        "--nofollow-import-to=tkinter",
        "--nofollow-import-to=matplotlib",
        "--nofollow-import-to=scipy",
        "--nofollow-import-to=IPython",
        "--nofollow-import-to=jupyter",
        "--nofollow-import-to=notebook",
        "--nofollow-import-to=test",
        "--nofollow-import-to=unittest",
        "--nofollow-import-to=pytest",
        "--assume-yes-for-downloads",
        "--show-progress",
        f"--jobs={os.cpu_count() or 1}",
    ]
    if IS_WINDOWS:
        args += [
            "--windows-console-mode=disable",
            # Embedded as the exe's icon resource -> shown by Explorer/taskbar.
            f"--windows-icon-from-ico={icons['ico']}",
            # Version resource (Explorer > Properties > Details).
            f"--product-name={app_name}",
            f"--product-version={numeric_version(version)}",
            f"--file-version={numeric_version(version)}",
            f"--file-description={app_name} - annotation tool for YOLO datasets",
            "--company-name=Prof Annotate",
        ]
    else:
        if _conda_without_static_libpython():
            print(
                "  ! conda env without a static libpython: building with "
                "--static-libpython=no (fine for local testing; release builds "
                "use the manylinux container)."
            )
            args.append("--static-libpython=no")
        # ELF has no file-manager icon; this only names the icon in Nuitka's
        # desktop metadata. The visible icon comes from the window icon and the
        # app's first-run desktop integration (~/.local/share/icons/hicolor).
        args += [f"--linux-app-icon={icons['png']}"]
    return args


def build(dry_run: bool = False) -> Path:
    out_name = output_name()
    log(f"Rendering icons -> {ICON_DIR}")
    icons = make_icons(ICON_DIR)

    cmd = [sys.executable, "-m", "nuitka", *nuitka_args(icons, out_name), str(ROOT / "main.py")]
    if dry_run:
        print(" \\\n  ".join(cmd))
        return ROOT / out_name

    log("Checking onnxruntime (CPU-only)")
    ensure_cpu_onnxruntime()

    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir(parents=True)

    log(f"Nuitka compile -> {out_name}")
    subprocess.run(cmd, check=True, cwd=ROOT)

    built = DIST / (out_name + (".exe" if IS_WINDOWS else ""))
    if not built.is_file():
        raise SystemExit(f"ERROR: Nuitka output not found at {built}")

    final = ROOT / built.name
    shutil.copy2(built, final)
    if not IS_WINDOWS:
        final.chmod(0o755)
    size_mb = final.stat().st_size / (1024 * 1024)
    print()
    print("==============================================")
    print(f"  Done: {final}")
    print(f"  Size: {size_mb:.0f} MB   (CPU-only)")
    print("==============================================")
    return final


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the Prof Annotate portable binary")
    ap.add_argument("--dry-run", action="store_true", help="print the Nuitka command and exit")
    # Accepted (and ignored) for compatibility with the v1 CLI: `cpu` was the
    # only variant that survived the move to CPU-only builds.
    ap.add_argument("variant", nargs="?", choices=["cpu"], help=argparse.SUPPRESS)
    args = ap.parse_args()
    build(dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())

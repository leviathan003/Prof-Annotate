"""Build/packaging configuration: CPU-only, two artifacts, icons embedded."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"


def _load(name: str):
    sys.path.insert(0, str(BUILD))
    try:
        spec = importlib.util.spec_from_file_location(name, BUILD / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(BUILD))


@pytest.fixture(scope="module")
def nb():
    return _load("nuitka_build")


@pytest.fixture(scope="module")
def icons(tmp_path_factory):
    mk = _load("make_icons")
    return mk.make_icons(tmp_path_factory.mktemp("icons"))


GPU_PATTERN = re.compile(r"onnxruntime-gpu|CUDAExecutionProvider|DirectML|gpu-cuda", re.I)
SCANNED = [
    "pyproject.toml",
    "requirements.txt",
    "scripts/setup.sh",
    ".github/workflows/release.yml",
    "profannotate/config/constants.py",
    "profannotate/core/inference/engine.py",
    "build/build_linux.sh",
    "build/build_in_container.sh",
    "build/_build_inside_container.sh",
]


@pytest.mark.parametrize("rel", SCANNED)
def test_no_gpu_build_paths_remain(rel: str) -> None:
    text = (ROOT / rel).read_text(encoding="utf-8")
    # Allowed: the explicit "GPU builds were removed" guards (incl. their `--gpu|…)`
    # case patterns) and the leftover-wheel cleanup.
    offending = [
        line
        for line in text.splitlines()
        if GPU_PATTERN.search(line)
        and not re.search(
            r"removed|leftover|shadow|uninstall|pip show|refuse|CPU-only|--gpu\|", line, re.I
        )
    ]
    assert offending == [], f"{rel} still references GPU builds: {offending}"


def test_appimage_tooling_removed() -> None:
    assert not (BUILD / "build_appimage.sh").exists()
    wf = (ROOT / ".github/workflows/release.yml").read_text()
    assert "AppImage" not in wf and "appimagetool" not in wf


def test_numeric_version(nb) -> None:
    assert nb.numeric_version("1.1.0") == "1.1.0.0"
    assert nb.numeric_version("2.0.0-beta.1") == "2.0.0.0"
    assert nb.numeric_version("3") == "3.0.0.0"


def test_reads_constants_without_import(nb) -> None:
    assert nb.read_constant("APP_NAME") == "Prof Annotate"
    assert re.fullmatch(r"\d+\.\d+\.\d+.*", nb.read_constant("APP_VERSION"))


def test_linux_args_embed_icon_and_assets(nb, icons, monkeypatch) -> None:
    monkeypatch.setattr(nb, "IS_WINDOWS", False)
    args = nb.nuitka_args(icons, "ProfAnnotate-linux-x86_64")
    assert "--onefile" in args
    assert f"--linux-app-icon={icons['png']}" in args
    assert any(a.endswith("=assets") for a in args), "assets/icons travel in the binary"
    assert any(a.endswith("=models") for a in args)
    desktop = [a for a in args if a.startswith("--include-data-files=") and ".desktop=" in a]
    assert desktop and desktop[0].endswith(f"=packaging/linux/{nb.read_constant('APP_ID')}.desktop")
    assert not any(a.startswith("--windows-") for a in args)


def test_windows_args_embed_ico_and_version(nb, icons, monkeypatch) -> None:
    monkeypatch.setattr(nb, "IS_WINDOWS", True)
    args = nb.nuitka_args(icons, "ProfAnnotate-windows-x64")
    assert f"--windows-icon-from-ico={icons['ico']}" in args
    assert "--windows-console-mode=disable" in args
    assert any(a.startswith("--file-version=") for a in args)


def test_output_names(nb, monkeypatch) -> None:
    monkeypatch.setattr(nb, "IS_WINDOWS", True)
    assert nb.output_name() == "ProfAnnotate-windows-x64"
    monkeypatch.setattr(nb, "IS_WINDOWS", False)
    assert nb.output_name().startswith("ProfAnnotate-linux-")


def test_icon_set_complete(icons) -> None:
    from PIL import Image

    for size in (16, 32, 48, 128, 256, 512):
        p = icons[f"png{size}"]
        with Image.open(p) as im:
            assert im.size == (size, size)
    with Image.open(icons["ico"]) as ico:
        sizes = ico.info.get("sizes") or ico.ico.sizes()
        assert {(16, 16), (32, 32), (48, 48), (256, 256)} <= set(sizes)


def test_built_binaries_are_gitignored() -> None:
    gi = (ROOT / ".gitignore").read_text().splitlines()
    assert "/ProfAnnotate-linux-*" in gi
    assert "*.exe" in gi
    assert "build/icons/" in gi


def test_runtime_icons_and_desktop_template_are_committed(nb) -> None:
    from PIL import Image

    icons = ROOT / "assets" / "icons"
    assert (icons / "profannotate.svg").is_file(), "the icon master"
    for size in (16, 24, 32, 48, 64, 128, 256, 512):
        with Image.open(icons / f"profannotate-{size}.png") as im:
            assert im.size == (size, size)
    assert nb.desktop_template().is_file()


def test_icons_come_from_the_svg_only() -> None:
    src = (BUILD / "make_icons.py").read_text(encoding="utf-8")
    assert "ImageDraw" not in src, "no Pillow-drawn placeholder icon"
    for script in ("build_linux.sh", "build_windows.py", "nuitka_build.py"):
        assert "ImageDraw" not in (BUILD / script).read_text(encoding="utf-8")


def test_onefile_unpacks_once_per_version(nb, icons) -> None:
    """Later launches reuse the unpacked files instead of extracting the
    whole app again (startup, plan 4.3)."""
    args = nb.nuitka_args(icons, "out")
    version = nb.read_constant("APP_VERSION")
    (spec,) = [a for a in args if a.startswith("--onefile-tempdir-spec=")]
    assert re.fullmatch(
        rf"--onefile-tempdir-spec=\{{CACHE_DIR\}}/ProfAnnotate/{re.escape(version)}-\d{{8}}T\d{{6}}", spec
    )
    assert "--onefile-cache-mode=cached" in args


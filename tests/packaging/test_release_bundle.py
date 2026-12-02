"""Release packaging (plan 4.3): the Linux tar.gz and its install.sh, the
binary's --integrate / --remove-integration / --version commands, and the
Windows exe resource check."""

from __future__ import annotations

import importlib.util
import os
import shutil
import struct
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APP_ID = "io.github.leviathan003.ProfAnnotate"
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux packaging")


def _env(home: Path) -> dict:
    env = dict(os.environ)
    env.update(
        HOME=str(home),
        XDG_DATA_HOME=str(home / ".local" / "share"),
        XDG_CONFIG_HOME=str(home / ".config"),
        XDG_STATE_HOME=str(home / ".local" / "state"),
        XDG_CACHE_HOME=str(home / ".cache"),
        QT_QPA_PLATFORM="offscreen",
    )
    return env


def _run_app(home: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "main.py"), *args],
        env=_env(home),
        capture_output=True,
        text=True,
        timeout=60,
    )


# ── The app's own commands ───────────────────────────────────────────────────


def test_version_flag() -> None:
    from profannotate.config.constants import APP_VERSION

    out = _run_app(Path(os.environ.get("HOME", "/tmp")), "--version")
    assert out.returncode == 0
    assert out.stdout.strip() == f"Prof Annotate {APP_VERSION}"


def test_self_test_passes_from_source(tmp_path) -> None:
    out = _run_app(tmp_path, "--self-test")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "self-test passed" in out.stdout
    for check in ("onnxruntime", "nms", "model", "images", "qt"):
        assert f"ok    {check}" in out.stdout


def test_self_test_reports_a_broken_check(monkeypatch, capsys) -> None:
    from profannotate import selftest

    def _boom() -> str:
        raise RuntimeError("no model")

    monkeypatch.setattr(selftest, "CHECKS", (("model", _boom), ("nms", selftest._nms)))
    assert selftest.run() == 1
    out = capsys.readouterr().out
    assert "FAIL  model" in out and "ok    nms" in out and "FAILED (1)" in out


@linux_only
def test_integrate_writes_a_valid_desktop_entry_and_remove_undoes_it(tmp_path) -> None:
    out = _run_app(tmp_path, "--integrate")
    assert out.returncode == 0, out.stderr
    entry = tmp_path / ".local/share/applications" / f"{APP_ID}.desktop"
    assert entry.is_file()
    text = entry.read_text(encoding="utf-8")
    assert "Icon=" + APP_ID in text and "Exec=" in text
    assert (tmp_path / ".local/share/icons/hicolor/256x256/apps" / f"{APP_ID}.png").is_file()
    if shutil.which("desktop-file-validate"):
        check = subprocess.run(["desktop-file-validate", str(entry)], capture_output=True, text=True)
        assert check.returncode == 0, check.stdout + check.stderr

    out = _run_app(tmp_path, "--remove-integration")
    assert out.returncode == 0, out.stderr
    assert not entry.exists()
    settings_ini = (tmp_path / ".config/profannotate").glob("*")
    assert any("enabled=false" in p.read_text() for p in settings_ini if p.is_file()), (
        "removing the integration also stops the app from re-adding it on start"
    )


# ── The tar.gz and install.sh ────────────────────────────────────────────────

# Stands in for the 150 MB binary: the two commands install.sh calls.
_FAKE_BINARY = f"""#!/bin/sh
apps="${{XDG_DATA_HOME:-$HOME/.local/share}}/applications"
case "$1" in
  --integrate) mkdir -p "$apps" && echo "Exec=$0" > "$apps/{APP_ID}.desktop" ;;
  --remove-integration) rm -f "$apps/{APP_ID}.desktop" ;;
esac
"""


@pytest.fixture
def bundle(tmp_path) -> Path:
    fake = tmp_path / "ProfAnnotate-linux-x86_64"
    fake.write_text(_FAKE_BINARY)
    fake.chmod(0o755)
    work = tmp_path / "repo"
    shutil.copytree(ROOT / "build", work / "build", ignore=shutil.ignore_patterns("logs", "__pycache__", "patchelf*"))
    shutil.copytree(ROOT / "packaging", work / "packaging")
    (work / "assets/icons").mkdir(parents=True)
    shutil.copy(ROOT / "assets/icons/profannotate-256.png", work / "assets/icons")
    subprocess.run(["bash", str(work / "build/make_linux_bundle.sh"), str(fake)], check=True, capture_output=True)
    return work / "ProfAnnotate-linux-x86_64.tar.gz"


@linux_only
def test_bundle_holds_binary_icon_and_installer(bundle) -> None:
    with tarfile.open(bundle) as tar:
        members = {m.name: m for m in tar.getmembers()}
    d = "ProfAnnotate-linux-x86_64"
    assert set(members) == {d, f"{d}/{d}", f"{d}/profannotate.png", f"{d}/install.sh"}
    assert members[f"{d}/{d}"].mode & 0o111 and members[f"{d}/install.sh"].mode & 0o111
    assert members[f"{d}/{d}"].uid == 0  # no build-machine user ids in the archive


@linux_only
def test_install_sh_installs_and_uninstalls(bundle, tmp_path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    with tarfile.open(bundle) as tar:
        tar.extractall(tmp_path / "unpack", filter="tar")
    installer = tmp_path / "unpack/ProfAnnotate-linux-x86_64/install.sh"
    env = _env(home)

    out = subprocess.run([str(installer)], env=env, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    binary = home / ".local/bin/ProfAnnotate"
    entry = home / ".local/share/applications" / f"{APP_ID}.desktop"
    assert binary.is_file() and os.access(binary, os.X_OK)
    assert entry.read_text().strip() == f"Exec={binary}"  # integrated from the installed copy

    out = subprocess.run([str(installer), "--uninstall"], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert not binary.exists() and not entry.exists()

    bad = subprocess.run([str(installer), "--bogus"], env=env, capture_output=True, text=True)
    assert bad.returncode == 2


# ── Windows exe resources ────────────────────────────────────────────────────


def _checker():
    spec = importlib.util.spec_from_file_location("check_exe_resources", ROOT / "tools/check_exe_resources.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_pe(types: list[int], strings: list[str] = ()) -> bytes:
    """A minimal PE32+ file whose .rsrc root lists `types` (enough for the
    checker; Windows would not run it)."""
    dos = bytearray(0x40)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)
    opt = bytearray(240)  # PE32+ optional header with 16 data directories
    struct.pack_into("<H", opt, 0, 0x20B)
    struct.pack_into("<I", opt, 108, 16)
    rsrc_rva, raw_ptr = 0x1000, 0x400
    rsrc = bytearray(16 + 8 * len(types))
    struct.pack_into("<HH", rsrc, 12, 0, len(types))
    for k, t in enumerate(types):
        struct.pack_into("<II", rsrc, 16 + 8 * k, t, 0x80000000)
    rsrc += b"".join(s.encode("utf-16-le") for s in strings)
    struct.pack_into("<II", opt, 112 + 8 * 2, rsrc_rva, len(rsrc))
    coff = struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, len(opt), 0x22)
    section = bytearray(40)
    section[:8] = b".rsrc\0\0\0"
    struct.pack_into("<IIII", section, 8, len(rsrc), rsrc_rva, len(rsrc), raw_ptr)
    head = bytes(dos) + b"PE\0\0" + coff + bytes(opt) + bytes(section)
    return head + b"\0" * (raw_ptr - len(head)) + bytes(rsrc)


def test_exe_check_accepts_icon_and_version(tmp_path) -> None:
    exe = tmp_path / "ok.exe"
    exe.write_bytes(_synthetic_pe([3, 14, 16, 24], ["Prof Annotate"]))
    check = _checker()
    assert check.resource_types(exe.read_bytes()) == {3, 14, 16, 24}
    assert check.problems(exe, "Prof Annotate") == []
    assert check.main([str(exe), "--product", "Prof Annotate"]) == 0


def test_exe_check_reports_what_is_missing(tmp_path) -> None:
    check = _checker()
    no_icon = tmp_path / "no_icon.exe"
    no_icon.write_bytes(_synthetic_pe([16, 24], ["Prof Annotate"]))
    assert any("icon" in p for p in check.problems(no_icon))
    no_version = tmp_path / "no_version.exe"
    no_version.write_bytes(_synthetic_pe([3, 14]))
    assert any("version" in p for p in check.problems(no_version))
    wrong_product = tmp_path / "wrong.exe"
    wrong_product.write_bytes(_synthetic_pe([3, 14, 16], ["Other App"]))
    assert any("product" in p for p in check.problems(wrong_product, "Prof Annotate"))
    text = tmp_path / "x.exe"
    text.write_text("not a PE")
    assert check.main([str(text)]) == 1


def test_exe_check_reads_real_executables() -> None:
    """setuptools ships tiny Windows launchers: PE32 and PE32+ with a manifest
    resource and no icon — real files for the parser."""
    import setuptools

    check = _checker()
    launchers = sorted(Path(setuptools.__file__).parent.glob("cli-*.exe"))
    if not launchers:
        pytest.skip("this setuptools has no Windows launchers")
    for exe in launchers:
        assert 24 in check.resource_types(exe.read_bytes()), exe.name  # RT_MANIFEST
        assert any("icon" in p for p in check.problems(exe))


def test_ci_runs_the_release_checks() -> None:
    wf = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert "tools/check_exe_resources.py ProfAnnotate-windows-x64.exe" in wf
    assert "build/make_linux_bundle.sh" in wf and "install.sh --uninstall" in wf
    assert "desktop-file-validate" in wf
    assert wf.count("--self-test") >= 2  # both binaries
    assert "ProfAnnotate-linux-x86_64.tar.gz" in wf.split("sha256sum", 1)[1].splitlines()[0]

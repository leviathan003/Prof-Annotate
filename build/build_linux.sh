#!/usr/bin/env bash
# build/build_linux.sh — portable Linux binary (CPU-only).
#
# Produces ./ProfAnnotate-linux-<arch>: a single Nuitka onefile executable that
# self-extracts and runs — no AppImage/FUSE, works on Hyprland/KDE/GNOME and
# any distro whose glibc is >= the build host's (build inside the manylinux
# container via build/build_in_container.sh for a glibc 2.28 baseline).
#
# Usage (from an activated conda env / venv that has `pip install -e .[build]`):
#   bash build/build_linux.sh
#
# The Nuitka configuration itself lives in build/nuitka_build.py (shared with
# the Windows build); this script only handles Linux preflight (env, patchelf).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
ARCH="$(uname -m)"

# shellcheck source=build/_log.sh
source "$SCRIPT_DIR/_log.sh"
log_init "$ROOT/build"

_on_err() {
    local rc=$? line=$1
    err "build_linux.sh failed at line $line (exit $rc)"
    printf "%s\n" \
        "The step above did not complete. Things to check:" \
        "  • read the failure in the full log: ${BUILD_LOG:-<none>}" \
        "  • Nuitka/C-compiler errors? ensure gcc + the Qt/X11 runtime libs are present" \
        "  • inconsistent env? delete dist_nuitka/ and rebuild" | manual "Build failed"
}
trap '_on_err $LINENO' ERR

for arg in "$@"; do
    case "$arg" in
        --cpu) ;;  # v1 compatibility: CPU is the only build now
        --gpu|--gpu-cuda12|--gpu-cuda11) die "GPU builds were removed in v2 (CPU-only)" ;;
        -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument: $arg (try --help)" ;;
    esac
done

# ── Python from the active env (conda or venv) ─────────────────────────────────
if [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/python" ]; then
    PYTHON="$CONDA_PREFIX/bin/python"
elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
    PYTHON="$VIRTUAL_ENV/bin/python"
else
    manual "No active build environment" <<'EOF'
build_linux.sh builds with the Python of the activated env.

  conda:  conda activate <env>   (with: pip install -e ".[build]")
  venv:   bash scripts/setup.sh && source .venv/bin/activate && pip install -e ".[build]"

  Portable cross-distro build (recommended for releases):
    bash build/build_in_container.sh
EOF
    die "no active environment (CONDA_PREFIX / VIRTUAL_ENV unset)"
fi
ok "Python: $PYTHON ($("$PYTHON" --version 2>&1))"

step "Checking Python dependencies"
need_pymod "$PYTHON" nuitka      "nuitka>=4.3,<5"
need_pymod "$PYTHON" PIL.Image   "Pillow"
need_pymod "$PYTHON" PySide6     "PySide6>=6.6.0"
need_pymod "$PYTHON" cv2         "opencv-python-headless>=4.9.0"
need_pymod "$PYTHON" onnxruntime "onnxruntime>=1.17.0"
need_pymod "$PYTHON" numpy       "numpy>=1.26.0"
need_pymod "$PYTHON" yaml        "PyYAML>=6.0.1"
need_pymod "$PYTHON" git         "gitpython>=3.1.40"

# ── patchelf (Nuitka needs it for standalone Linux builds; 0.18.0 is broken) ──
step "Checking patchelf"
PATCHELF_VERSION=$(patchelf --version 2>/dev/null | awk '{print $2}' || true)
if [ -z "$PATCHELF_VERSION" ] || [ "$PATCHELF_VERSION" = "0.18.0" ]; then
    warn "patchelf ${PATCHELF_VERSION:-missing} is unusable — fetching 0.17.2"
    PATCHELF_DIR="$ROOT/build/.tools/$ARCH"
    mkdir -p "$PATCHELF_DIR"
    if [ ! -x "$PATCHELF_DIR/patchelf" ]; then
        TMP_EXTRACT="$(mktemp -d)"
        if command -v curl >/dev/null 2>&1; then
            curl -fsSL "https://github.com/NixOS/patchelf/releases/download/0.17.2/patchelf-0.17.2-${ARCH}.tar.gz" \
                -o "$TMP_EXTRACT/patchelf.tar.gz"
        else
            wget -q "https://github.com/NixOS/patchelf/releases/download/0.17.2/patchelf-0.17.2-${ARCH}.tar.gz" \
                -O "$TMP_EXTRACT/patchelf.tar.gz"
        fi
        tar --no-same-owner -xzf "$TMP_EXTRACT/patchelf.tar.gz" -C "$TMP_EXTRACT"
        SRC="$(find "$TMP_EXTRACT" -type f -name patchelf | head -n 1)"
        [ -n "$SRC" ] || die "patchelf binary not found in the downloaded archive"
        install -m 0755 "$SRC" "$PATCHELF_DIR/patchelf"
        rm -rf "$TMP_EXTRACT"
    fi
    export PATH="$PATCHELF_DIR:$PATH"
fi
ok "patchelf $(patchelf --version | awk '{print $2}')"

# ── Build ─────────────────────────────────────────────────────────────────────
step "Nuitka onefile build ($ARCH, CPU-only)"
cd "$ROOT"
"$PYTHON" "$SCRIPT_DIR/nuitka_build.py"

OUT="$ROOT/ProfAnnotate-linux-$ARCH"
[ -x "$OUT" ] || die "expected output not found: $OUT"
ok "Built $OUT ($(du -sh "$OUT" | cut -f1))"
echo
echo "  Run it:  $OUT"

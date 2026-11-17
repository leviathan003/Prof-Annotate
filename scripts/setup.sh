#!/usr/bin/env bash
# scripts/setup.sh
# One-shot developer setup for Prof Annotate (CPU-only).
# Usage:
#   bash scripts/setup.sh          # runtime deps into ./.venv
#   bash scripts/setup.sh --dev    # + dev tools (pytest, pytest-qt, pytest-cov, ruff)

set -euo pipefail

# ── Resolve project root (works regardless of where the script is called from)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$ROOT/.venv"

DEV=false

for arg in "$@"; do
    case "$arg" in
        --dev) DEV=true ;;
        --cpu) ;;  # accepted for backwards compatibility; CPU is the only build now
        --gpu|--gpu-cuda12|--gpu-cuda11)
            echo "GPU builds were removed in v2 — Prof Annotate is CPU-only. Re-run without $arg."
            exit 1
            ;;
        *)
            echo "Unknown argument: $arg"
            echo "Usage: bash scripts/setup.sh [--dev]"
            exit 1
            ;;
    esac
done

# ── Colour helpers
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info()    { echo -e "${GREEN}[setup]${NC} $*"; }
warn()    { echo -e "${YELLOW}[setup]${NC} $*"; }
error()   { echo -e "${RED}[setup] ERROR:${NC} $*" >&2; }

# ── Python version check
info "Checking Python version..."
PYTHON=""
for candidate in python3.12 python3.11 python3.10 python3.13 python3 python; do
    if command -v "$candidate" &>/dev/null; then
        ver=$("$candidate" -c "import sys; print(sys.version_info[:2])" 2>/dev/null || echo "")
        if [[ "$ver" == "(3, 1"[0-9]")"* ]] || \
           [[ "$ver" == "(3, 10)" ]] || \
           [[ "$ver" == "(3, 11)" ]] || \
           [[ "$ver" == "(3, 12)" ]] || \
           [[ "$ver" == "(3, 13)" ]]; then
            PYTHON="$candidate"
            break
        fi
    fi
done

if [ -z "$PYTHON" ]; then
    error "Python 3.10 or higher is required but was not found."
    error "Install it from https://www.python.org/downloads/ and re-run this script."
    exit 1
fi

PY_VERSION=$("$PYTHON" --version 2>&1)
info "Using $PY_VERSION at $(command -v "$PYTHON")"

# ── Create virtual environment
if [ -d "$VENV_DIR" ]; then
    warn "Virtual environment already exists at $VENV_DIR — skipping creation."
    warn "Delete it and re-run to start fresh: rm -rf $VENV_DIR"
else
    info "Creating virtual environment at $VENV_DIR..."
    "$PYTHON" -m venv "$VENV_DIR"
    info "Virtual environment created."
fi

# ── Activate
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
info "Activated venv: $(which python) ($(python --version 2>&1))"

# ── Upgrade pip + setuptools
info "Upgrading pip and setuptools..."
pip install --quiet --upgrade pip setuptools wheel

# ── Install package
if [ "$DEV" = true ]; then
    info "Installing package with dev extras..."
    pip install --quiet -e "$ROOT[dev]"
else
    info "Installing package..."
    pip install --quiet -e "$ROOT"
fi

# A leftover onnxruntime-gpu (from a v1 GPU setup) shadows the CPU wheel's
# module of the same name — remove it so the CPU build is what actually loads.
if pip show onnxruntime-gpu >/dev/null 2>&1; then
    warn "Removing leftover onnxruntime-gpu (v2 is CPU-only)..."
    pip uninstall -y onnxruntime-gpu >/dev/null
    pip install --quiet --force-reinstall --no-deps "onnxruntime>=1.17.0"
fi

# ── Model check
MODEL_PATH="$ROOT/models/wb_s_full100_best.onnx"
if [ -f "$MODEL_PATH" ]; then
    info "ONNX model found: $MODEL_PATH"
else
    warn "ONNX model NOT found at $MODEL_PATH"
    warn "Auto-annotation will be disabled until you place the model there."
    warn "Expected file: models/wb_s_full100_best.onnx"
fi

# ── Asset check
ASSETS_DIR="$ROOT/assets"
if [ -d "$ASSETS_DIR" ]; then
    info "Assets directory found: $ASSETS_DIR"
else
    warn "Assets directory missing at $ASSETS_DIR — UI may not render correctly."
fi

# ── Summary
echo ""
echo -e "${GREEN}══════════════════════════════════════════${NC}"
echo -e "${GREEN}  Prof Annotate setup complete.${NC}"
echo -e "${GREEN}══════════════════════════════════════════${NC}"
echo ""
echo "  Compute: CPU (onnxruntime)"
echo "  Dev    : $([ "$DEV" = true ] && echo 'yes (pytest, pytest-qt, pytest-cov, ruff)' || echo 'no')"
echo "  Venv   : $VENV_DIR"
echo ""
echo "  To activate the environment:"
echo "    source $VENV_DIR/bin/activate"
echo ""
echo "  To launch Prof Annotate:"
echo "    python $ROOT/main.py"

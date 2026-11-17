#!/usr/bin/env bash
# build/build_in_container.sh
# Build the portable Linux binary inside a low-glibc container (default:
# manylinux_2_28_x86_64, glibc 2.28) so the result runs on a wide range of
# distros — Debian 10+, Ubuntu 18.04→24.04+, Mint, Fedora, RHEL 8+, Arch/CachyOS,
# and other rolling releases. CPU-only.
#
# Usage:
#   bash build/build_in_container.sh
#   bash build/build_in_container.sh --image <docker-image>
#   bash build/build_in_container.sh --arch aarch64
#     (cross-arch needs binfmt once: docker run --privileged --rm tonistiigi/binfmt --install arm64)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
# shellcheck source=build/_log.sh
source "$SCRIPT_DIR/_log.sh"
log_init "$ROOT/build"

IMAGE="quay.io/pypa/manylinux_2_28_x86_64"
while [ $# -gt 0 ]; do
    case "$1" in
        --cpu|--all)        ;;  # v1 compatibility: CPU is the only build now
        --gpu|--gpu-cuda12|--gpu-cuda11) die "GPU builds were removed in v2 (CPU-only)" ;;
        --image)            shift; IMAGE="${1:-}"; [ -n "$IMAGE" ] || die "--image needs an argument" ;;
        --arch)             shift; [ -n "${1:-}" ] || die "--arch needs an argument (x86_64|aarch64)"; IMAGE="quay.io/pypa/manylinux_2_28_$1" ;;
        -h|--help)
            grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
    shift
done
step "Containerized build"
log "image    : $IMAGE"
log "repo     : $ROOT"

# ── Docker availability ────────────────────────────────────────────────────────
if ! command -v docker >/dev/null 2>&1; then
    err "docker not found"
    manual "Install Docker (needed for the portable, low-glibc build)" <<'EOF'
  Debian / Ubuntu / Mint:
    sudo apt-get update && sudo apt-get install -y docker.io
    sudo systemctl enable --now docker
    sudo usermod -aG docker "$USER"   # then log out/in so 'docker' works without sudo

  Fedora / RHEL / Alma:
    sudo dnf install -y docker && sudo systemctl enable --now docker

  Arch / CachyOS / Omarchy:
    sudo pacman -S --needed docker && sudo systemctl enable --now docker

Alternative without containers (uses host glibc — less portable):
    bash scripts/setup.sh   # or activate an env, then: bash build/build_linux.sh
EOF
    die "docker is required for build_in_container.sh"
fi

if ! docker info >/dev/null 2>&1; then
    err "docker is installed but the daemon is not reachable (or needs sudo)"
    manual "Start Docker / fix permissions" <<'EOF'
  Start the daemon:
    sudo systemctl start docker

  Run without sudo (recommended): add yourself to the 'docker' group, then
  log out and back in:
    sudo usermod -aG docker "$USER"

  Or run this script with sudo (artifacts are chowned back to you):
    sudo bash build/build_in_container.sh ...
EOF
    die "docker daemon not available"
fi
ok "docker: $(docker --version 2>/dev/null)"

# ── Run the shared inner build inside the container ────────────────────────────
step "Launching build inside $IMAGE"
if ! run "docker run ($IMAGE)" docker run --rm \
        -v "$ROOT":/work \
        -w /work \
        -e PIP_ROOT_USER_ACTION=ignore \
        -e HOST_UID="$(id -u)" \
        -e HOST_GID="$(id -g)" \
        -e BUILD_LOG="/work/build/logs/container-build.log" \
        "$IMAGE" \
        bash /work/build/_build_inside_container.sh; then
    manual "The containerized build failed — common causes" <<EOF
1. Image pull failed (no network / proxy): pre-pull with
     docker pull $IMAGE
2. Disk space: a Nuitka build needs several GB. Check 'df -h' and
     docker system prune
3. Inspect the detailed log written inside the repo:
     build/logs/container-build.log
     ${BUILD_LOG:-}
EOF
    die "containerized build failed"
fi

step "Done"
ls -lh "$ROOT"/ProfAnnotate-linux-* 2>/dev/null || warn "no binary artifacts found"

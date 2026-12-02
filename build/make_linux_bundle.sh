#!/usr/bin/env bash
# build/make_linux_bundle.sh — the release tar.gz next to the bare binary (plan 4.3).
#
#   bash build/make_linux_bundle.sh [path/to/ProfAnnotate-linux-x86_64]
#
# Writes ProfAnnotate-linux-x86_64.tar.gz holding one folder with the binary,
# profannotate.png (an ELF file can't carry an icon, so file managers show this
# one beside it) and install.sh (copies the binary to ~/.local/bin and adds the
# menu entry and icon).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${1:-$ROOT/ProfAnnotate-linux-x86_64}"
NAME="ProfAnnotate-linux-x86_64"
[ -f "$BIN" ] || { echo "binary not found: $BIN" >&2; exit 1; }

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir "$STAGE/$NAME"
install -m 0755 "$BIN" "$STAGE/$NAME/$NAME"
install -m 0644 "$ROOT/assets/icons/profannotate-256.png" "$STAGE/$NAME/profannotate.png"
install -m 0755 "$ROOT/packaging/linux/install.sh" "$STAGE/$NAME/install.sh"
tar -C "$STAGE" --owner=0 --group=0 -czf "$ROOT/$NAME.tar.gz" "$NAME"
echo "Wrote $ROOT/$NAME.tar.gz"
tar -tzvf "$ROOT/$NAME.tar.gz"

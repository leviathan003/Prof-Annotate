#!/bin/sh
# install.sh — install Prof Annotate for the current user (from the release tar.gz).
#
#   ./install.sh               copy the binary to ~/.local/bin/ProfAnnotate and add
#                              its menu entry and icon (~/.local/share)
#   ./install.sh --uninstall   remove all three again
#   PREFIX=/opt/pa ./install.sh  install the binary to $PREFIX/bin instead
#
# Nothing here needs root. The binary also adds the menu entry by itself on its
# first start, so running it straight from the unpacked folder works too.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
BIN_DIR="${PREFIX:-$HOME/.local}/bin"
TARGET="$BIN_DIR/ProfAnnotate"

case "${1:-}" in
    --uninstall)
        if [ -x "$TARGET" ]; then
            "$TARGET" --remove-integration || true
            rm -f "$TARGET"
            echo "Removed $TARGET"
        else
            echo "Prof Annotate is not installed in $BIN_DIR"
        fi
        exit 0
        ;;
    -h|--help)
        sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
        exit 0
        ;;
    "") ;;
    *)
        echo "unknown option: $1 (try --help)" >&2
        exit 2
        ;;
esac

SRC="$HERE/ProfAnnotate-linux-x86_64"
[ -f "$SRC" ] || { echo "ProfAnnotate-linux-x86_64 not found next to install.sh" >&2; exit 1; }

mkdir -p "$BIN_DIR"
cp "$SRC" "$TARGET.tmp"
chmod 0755 "$TARGET.tmp"
mv -f "$TARGET.tmp" "$TARGET"
echo "Installed $TARGET"

"$TARGET" --integrate

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "Note: $BIN_DIR is not on your PATH; start it from the app menu or add it." ;;
esac
echo "Done. Prof Annotate is in your app launcher."

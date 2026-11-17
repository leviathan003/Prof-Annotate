#!/usr/bin/env python3
"""
build/make_icons.py — render the application icon set used by both builds.

Outputs (into --out, default build/icons/):
  profannotate.png          256x256  (Nuitka --linux-icon, window icon fallback)
  profannotate-<N>.png      16..512  (hicolor sizes for Linux desktop integration)
  profannotate.ico          16..256  multi-resolution (Nuitka --windows-icon-from-ico)

Source of truth: assets/icons/profannotate.svg when it exists (rendered with
QtSvg, which ships with PySide6 — no extra build dependency). Until the real
artwork lands (plan step 2.4) a placeholder is drawn with Pillow so the builds
always embed *an* icon.

Usage:
    python build/make_icons.py [--out DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SVG_SOURCE = ROOT / "assets" / "icons" / "profannotate.svg"
PNG_SIZES = (16, 24, 32, 48, 64, 128, 256, 512)
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)


def _render_svg(svg: Path, size: int):
    """Render the SVG at `size` px to a Pillow RGBA image via QtSvg."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PIL import Image
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    _app = QGuiApplication.instance() or QGuiApplication([])  # noqa: F841
    renderer = QSvgRenderer(str(svg))
    if not renderer.isValid():
        raise SystemExit(f"invalid SVG: {svg}")
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter)
    painter.end()

    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    import io

    return Image.open(io.BytesIO(bytes(data))).convert("RGBA")


def _render_placeholder(size: int):
    """Interim Pillow icon (same artwork the v1 build scripts generated)."""
    from PIL import Image, ImageDraw

    base = 256
    img = Image.new("RGBA", (base, base), (74, 30, 85, 255))
    d = ImageDraw.Draw(img)
    d.ellipse([40, 40, 216, 216], fill=(30, 15, 50, 255))
    d.ellipse([80, 80, 176, 176], fill=(212, 175, 55, 255))
    d.polygon(
        [(128, 70), (148, 120), (100, 90), (156, 90), (108, 120)], fill=(255, 255, 255, 200)
    )
    return img if size == base else img.resize((size, size), Image.Resampling.LANCZOS)


def render(size: int):
    return _render_svg(SVG_SOURCE, size) if SVG_SOURCE.is_file() else _render_placeholder(size)


def make_icons(out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    produced: dict[str, Path] = {}
    images = {s: render(s) for s in PNG_SIZES}
    for s, im in images.items():
        p = out / f"profannotate-{s}.png"
        im.save(p)
        produced[f"png{s}"] = p
    main_png = out / "profannotate.png"
    images[256].save(main_png)
    produced["png"] = main_png

    ico = out / "profannotate.ico"
    images[256].save(ico, sizes=[(s, s) for s in ICO_SIZES])
    produced["ico"] = ico
    return produced


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "icons")
    args = ap.parse_args()
    produced = make_icons(args.out)
    src = SVG_SOURCE if SVG_SOURCE.is_file() else "placeholder (no assets/icons/profannotate.svg yet)"
    print(f"icons from {src} -> {args.out}")
    for k in ("png", "ico"):
        print(f"  {k}: {produced[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

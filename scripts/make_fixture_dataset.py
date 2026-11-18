"""
scripts/make_fixture_dataset.py

Build the committed test dataset `dataset/` (8 train + 2 val) from a local copy
of the 19-keypoint fine-tune dataset.

Labels are copied verbatim, so tests run on real multi-person 19-keypoint
annotations. Images are NOT copied: each one is replaced by a generated
stand-in of the same size (a gradient with faint person boxes and skeletons
drawn from the label), so no photograph is redistributed. Only images whose
manifest source is a public dataset (WIDER FACE, OCHuman) are used.

    python scripts/make_fixture_dataset.py /path/to/finetune/19kpts_tune
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import zlib
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "dataset"
# Manifest `source` values of the public datasets; nothing else is used.
PUBLIC_SOURCES = {"wider_train", "wider_val", "ochuman"}
# Instance counts to cover: single person, small groups, crowds.
TRAIN_TARGETS = [1, 2, 3, 5, 8, 12, 20, 40]
VAL_TARGETS = [2, 6]
SEED = 20261112

# 19-kpt order: nose, l/r eye, l/r mouth, l/r ear, l/r shoulder, l/r elbow,
# l/r wrist, l/r hip, l/r knee, l/r ankle.
SKELETON = [
    (0, 1), (0, 2), (1, 5), (2, 6), (3, 4),
    (7, 8), (7, 9), (9, 11), (8, 10), (10, 12),
    (7, 13), (8, 14), (13, 14), (13, 15), (15, 17), (14, 16), (16, 18),
]  # fmt: skip


README = """# Test dataset

A small YOLO pose dataset (8 train, 2 val) that the test suite and manual runs
use: `python main.py`, then open this folder.

- **Labels are real.** They were copied unchanged from the 19-keypoint
  fine-tune dataset: class 0 (person), a box, then 19 `x y v` keypoint triplets
  per line. Visibility is 0 (missing), 1 (occluded) or 2 (visible). Images
  hold 1 to about 40 people.
- **Images are stand-ins.** Each JPEG is generated at the original image's size:
  a gradient with faint boxes and skeletons drawn from its label. No
  photographs are included.
- Only labels of images from public datasets (WIDER FACE, OCHuman) were used.
- `data.yaml` is the source dataset's file without its machine-specific `path`.

Tests copy this folder to a temp dir (`sample_dataset` fixture) and never write
here. Regenerate with:

    python scripts/make_fixture_dataset.py /path/to/finetune/19kpts_tune

## Provenance

{{PROVENANCE}}
"""


def _instances(label: Path) -> list[list[float]]:
    return [
        [float(v) for v in line.split()]
        for line in label.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _pick(rows: list[dict], src: Path, targets: list[int], rng: random.Random) -> list[dict]:
    by_count: dict[int, list[dict]] = {}
    for r in rows:
        n = len(_instances(src / "labels" / r["split"] / Path(r["filename"]).with_suffix(".txt")))
        by_count.setdefault(n, []).append(r)
    picked: list[dict] = []
    sources_used: set[str] = set()
    for target in targets:
        # Nearest available instance count, preferring a source not used yet.
        n = min(by_count, key=lambda c: (abs(c - target), c))
        pool = sorted(by_count[n], key=lambda r: r["filename"])
        rng.shuffle(pool)
        pool.sort(key=lambda r: r["source"] in sources_used)
        choice = pool[0]
        by_count[n].remove(choice)
        if not by_count[n]:
            del by_count[n]
        sources_used.add(choice["source"])
        picked.append(choice)
    return picked


def _stand_in(size: tuple[int, int], instances: list[list[float]], seed: int) -> Image.Image:
    w, h = size
    rng = random.Random(seed)
    top = tuple(rng.randint(150, 205) for _ in range(3))
    bottom = tuple(max(0, c - rng.randint(50, 90)) for c in top)
    img = Image.new("RGB", size)
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(1, h - 1)
        draw.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
    for inst in instances:
        cx, cy, bw, bh = inst[1:5]
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        draw.rectangle([x1, y1, x2, y2], fill=(118, 112, 126))
        kpts = [inst[5 + i * 3 : 8 + i * 3] for i in range((len(inst) - 5) // 3)]
        for a, b in SKELETON:
            if a < len(kpts) and b < len(kpts) and kpts[a][2] > 0 and kpts[b][2] > 0:
                draw.line(
                    [(kpts[a][0] * w, kpts[a][1] * h), (kpts[b][0] * w, kpts[b][1] * h)],
                    fill=(70, 66, 78),
                    width=max(1, int(min(bw * w, bh * h) / 40)),
                )
    return img


def _yaml_text(src: Path) -> str:
    lines = (src / "data.yaml").read_text(encoding="utf-8").splitlines()
    # No machine-specific absolute `path` in a committed data.yaml.
    body = [ln for ln in lines if not ln.startswith("path:")]
    header = [
        "# Test fixture for Prof Annotate (tests/ and manual runs). Built by",
        "# scripts/make_fixture_dataset.py: real 19-keypoint labels, generated stand-in images.",
    ]
    return "\n".join(header + body) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("source", type=Path, help="19kpts_tune dataset root")
    ap.add_argument(
        "--manifest",
        type=Path,
        help="final_image_manifest.csv (default: <source>/../dataset_expansion/reports/)",
    )
    args = ap.parse_args()
    src: Path = args.source.resolve()
    manifest = (
        args.manifest or src.parent / "dataset_expansion" / "reports" / "final_image_manifest.csv"
    )

    with manifest.open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["source"] in PUBLIC_SOURCES]
    rng = random.Random(SEED)
    chosen = {
        "train": _pick([r for r in rows if r["split"] == "train"], src, TRAIN_TARGETS, rng),
        "val": _pick([r for r in rows if r["split"] == "val"], src, VAL_TARGETS, rng),
    }

    if OUT.exists():
        shutil.rmtree(OUT)
    provenance = [
        "| fixture image | instances | label taken from | label source |",
        "|---|---|---|---|",
    ]
    for split, picks in chosen.items():
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
        for i, r in enumerate(picks, 1):
            assert r["source"] in PUBLIC_SOURCES
            stem = f"{split}_{i:03d}"
            label = src / "labels" / split / Path(r["filename"]).with_suffix(".txt")
            shutil.copyfile(label, OUT / "labels" / split / f"{stem}.txt")
            with Image.open(src / "images" / split / r["filename"]) as im:
                size = im.size
            insts = _instances(label)
            _stand_in(size, insts, seed=zlib.crc32(f"{SEED}:{stem}".encode())).save(
                OUT / "images" / split / f"{stem}.jpg", "JPEG", quality=85
            )
            provenance.append(
                f"| {split}/{stem}.jpg ({size[0]}x{size[1]}) | {len(insts)} "
                f"| {split}/{r['filename']} | {r['source']} |"
            )
    (OUT / "data.yaml").write_text(_yaml_text(src), encoding="utf-8")
    (OUT / "README.md").write_text(
        README.replace("{{PROVENANCE}}", "\n".join(provenance)), encoding="utf-8"
    )
    print(f"wrote {OUT}")
    print("\n".join(provenance))


if __name__ == "__main__":
    main()

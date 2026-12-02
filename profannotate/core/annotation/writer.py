"""
profannotate/core/annotation/writer.py
Atomic YOLO11 label file writer.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from profannotate.config.constants import (
    NUM_KEYPOINTS,
    YOLO_IMAGE_EXTS,
    YOLO_IMAGES_SUBDIR,
    YOLO_LABEL_EXT,
    YOLO_LABELS_SUBDIR,
    YOLO_TRAIN_DIR,
    YOLO_VAL_DIR,
)
from profannotate.core.annotation.models import Annotation, BBox, ImageAnnotations
from profannotate.utils.fs import atomic_write_text
from profannotate.utils.image import derive_label_path

logger = logging.getLogger(__name__)


def dataset_num_keypoints(modalities, active_kpt_names) -> int:
    """Keypoint count to serialize a dataset with, matching what the parser uses
    on reload.

    Pose datasets (keypoints modality enabled) pad bbox+mask lines to K keypoint
    slots so the line stays the unambiguous combined layout. Seg/detect datasets
    (no keypoints) use 0 — a bare `class bbox <polygon>` line, which the parser
    reads correctly via its combined K=0 path.
    """
    from profannotate.core.annotation.models import Modality

    if Modality.KEYPOINTS not in modalities:
        return 0
    return len(active_kpt_names) if active_kpt_names else NUM_KEYPOINTS


def label_path_for_image(root: Path, image_path: Path) -> Path:
    """Map an image path to its label path using the known dataset structure.

    For a structured root (`root/images/<split>/<stem>.<ext>`) this returns
    `root/labels/<split>/<stem>.txt` deterministically — matching the loader's
    convention and avoiding `derive_label_path`'s first-"images" replacement,
    which mis-maps when an ancestor directory is itself named "images".

    Falls back to `derive_label_path` when the image is not under `root` or the
    first relative component is not the images subdir.
    """
    root = Path(root)
    image_path = Path(image_path)
    try:
        rel = image_path.relative_to(root)
    except ValueError:
        return derive_label_path(image_path)
    parts = rel.parts
    if parts and parts[0].lower() == YOLO_IMAGES_SUBDIR:
        rebuilt = root / YOLO_LABELS_SUBDIR / Path(*parts[1:])
        return rebuilt.with_suffix(YOLO_LABEL_EXT)
    return derive_label_path(image_path)


def dataset_writable(root: Path) -> bool:
    """Best-effort check of whether label files can be created/saved under `root`.

    Checks the `labels/` directory when it already exists (that's where splits
    are written), otherwise the root itself (where `labels/` would be created).
    Used to warn the annotator when a dataset sits on read-only media.
    """
    root = Path(root)
    labels = root / YOLO_LABELS_SUBDIR
    target = labels if labels.is_dir() else root
    return os.access(target, os.W_OK)


def _touch_empty_label(path: Path) -> bool:
    """Create a 0-byte label file at `path` only if it does not already exist.

    Uses O_CREAT|O_EXCL so an existing label (empty or not) is never clobbered,
    which also makes this safe against concurrent writers. Returns True iff a
    new file was created.
    """
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    except FileExistsError:
        return False
    except OSError as exc:
        logger.error("Failed to create empty label %s: %s", path, exc)
        return False
    os.close(fd)
    return True


def ensure_label_file(path: str | Path) -> bool:
    """Make sure a label file exists at `path` (an empty one, i.e. "annotated,
    no instances", when there is none). Creates the labels folder if needed.
    True when the file exists afterwards."""
    path = Path(path)
    if path.exists():
        return True
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("Failed to create %s: %s", path.parent, exc)
        return False
    _touch_empty_label(path)
    return path.exists()


def materialize_empty_labels(root: Path) -> int:
    """Ensure every image in a structured dataset has a label file.

    For each split (`train`, `val`) that has an `images/<split>` directory:
      - create the matching `labels/<split>` directory (so the labels folder
        exists even when the split holds no images), and
      - create a 0-byte `.txt` for every image that lacks one.

    Existing label files are left untouched (see `_touch_empty_label`). Returns
    the number of empty label files newly created. Idempotent.
    """
    root = Path(root)
    created = 0
    ext_len = len(YOLO_LABEL_EXT)
    for split in (YOLO_TRAIN_DIR, YOLO_VAL_DIR):
        img_dir = root / YOLO_IMAGES_SUBDIR / split
        if not img_dir.is_dir():
            continue
        lbl_dir = root / YOLO_LABELS_SUBDIR / split
        try:
            lbl_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            # Read-only dataset (read-only media / no write permission): skip
            # label creation rather than abort the open — viewing still works.
            logger.warning("Cannot create labels dir %s: %s", lbl_dir, exc)
            continue

        # One scandir of the labels dir gives O(1) membership checks below, so
        # the common re-open case (every label already present) costs a single
        # readdir instead of one failed open() syscall per image.
        existing: set[str] = set()
        try:
            with os.scandir(lbl_dir) as lit:
                for le in lit:
                    n = le.name
                    if n.endswith(YOLO_LABEL_EXT):
                        existing.add(n[:-ext_len])
        except OSError:
            pass

        try:
            it = os.scandir(img_dir)
        except OSError:
            continue
        with it:
            for entry in it:
                name = entry.name
                dot = name.rfind(".")
                if dot < 0 or name[dot:].lower() not in YOLO_IMAGE_EXTS:
                    continue
                stem = name[:dot]
                if stem in existing:
                    continue
                try:
                    if not entry.is_file():
                        continue
                except OSError:
                    continue
                if _touch_empty_label(lbl_dir / (stem + YOLO_LABEL_EXT)):
                    created += 1
    return created


def write_label_file(annotations: ImageAnnotations, num_keypoints: int = NUM_KEYPOINTS) -> bool:
    label_path = Path(annotations.label_path)
    try:
        label_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [_serialize(inst, num_keypoints) for inst in annotations.instances]
        atomic_write_text(label_path, "".join(line + "\n" for line in lines))
        return True
    except OSError as exc:
        logger.error("Failed to write %s: %s", label_path, exc)
        return False


def _serialize(ann: Annotation, num_keypoints: int = NUM_KEYPOINTS) -> str:
    parts: list[str] = [str(ann.class_id)]

    bbox = ann.bbox
    if bbox is None and ann.has_keypoints():
        # YOLO pose format cannot represent keypoints without a bbox —
        # synthesize a tight one so the keypoints survive the round-trip
        # instead of being silently dropped on the next parse.
        bbox = BBox.from_keypoints(ann.keypoints)
    if bbox is None and ann.has_mask():
        # Invariant: a mask always has a bbox. A bare `class <polygon>` line is
        # ambiguous with a `class bbox <polygon>` line, so never emit one —
        # derive the box from the polygon's extent when it is missing.
        bbox = BBox.from_polygon(ann.mask.points)

    if bbox is not None:
        parts += [_f(bbox.cx), _f(bbox.cy), _f(bbox.w), _f(bbox.h)]

    if ann.has_keypoints() and bbox is not None:
        kps = list(ann.keypoints)
        if num_keypoints > 0 and len(kps) != num_keypoints:
            # Exactly K triplets, always: with a mask after them, any other
            # count makes the parser read mask points as keypoints.
            logger.warning(
                "Instance has %d keypoints for a %d-keypoint dataset; writing %d",
                len(kps),
                num_keypoints,
                num_keypoints,
            )
            kps = (kps + [None] * num_keypoints)[:num_keypoints]
        for kp in kps:
            if kp is None:
                parts += ["0", "0", "0"]
            else:
                parts += [_f(kp.x), _f(kp.y), str(kp.visibility)]
    elif ann.has_mask() and bbox is not None and num_keypoints > 0:
        # bbox + mask with NO keypoints: pad the K empty keypoint slots so the
        # line is `class bbox <K kpts> <polygon>` (the unambiguous combined
        # layout). Without them, `class bbox <polygon>` is indistinguishable
        # from a bare polygon, and the parser mis-reads the 4 bbox numbers as
        # two phantom polygon vertices (dropping the bbox) on the next reload.
        parts += ["0", "0", "0"] * num_keypoints

    if ann.has_mask():
        for x, y in ann.mask.points:
            parts += [_f(x), _f(y)]

    return " ".join(parts)


def _f(v: float, precision: int = 6) -> str:
    return f"{v:.{precision}f}".rstrip("0").rstrip(".")

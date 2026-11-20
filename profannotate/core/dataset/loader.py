"""
profannotate/core/dataset/loader.py
Loads a validated YOLO11 dataset root into memory-efficient structures.
Uses lazy per-image loading — only metadata indexed at open time.

Hot-path performance: `load_dataset` pre-scans the labels directory once
into a stem-set instead of doing per-image `exists() + stat()`. On a
10k-image dataset this drops indexing from 20k+ syscalls to ~2.
"""

from __future__ import annotations

import logging
import operator
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from profannotate.config.constants import (
    DATA_YAML_FILENAME,
    YOLO_IMAGE_EXTS,
    YOLO_IMAGES_SUBDIR,
    YOLO_LABEL_EXT,
    YOLO_LABELS_SUBDIR,
    YOLO_TRAIN_DIR,
    YOLO_VAL_DIR,
)
from profannotate.config.skeleton import get_active_schema
from profannotate.utils.image import derive_label_path

logger = logging.getLogger(__name__)

_LBL_EXT_LEN = len(YOLO_LABEL_EXT)


def _build_label_stem_set(labels_dir: Path) -> set[str]:
    """One-pass scan of a labels directory. Returns the set of label-file
    stems (filename without `.txt`) that exist and are non-empty.

    Replaces two per-image syscalls (`exists()` + `stat()`) with one
    `os.scandir` over the labels directory.
    """
    stems: set[str] = set()
    if not labels_dir.is_dir():
        return stems
    try:
        it = os.scandir(labels_dir)
    except OSError:
        return stems
    with it:
        for entry in it:
            name = entry.name
            if not name.endswith(YOLO_LABEL_EXT):
                continue
            try:
                if entry.is_file() and entry.stat().st_size > 0:
                    stems.add(name[:-_LBL_EXT_LEN])
            except OSError:
                continue
    return stems


def _scan_images(img_dir: Path) -> list[os.DirEntry]:
    """Return image DirEntry objects in stable lexicographic order.

    Using `os.scandir` over `Path.iterdir()` saves one stat per entry
    (DirEntry caches `is_file()` from the directory readdir result).
    """
    if not img_dir.is_dir():
        return []
    try:
        it = os.scandir(img_dir)
    except OSError:
        return []
    out: list[os.DirEntry] = []
    with it:
        for entry in it:
            name = entry.name
            dot = name.rfind(".")
            if dot < 0:
                continue
            if name[dot:].lower() not in YOLO_IMAGE_EXTS:
                continue
            if not entry.is_file():
                continue
            out.append(entry)
    out.sort(key=operator.attrgetter("name"))
    return out


@dataclass(eq=False, slots=True)
class ImageEntry:
    """Lightweight index entry — full annotation loaded on demand.

    Paths are plain strings: at 100k+ entries the Path objects (2 per entry)
    dominated indexing allocations, and nearly every consumer either passes
    them straight to PIL/os/parser (which take str) or stringified them
    anyway. Wrap in Path() at the rare call sites that need Path APIs.

    Entries compare (and hash) by identity. The old field-by-field `__eq__`
    turned every `list.index(entry)` into an O(N) walk building two tuples
    per element. `gidx` and `split_pos` are set by `DatasetIndex` when the
    entry is added, so finding an entry's neighbours is O(1).
    """

    image_path: str
    label_path: str
    split: str  # "train" or "val"
    is_corrupted: bool = False
    has_label: bool = False
    gidx: int = -1  # position in DatasetIndex.entries; -1 until added
    split_pos: int = -1  # position in DatasetIndex.split_entries(split)


def _new_splits() -> dict[str, list[ImageEntry]]:
    return {YOLO_TRAIN_DIR: [], YOLO_VAL_DIR: []}


@dataclass(eq=False, slots=True)
class DatasetIndex:
    """Every image of an open dataset, in display order (train, then val).

    Add entries only through `add` / `extend`, or call `reindex` after editing
    `entries` directly. They keep each entry's `gidx` / `split_pos`, the path
    map, the per-split lists and the counters in step, which is what makes
    navigation and lookups O(1).

    The per-split lists are live: they grow as a streaming load extends the
    index. An entry's positions are set before it is appended, so a reader on
    another thread never sees an entry without them.
    """

    root: Path
    entries: list[ImageEntry] = field(default_factory=list)
    yaml_path: Path | None = None
    active_keypoint_names: list[str] = field(default_factory=list)
    kpt_config_synthesized: bool = False
    # Set when the keypoint count could not be resolved from a foreign dataset's
    # geometry (masks present) — the GUI must ask the annotator once and persist.
    kpt_config_needs_prompt: bool = False
    # Explicitly resolved keypoint count (0 = genuinely keypoint-free dataset).
    # None means "unresolved" → num_keypoints falls back to the active schema,
    # preserving legacy behavior for datasets that declare no kpt config.
    _keypoint_count: int | None = field(default=None, repr=False)

    # image_path → position in `entries`.
    path_to_gidx: dict[str, int] = field(default_factory=dict, repr=False)
    _splits: dict[str, list[ImageEntry]] = field(default_factory=_new_splits, repr=False)
    _annotated_count: int = field(default=0, repr=False)
    _corrupted_count: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        if self.entries:
            self.reindex()

    # ── Building ──────────────────────────────────────────────────────────────

    def extend(self, new: Iterable[ImageEntry]) -> None:
        """Append entries, assigning their positions and updating the maps."""
        entries = self.entries
        path_map = self.path_to_gidx
        splits = self._splits
        annotated = corrupted = 0
        for e in new:
            split_list = splits.get(e.split)
            if split_list is None:
                split_list = splits[e.split] = []
            gidx = len(entries)
            e.gidx = gidx
            e.split_pos = len(split_list)
            entries.append(e)
            split_list.append(e)
            path_map[e.image_path] = gidx
            if e.has_label:
                annotated += 1
            if e.is_corrupted:
                corrupted += 1
        self._annotated_count += annotated
        self._corrupted_count += corrupted

    def add(self, entry: ImageEntry) -> None:
        self.extend((entry,))

    def reindex(self) -> None:
        """Rebuild positions, maps and counters from `entries` as it stands."""
        entries = self.entries
        self.entries = []
        self.path_to_gidx = {}
        self._splits = _new_splits()
        self._annotated_count = self._corrupted_count = 0
        self.extend(entries)

    # ── Lookups (all O(1)) ────────────────────────────────────────────────────

    def split_entries(self, split: str) -> list[ImageEntry]:
        return self._splits.get(split, [])

    @property
    def train_entries(self) -> list[ImageEntry]:
        return self.split_entries(YOLO_TRAIN_DIR)

    @property
    def val_entries(self) -> list[ImageEntry]:
        return self.split_entries(YOLO_VAL_DIR)

    def entry_for_path(self, image_path: str) -> ImageEntry | None:
        gidx = self.path_to_gidx.get(image_path)
        return None if gidx is None else self.entries[gidx]

    def gidx_of(self, entry: ImageEntry) -> int | None:
        """Position of `entry` in `entries`. An entry object from an older
        index of the same dataset resolves by its path; None if the image is
        not in this index."""
        gidx = entry.gidx
        if 0 <= gidx < len(self.entries) and self.entries[gidx] is entry:
            return gidx
        return self.path_to_gidx.get(entry.image_path)

    def split_position(self, entry: ImageEntry) -> tuple[list[ImageEntry], int] | None:
        """(the entry's split list, its position in it), or None."""
        gidx = self.gidx_of(entry)
        if gidx is None:
            return None
        own = self.entries[gidx]
        return self._splits[own.split], own.split_pos

    def step(self, entry: ImageEntry, delta: int) -> ImageEntry | None:
        """The entry `delta` places from `entry` within its split, wrapping
        around at the split's ends. None if `entry` is not in this index."""
        found = self.split_position(entry)
        if found is None:
            return None
        split_list, pos = found
        return split_list[(pos + delta) % len(split_list)]

    # ── Counters ──────────────────────────────────────────────────────────────

    @property
    def num_keypoints(self) -> int:
        # An explicitly resolved count wins (0 included — a keypoint-free dataset).
        if self._keypoint_count is not None:
            return self._keypoint_count
        if self.active_keypoint_names:
            return len(self.active_keypoint_names)
        return get_active_schema().count

    @property
    def total(self) -> int:
        return len(self.entries)

    @property
    def annotated_count(self) -> int:
        return self._annotated_count

    @property
    def corrupted_count(self) -> int:
        return self._corrupted_count

    def update_entry(
        self,
        gidx: int,
        *,
        has_label: bool | None = None,
        is_corrupted: bool | None = None,
    ) -> ImageEntry:
        """Change an entry's status and keep the counters in step. Every
        status change (e.g. a save) goes through here."""
        e = self.entries[gidx]
        if has_label is not None and has_label != e.has_label:
            e.has_label = has_label
            self._annotated_count += 1 if has_label else -1
        if is_corrupted is not None and is_corrupted != e.is_corrupted:
            e.is_corrupted = is_corrupted
            self._corrupted_count += 1 if is_corrupted else -1
        return e


def _apply_yaml_kpt_config(index: DatasetIndex) -> None:
    """
    Read kpt_shape / keypoint_names from data.yaml into the index.
    If both are missing, infer the count from existing label files (or fall back
    to the full skeleton) and write the result back so the yaml is canonical.
    """
    from profannotate.core.dataset.yaml_handler import (
        load_yaml,
        resolve_keypoint_count,
        save_yaml,
    )

    data = load_yaml(index.root)
    names = data.get("keypoint_names")
    shape = data.get("kpt_shape")

    if isinstance(names, list) and names:
        index.active_keypoint_names = list(names)
        index._keypoint_count = len(names)
        if not (isinstance(shape, list) and len(shape) == 2 and shape[0] == len(names)):
            data["kpt_shape"] = [len(names), 3]
            data["keypoint_names"] = list(names)
            save_yaml(index.root, data)
        return

    if isinstance(shape, list) and len(shape) == 2 and isinstance(shape[0], int):
        n = shape[0]
        # An explicit kpt_shape is authoritative — including [0, 3], which
        # declares a genuinely keypoint-free (bbox / bbox+seg) dataset.
        default_names = get_active_schema().names_in_order()
        synthesized = (
            default_names[:n] if n <= len(default_names) else [f"kpt_{i}" for i in range(n)]
        )
        index.active_keypoint_names = synthesized
        index._keypoint_count = n
        data["keypoint_names"] = synthesized
        save_yaml(index.root, data)
        return

    # Neither key present — resolve from label geometry where possible.
    default_names = get_active_schema().names_in_order()
    count, confident = resolve_keypoint_count(index.root)
    if confident:
        # Recoverable: pure-pose N, or 0 for a detection dataset. Authoritative.
        synthesized = (
            default_names[:count]
            if count <= len(default_names)
            else [f"kpt_{i}" for i in range(count)]
        )
        index.active_keypoint_names = synthesized
        index._keypoint_count = count
        data["kpt_shape"] = [count, 3]
        data["keypoint_names"] = synthesized
        save_yaml(index.root, data)
        return

    # Ambiguous (masks present, N unrecoverable from counts) — the GUI must ask
    # the annotator once. Leave _keypoint_count None (display falls back to the
    # schema until answered) and DON'T stamp a guessed skeleton into the yaml.
    index.active_keypoint_names = default_names
    index.kpt_config_needs_prompt = True


def load_flat_dataset(root: Path) -> DatasetIndex:
    root = Path(root).resolve()
    index = DatasetIndex(root=root)
    yaml = root / DATA_YAML_FILENAME
    if yaml.exists():
        index.yaml_path = yaml

    # Walk via os.walk: avoids Path-allocation overhead of rglob. Label
    # existence comes from one scandir per label dir (stem set, same trick as
    # the split loader) instead of one stat() per image.
    found: list[ImageEntry] = []
    stem_cache: dict[Path, set[str]] = {}
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            dot = fn.rfind(".")
            if dot < 0 or fn[dot:].lower() not in YOLO_IMAGE_EXTS:
                continue
            img_path = os.path.join(dirpath, fn)
            lbl_path = derive_label_path(img_path)
            lbl_dir = lbl_path.parent
            stems = stem_cache.get(lbl_dir)
            if stems is None:
                stems = stem_cache[lbl_dir] = _build_label_stem_set(lbl_dir)
            found.append(
                ImageEntry(
                    image_path=img_path,
                    label_path=str(lbl_path),
                    split=YOLO_TRAIN_DIR,
                    has_label=fn[:dot] in stems,
                )
            )

    found.sort(key=operator.attrgetter("image_path"))
    index.extend(found)
    _apply_yaml_kpt_config(index)
    logger.info("Indexed %d images (flat) in %s", index.total, root)
    return index


def _iter_split(root: Path, split: str) -> Iterator[ImageEntry]:
    """Entries of one split of a structured dataset, in name order."""
    img_dir = root / YOLO_IMAGES_SUBDIR / split
    if not img_dir.is_dir():
        return
    lbl_dir = root / YOLO_LABELS_SUBDIR / split
    # One pass over labels gives O(1) per-image lookups below.
    label_stems = _build_label_stem_set(lbl_dir)
    # String concat, not Path arithmetic: 2 Path objects per entry was the
    # dominant indexing allocation at 100k images.
    lbl_prefix = str(lbl_dir) + os.sep
    for entry in _scan_images(img_dir):
        name = entry.name
        stem = name[: name.rfind(".")]
        yield ImageEntry(
            image_path=entry.path,
            label_path=lbl_prefix + stem + YOLO_LABEL_EXT,
            split=split,
            has_label=stem in label_stems,
        )


def load_dataset(root: str | Path) -> DatasetIndex:
    root = Path(root).resolve()
    index = DatasetIndex(root=root)
    yaml = root / DATA_YAML_FILENAME
    if yaml.exists():
        index.yaml_path = yaml

    for split in (YOLO_TRAIN_DIR, YOLO_VAL_DIR):
        index.extend(_iter_split(root, split))

    _apply_yaml_kpt_config(index)
    logger.info("Indexed %d images in %s", index.total, root)
    return index


def stream_dataset(
    root: str | Path,
    chunk_size: int = 2000,
):
    """Generator that yields `(index, is_final)` for progressive UI updates.

    The same index object is yielded every time, extended by up to
    `chunk_size` entries per yield; positions, split lists and counters are
    already valid on partial yields."""
    root = Path(root).resolve()
    index = DatasetIndex(root=root)
    yaml = root / DATA_YAML_FILENAME
    if yaml.exists():
        index.yaml_path = yaml

    chunk: list[ImageEntry] = []
    for split in (YOLO_TRAIN_DIR, YOLO_VAL_DIR):
        for entry in _iter_split(root, split):
            chunk.append(entry)
            if len(chunk) >= chunk_size:
                index.extend(chunk)
                chunk = []
                yield index, False  # partial

    if chunk:
        index.extend(chunk)

    _apply_yaml_kpt_config(index)
    yield index, True  # final

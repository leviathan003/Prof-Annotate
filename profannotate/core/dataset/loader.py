"""
profannotate/core/dataset/loader.py
Loads a validated YOLO11 dataset root into memory-efficient structures.
Uses lazy per-image loading — only metadata indexed at open time.

Structured datasets are read by `index_cache.DatasetScan`: one scandir per
folder instead of per-image `exists() + stat()` calls, and with the index
cache an unchanged images folder is not listed again and unchanged labels
are not re-read. Flat datasets pre-scan each labels directory once into a
stem set.
"""

from __future__ import annotations

import logging
import operator
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from profannotate.config.constants import (
    DATA_YAML_FILENAME,
    YOLO_IMAGE_EXTS,
    YOLO_LABEL_EXT,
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


ClassHist = tuple[tuple[int, int], ...]
"""A label file's class histogram: sorted ``(class_id, instance_count)`` pairs.
``()`` is a missing or empty label file."""

NO_CLASSES: ClassHist = ()
# Most images share a handful of histograms (e.g. "3 persons"); one shared
# tuple each keeps 100k entries from holding 100k copies.
_HISTS: dict[ClassHist, ClassHist] = {NO_CLASSES: NO_CLASSES}


def class_histogram(class_ids: Iterable[int]) -> ClassHist:
    return histogram_from_pairs(Counter(class_ids).items())


def histogram_from_pairs(pairs: Iterable[tuple[int, int]]) -> ClassHist:
    """The shared histogram for `(class_id, count)` pairs, in any order."""
    hist = tuple(sorted(pairs))
    return _HISTS.setdefault(hist, hist)


def read_label_classes(label_path: str) -> ClassHist:
    """Class histogram of a label file. Only the first field of each line is
    read; a missing or unreadable file counts as empty."""
    ids: list[int] = []
    try:
        with open(label_path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                head = line.split(None, 1)
                if head:
                    try:
                        ids.append(int(head[0]))
                    except ValueError:
                        pass
    except OSError:
        return NO_CLASSES
    return class_histogram(ids)


def iter_class_batches(
    entries: Iterable[ImageEntry],
    batch_size: int = 500,
    stop: Callable[[], bool] | None = None,
) -> Iterator[list[tuple[ImageEntry, ClassHist]]]:
    """Read the histogram of every entry whose classes are unknown, in
    batches for `DatasetIndex.fill_classes`. Entries are only read, never
    changed, so a worker thread may run this over entries the GUI owns.
    Stops early when `stop()` turns true."""
    batch: list[tuple[ImageEntry, ClassHist]] = []
    for e in entries:
        if e.classes is not None:
            continue
        if stop is not None and stop():
            return
        batch.append((e, read_label_classes(e.label_path) if e.has_label else NO_CLASSES))
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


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

    `classes` is the saved label's class histogram, None until it has been
    read. Change it only through `DatasetIndex.update_entry` / `fill_classes`,
    which keep the per-class totals in step.
    """

    image_path: str
    label_path: str
    split: str  # "train" or "val"
    is_corrupted: bool = False
    has_label: bool = False
    gidx: int = -1  # position in DatasetIndex.entries; -1 until added
    split_pos: int = -1  # position in DatasetIndex.split_entries(split)
    classes: ClassHist | None = None


def _new_splits() -> dict[str, list[ImageEntry]]:
    return {YOLO_TRAIN_DIR: [], YOLO_VAL_DIR: []}


@dataclass(eq=False, slots=True)
class DatasetIndex:
    """Every image of an open dataset, in display order (train, then val).

    Add entries only through `add` / `extend`, or call `reindex` after editing
    `entries` directly. They keep each entry's `gidx` / `split_pos`, the path
    map, the per-split lists and the counters in step, which is what makes
    navigation and lookups O(1).

    The per-split lists are live: they grow as the index is extended. The GUI
    only ever extends its index on the GUI thread (a streaming load hands it
    fresh chunks from `iter_entry_chunks`), so views never see rows appear
    without being told.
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
    # data.yaml `names` as id → name ({} when it declares none).
    class_names: dict[int, str] = field(default_factory=dict)

    # image_path → position in `entries`.
    path_to_gidx: dict[str, int] = field(default_factory=dict, repr=False)
    _splits: dict[str, list[ImageEntry]] = field(default_factory=_new_splits, repr=False)
    _annotated_count: int = field(default=0, repr=False)
    _corrupted_count: int = field(default=0, repr=False)
    # Totals over the entries whose `classes` is known: id → instances, and
    # id → images containing that class. Ids drop out when they reach 0.
    _class_instances: dict[int, int] = field(default_factory=dict, repr=False)
    _class_images: dict[int, int] = field(default_factory=dict, repr=False)
    _classes_known: int = field(default=0, repr=False)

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
            if e.classes is not None:
                self._count_classes(e.classes, 1)
                self._classes_known += 1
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
        self._class_instances, self._class_images = {}, {}
        self._classes_known = 0
        self.extend(entries)

    def apply_config(self, config: DatasetConfig) -> None:
        """Take the keypoint layout and class names read from data.yaml."""
        self.active_keypoint_names = list(config.keypoint_names)
        self._keypoint_count = config.keypoint_count
        self.kpt_config_needs_prompt = config.needs_prompt
        self.class_names = dict(config.class_names)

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

    @property
    def classes_pending(self) -> int:
        """Entries whose class histogram has not been read yet."""
        return len(self.entries) - self._classes_known

    def class_counts(self) -> dict[int, tuple[int, int]]:
        """class id → (instances, images containing it), over the entries
        whose histogram is known."""
        imgs = self._class_images
        return {cid: (n, imgs[cid]) for cid, n in self._class_instances.items()}

    def update_entry(
        self,
        gidx: int,
        *,
        has_label: bool | None = None,
        is_corrupted: bool | None = None,
        classes: ClassHist | None = None,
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
        if classes is not None:
            self._set_classes(e, classes)
        return e

    def fill_classes(self, results: Iterable[tuple[ImageEntry, ClassHist]]) -> int:
        """Record histograms read in the background. An entry whose histogram
        is already known (it was saved meanwhile) keeps it: the save is newer
        than the read. Entries not in this index are ignored. Returns how many
        were recorded."""
        entries = self.entries
        n = len(entries)
        filled = 0
        for e, hist in results:
            g = e.gidx
            if e.classes is None and 0 <= g < n and entries[g] is e:
                self._set_classes(e, hist)
                filled += 1
        return filled

    def _set_classes(self, e: ImageEntry, hist: ClassHist) -> None:
        old = e.classes
        if old is None:
            self._classes_known += 1
        elif old == hist:
            return
        else:
            self._count_classes(old, -1)
        e.classes = hist
        self._count_classes(hist, 1)

    def _count_classes(self, hist: ClassHist, sign: int) -> None:
        inst, imgs = self._class_instances, self._class_images
        for cid, n in hist:
            left = imgs.get(cid, 0) + sign
            if left > 0:
                imgs[cid] = left
                inst[cid] = inst.get(cid, 0) + sign * n
            else:
                imgs.pop(cid, None)
                inst.pop(cid, None)


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    """What data.yaml says about a dataset, resolved by `read_dataset_config`."""

    keypoint_names: tuple[str, ...] = ()
    # None = unresolved: num_keypoints falls back to the active schema.
    keypoint_count: int | None = None
    needs_prompt: bool = False
    class_names: dict[int, str] = field(default_factory=dict)


def read_dataset_config(root: str | Path) -> DatasetConfig:
    """
    Read kpt_shape / keypoint_names and the class names from data.yaml.
    If both keypoint keys are missing, infer the count from existing label
    files (sample-capped) and write the result back so the yaml is canonical.
    """
    from profannotate.core.dataset.yaml_handler import (
        class_names_of,
        load_yaml,
        resolve_keypoint_count,
        save_yaml,
    )

    root = Path(root)
    data = load_yaml(root)
    classes = class_names_of(data)
    names = data.get("keypoint_names")
    shape = data.get("kpt_shape")

    def _config(kpt_names: list[str], count: int | None, prompt: bool = False) -> DatasetConfig:
        return DatasetConfig(tuple(kpt_names), count, prompt, classes)

    if isinstance(names, list) and names:
        if not (isinstance(shape, list) and len(shape) == 2 and shape[0] == len(names)):
            data["kpt_shape"] = [len(names), 3]
            data["keypoint_names"] = list(names)
            save_yaml(root, data)
        return _config(list(names), len(names))

    default_names = get_active_schema().names_in_order()

    def _synth(n: int) -> list[str]:
        return default_names[:n] if n <= len(default_names) else [f"kpt_{i}" for i in range(n)]

    if isinstance(shape, list) and len(shape) == 2 and isinstance(shape[0], int):
        n = shape[0]
        # An explicit kpt_shape is authoritative — including [0, 3], which
        # declares a genuinely keypoint-free (bbox / bbox+seg) dataset.
        synthesized = _synth(n)
        data["keypoint_names"] = synthesized
        save_yaml(root, data)
        return _config(synthesized, n)

    # Neither key present — resolve from label geometry where possible.
    count, confident = resolve_keypoint_count(root)
    if confident:
        # Recoverable: pure-pose N, or 0 for a detection dataset. Authoritative.
        synthesized = _synth(count)
        data["kpt_shape"] = [count, 3]
        data["keypoint_names"] = synthesized
        save_yaml(root, data)
        return _config(synthesized, count)

    # Ambiguous (masks present, N unrecoverable from counts) — the GUI must ask
    # the annotator once. Leave the count unresolved (display falls back to the
    # schema until answered) and DON'T stamp a guessed skeleton into the yaml.
    return _config(default_names, None, prompt=True)


def new_index(root: str | Path) -> DatasetIndex:
    """An empty index for `root` (resolved), with its data.yaml path if any."""
    root = Path(root).resolve()
    yaml = root / DATA_YAML_FILENAME
    return DatasetIndex(root=root, yaml_path=yaml if yaml.exists() else None)


def flat_entries(root: str | Path) -> list[ImageEntry]:
    """Every image under a flat dataset root (labels beside the images), in
    path order, all in the train split."""
    root = Path(root).resolve()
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
            labelled = fn[:dot] in stems
            found.append(
                ImageEntry(
                    image_path=img_path,
                    label_path=str(lbl_path),
                    split=YOLO_TRAIN_DIR,
                    has_label=labelled,
                    classes=None if labelled else NO_CLASSES,
                )
            )
    found.sort(key=operator.attrgetter("image_path"))
    return found


def load_flat_dataset(root: Path) -> DatasetIndex:
    index = new_index(root)
    index.apply_config(read_dataset_config(index.root))
    index.extend(flat_entries(index.root))
    logger.info("Indexed %d images (flat) in %s", index.total, index.root)
    return index


def iter_entry_chunks(root: str | Path, chunk_size: int = 2000) -> Iterator[list[ImageEntry]]:
    """A structured dataset's entries (train, then val) in fresh lists of up
    to `chunk_size`, read from disk without the index cache. The entries
    belong to no index yet, so a worker thread can produce them while the GUI
    thread extends its own index. Unlabelled entries have NO_CLASSES; the
    classes of labelled ones are unknown (None)."""
    from profannotate.core.dataset.index_cache import DatasetScan

    return DatasetScan(root, use_cache=False).chunks(chunk_size)


def load_dataset(root: str | Path) -> DatasetIndex:
    index = new_index(root)
    index.apply_config(read_dataset_config(index.root))
    for chunk in iter_entry_chunks(index.root):
        index.extend(chunk)
    logger.info("Indexed %d images in %s", index.total, index.root)
    return index


def stream_dataset(
    root: str | Path,
    chunk_size: int = 2000,
):
    """Generator that yields `(index, is_final)` for progressive updates on a
    single thread (the GUI streams with `iter_entry_chunks` instead).

    The data.yaml config is applied first. The same index object is yielded
    every time, extended by up to `chunk_size` entries per yield; positions,
    split lists and counters are already valid on partial yields."""
    index = new_index(root)
    index.apply_config(read_dataset_config(index.root))
    for chunk in iter_entry_chunks(index.root, chunk_size):
        index.extend(chunk)
        yield index, False  # partial
    yield index, True  # final

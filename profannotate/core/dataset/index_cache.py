"""
profannotate/core/dataset/index_cache.py
Persistent index cache (plan 2.1): what a structured dataset's folders held
the last time it was opened, so a reopen skips the work that hasn't changed.

One sqlite file per dataset root, under `<user cache>/index/`. It holds:

- **each `images/<split>` folder's file list**, with the folder's mtime and
  inode. An image can only appear, vanish or be renamed by changing its
  folder's mtime, so an unchanged folder is not listed again.
- **each label file's size, mtime and class histogram.** Label folders are
  always listed and stat-ed: that is cheap, and a label rewritten in place
  (a script opening it with "w") changes the file's mtime but not its
  folder's. Only labels whose size or mtime changed are read again, which
  is what made a reopen read every label for the per-class counts.

Racy timestamps: something modified less than `RACY_NS` before it was looked
at could change again within the same timestamp tick (FAT counts in 2 s
steps), so such an observation is stored as untrusted and checked again on
the next open.

The cache is only a shortcut. Every row pairs a stat with what was read
after it, so a stale row is detected, never believed; and any error reading
or writing the file discards it, and the dataset is scanned as if new.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import stat
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from profannotate.config.constants import (
    YOLO_IMAGES_SUBDIR,
    YOLO_LABEL_EXT,
    YOLO_LABELS_SUBDIR,
    YOLO_TRAIN_DIR,
    YOLO_VAL_DIR,
)
from profannotate.core.dataset.loader import (
    NO_CLASSES,
    ClassHist,
    ImageEntry,
    _scan_images,
    histogram_from_pairs,
    read_label_classes,
)
from profannotate.utils.paths import user_cache_dir

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
RACY_NS = 2_000_000_000
_SPLITS = (YOLO_TRAIN_DIR, YOLO_VAL_DIR)
_LBL_EXT_LEN = len(YOLO_LABEL_EXT)
_INO_MASK = (1 << 63) - 1  # sqlite integers are signed 64-bit
_UNTRUSTED = -1  # stored in place of a racy mtime: never equals a real one

# stem → (size, mtime_ns or _UNTRUSTED, histogram or None when unknown)
LabelRow = tuple[int, int, "ClassHist | None"]

_SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE dirs(
    rel TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    ino INTEGER NOT NULL,
    observed_ns INTEGER NOT NULL,
    names BLOB NOT NULL
);
CREATE TABLE labels(
    split TEXT NOT NULL,
    stem TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    classes TEXT,
    PRIMARY KEY (split, stem)
) WITHOUT ROWID;
"""


def cache_dir() -> Path:
    return user_cache_dir() / "index"


def cache_file(root: str | Path) -> Path:
    """The cache file for a dataset root (which may not exist)."""
    key = str(Path(root).resolve())
    digest = hashlib.sha1(key.encode("utf-8", "surrogateescape")).hexdigest()[:20]
    return cache_dir() / f"{digest}.sqlite"


def has_cache(root: str | Path) -> bool:
    """True if `root` has been indexed on this machine before."""
    return cache_file(root).is_file()


def clear_cache(root: str | Path) -> None:
    _remove(cache_file(root))


def _remove(path: Path) -> None:
    for suffix in ("", "-wal", "-shm", "-journal"):
        try:
            os.unlink(f"{path}{suffix}")
        except OSError:
            pass


def _settled(mtime_ns: int, observed_ns: int) -> bool:
    return mtime_ns + RACY_NS < observed_ns


# ── Histogram encoding: "0:3,2:1"; "" is no classes, NULL unknown ────────────


def _encode_hist(hist: ClassHist | None) -> str | None:
    if hist is None:
        return None
    return ",".join(f"{cid}:{n}" for cid, n in hist)


def _decode_hist(text: str | None, memo: dict[str, ClassHist]) -> ClassHist | None:
    if text is None:
        return None
    hist = memo.get(text)
    if hist is None:
        if text:
            pairs = (part.split(":", 1) for part in text.split(","))
            hist = histogram_from_pairs((int(c), int(n)) for c, n in pairs)
        else:
            hist = NO_CLASSES
        memo[text] = hist
    return hist


def _storable(text: str) -> bool:
    """sqlite stores UTF-8; a non-UTF-8 file name (surrogate-escaped) can't be
    a TEXT key. Such a label is simply not cached."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


# ── The sqlite file ───────────────────────────────────────────────────────────


class _StaleCache(Exception):
    pass


class _CacheDB:
    """One open cache file. Use it on the thread that opened it."""

    def __init__(self, path: Path, root: Path) -> None:
        self.path = path
        conn = self.conn = sqlite3.connect(path, timeout=5.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                with conn:
                    conn.executescript(_SCHEMA)
                    conn.execute("INSERT INTO meta VALUES ('root', ?)", (_root_key(root),))
                    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            elif version != SCHEMA_VERSION:
                raise _StaleCache(f"schema {version}")
            row = conn.execute("SELECT value FROM meta WHERE key='root'").fetchone()
            if row is None or row[0] != _root_key(root):
                raise _StaleCache("root mismatch")
        except BaseException:
            conn.close()
            raise

    def listing(self, rel: str) -> tuple[int, int, int, list[str]] | None:
        """(mtime_ns, ino, observed_ns, names) stored for a folder, or None."""
        row = self.conn.execute(
            "SELECT mtime_ns, ino, observed_ns, names FROM dirs WHERE rel=?", (rel,)
        ).fetchone()
        if row is None:
            return None
        blob = row[3]
        names = blob.decode("utf-8", "surrogateescape").split("\0") if blob else []
        return row[0], row[1], row[2], names

    def labels(self, split: str) -> dict[str, LabelRow]:
        memo: dict[str, ClassHist] = {}
        return {
            stem: (size, mtime, _decode_hist(classes, memo))
            for stem, size, mtime, classes in self.conn.execute(
                "SELECT stem, size, mtime_ns, classes FROM labels WHERE split=?", (split,)
            )
        }

    def close(self) -> None:
        self.conn.close()


def _root_key(root: Path) -> str:
    return str(root).encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def _open_db(root: Path) -> _CacheDB | None:
    path = cache_file(root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning("Index cache disabled (%s): %s", path.parent, exc)
        return None
    for _attempt in range(2):
        try:
            return _CacheDB(path, root)
        except (sqlite3.Error, _StaleCache, ValueError) as exc:
            logger.info("Discarding index cache %s: %s", path, exc)
            _remove(path)
    return None


# ── Scanning ──────────────────────────────────────────────────────────────────


@dataclass
class ScanStats:
    """What a scan reused from the cache and what it had to do itself."""

    dirs_reused: int = 0  # image folders not listed again
    dirs_listed: int = 0
    labels_reused: int = 0  # labelled images whose histogram came from the cache
    labels_unknown: int = 0  # labelled images whose histogram had to be read
    labels_read: int = 0  # label files read for a histogram
    cached: bool = False  # a usable cache file was open


class DatasetScan:
    """A structured dataset's entries, reusing the index cache where it is
    still valid.

    Use it on one thread, in order: `chunks()`, then `read_classes()` for the
    histograms the cache didn't have, then `save()`. Entries come out with
    `has_label` set, NO_CLASSES when unlabelled and the cached histogram
    when it is still valid; `read_classes` yields the rest without touching
    the entries, so the GUI thread can own them meanwhile.
    """

    def __init__(self, root: str | Path, *, use_cache: bool = True) -> None:
        self.root = Path(root).resolve()
        self.stats = ScanStats()
        self._db = _open_db(self.root) if use_cache else None
        self.stats.cached = self._db is not None
        # Per scanned split: the label rows found now, and those the cache had.
        self._labels: dict[str, dict[str, LabelRow]] = {}
        self._cached_labels: dict[str, dict[str, LabelRow]] = {}
        # Image folders listed afresh: rel → (mtime_ns, ino, observed_ns, names).
        self._listed: dict[str, tuple[int, int, int, list[str]]] = {}
        # Labelled entries whose histogram is unknown: (entry, split, stem).
        self._pending: list[tuple[ImageEntry, str, str]] = []

    def _query(self, fn: Callable[[_CacheDB], object]):
        """fn(db), or None without a cache. A cache that fails to read is
        dropped and the scan carries on as if there had been none."""
        db = self._db
        if db is None:
            return None
        try:
            return fn(db)
        except (sqlite3.Error, ValueError, UnicodeError) as exc:
            logger.warning("Discarding unreadable index cache %s: %s", db.path, exc)
            self._db = None
            self.stats.cached = False
            self._cached_labels.clear()
            self._listed.clear()
            db.close()
            _remove(db.path)
            return None

    # ── Entries ───────────────────────────────────────────────────────────────

    def chunks(self, chunk_size: int = 2000) -> Iterator[list[ImageEntry]]:
        """Entries (train, then val, each in name order) in fresh lists of up
        to `chunk_size`."""
        chunk: list[ImageEntry] = []
        for split in _SPLITS:
            for entry in self._scan_split(split):
                chunk.append(entry)
                if len(chunk) >= chunk_size:
                    yield chunk
                    chunk = []
        if chunk:
            yield chunk

    def _scan_split(self, split: str) -> Iterator[ImageEntry]:
        """One split's entries, yielded as they are built: only the label
        folder has to be scanned before the first one."""
        img_dir = self.root / YOLO_IMAGES_SUBDIR / split
        names = self._image_names(f"{YOLO_IMAGES_SUBDIR}/{split}", img_dir)
        if names is None:
            return
        lbl_dir = self.root / YOLO_LABELS_SUBDIR / split
        labels = self._label_rows(split, lbl_dir)
        # String concat, not Path arithmetic: 2 Path objects per entry was the
        # dominant indexing allocation at 100k images.
        img_prefix = str(img_dir) + os.sep
        lbl_prefix = str(lbl_dir) + os.sep
        pending = self._pending
        stats = self.stats
        for name in names:
            stem = name[: name.rfind(".")]
            row = labels.get(stem)
            has_label = row is not None and row[0] > 0
            hist = row[2] if has_label else NO_CLASSES
            entry = ImageEntry(
                image_path=img_prefix + name,
                label_path=lbl_prefix + stem + YOLO_LABEL_EXT,
                split=split,
                has_label=has_label,
                classes=hist,
            )
            if has_label:
                if hist is None:
                    pending.append((entry, split, stem))
                    stats.labels_unknown += 1
                else:
                    stats.labels_reused += 1
            yield entry

    def _image_names(self, rel: str, img_dir: Path) -> list[str] | None:
        """The image file names in `img_dir`, sorted; None if it is missing."""
        observed = time.time_ns()
        try:
            st = os.stat(img_dir)  # before listing: a change meanwhile shows next time
        except OSError:
            return None
        if not stat.S_ISDIR(st.st_mode):
            return None
        ino = st.st_ino & _INO_MASK
        cached = self._query(lambda db: db.listing(rel))
        if cached is not None:
            c_mtime, c_ino, c_observed, c_names = cached
            if c_mtime == st.st_mtime_ns and c_ino == ino and _settled(c_mtime, c_observed):
                self.stats.dirs_reused += 1
                return c_names
        names = [e.name for e in _scan_images(img_dir)]
        self._listed[rel] = (st.st_mtime_ns, ino, observed, names)
        self.stats.dirs_listed += 1
        return names

    def _label_rows(self, split: str, lbl_dir: Path) -> dict[str, LabelRow]:
        """Every label file in `lbl_dir` with its size and mtime, and its
        histogram when it is empty or the cache's copy still matches."""
        cached = self._query(lambda db: db.labels(split)) or {}
        self._cached_labels[split] = cached
        rows: dict[str, LabelRow] = {}
        self._labels[split] = rows
        racy_from = time.time_ns() - RACY_NS
        try:
            it = os.scandir(lbl_dir)
        except OSError:
            return rows
        with it:
            for entry in it:
                name = entry.name
                if not name.endswith(YOLO_LABEL_EXT):
                    continue
                try:
                    if not entry.is_file():
                        continue
                    st = entry.stat()
                except OSError:
                    continue
                stem = name[:-_LBL_EXT_LEN]
                size, mtime = st.st_size, st.st_mtime_ns
                if mtime >= racy_from:  # not _settled(mtime, observed), inlined
                    mtime = _UNTRUSTED
                if size == 0:
                    hist: ClassHist | None = NO_CLASSES
                else:
                    c = cached.get(stem)
                    hist = None
                    if c is not None and c[0] == size and c[1] == mtime and mtime != _UNTRUSTED:
                        hist = c[2]
                rows[stem] = (size, mtime, hist)
        return rows

    # ── Histograms ────────────────────────────────────────────────────────────

    def read_classes(
        self, batch_size: int = 500, stop: Callable[[], bool] | None = None
    ) -> Iterator[list[tuple[ImageEntry, ClassHist]]]:
        """Read the histograms the cache didn't have, in batches of
        `(entry, histogram)` for `DatasetIndex.fill_classes`. Stops early when
        `stop()` turns true; what was read so far is still saved."""
        read: dict[tuple[str, str], ClassHist] = {}
        batch: list[tuple[ImageEntry, ClassHist]] = []
        for entry, split, stem in self._pending:
            if stop is not None and stop():
                return
            key = (split, stem)
            hist = read.get(key)
            if hist is None:
                # Read after the stat in _label_rows: if the file changed in
                # between, the stored stat is the older one and the next open
                # reads it again.
                hist = read[key] = read_label_classes(entry.label_path)
                self.stats.labels_read += 1
                rows = self._labels[split]
                row = rows.get(stem)
                if row is not None:
                    rows[stem] = (row[0], row[1], hist)
            batch.append((entry, hist))
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    # ── Persisting ────────────────────────────────────────────────────────────

    def save(self) -> None:
        """Write what this scan found back to the cache, then close it. Only
        what changed is written. Never raises: a cache that can't be written
        is discarded."""
        db = self._db
        if db is None:
            return
        self._db = None
        try:
            with db.conn:
                for rel, (mtime, ino, observed, names) in self._listed.items():
                    blob = "\0".join(names).encode("utf-8", "surrogateescape")
                    db.conn.execute(
                        "INSERT OR REPLACE INTO dirs VALUES (?, ?, ?, ?, ?)",
                        (rel, mtime, ino, observed, blob),
                    )
                for split, rows in self._labels.items():
                    self._save_labels(db.conn, split, rows, self._cached_labels.get(split, {}))
        except (sqlite3.Error, OSError) as exc:
            logger.warning("Could not write index cache %s: %s", db.path, exc)
            db.close()
            _remove(db.path)
            return
        db.close()

    @staticmethod
    def _save_labels(
        conn: sqlite3.Connection,
        split: str,
        rows: dict[str, LabelRow],
        cached: dict[str, LabelRow],
    ) -> None:
        gone = [(split, stem) for stem in cached.keys() - rows.keys()]
        if gone:
            conn.executemany("DELETE FROM labels WHERE split=? AND stem=?", gone)
        changed = [
            (split, stem, row[0], row[1], _encode_hist(row[2]))
            for stem, row in rows.items()
            if cached.get(stem) != row and _storable(stem)
        ]
        if changed:
            conn.executemany("INSERT OR REPLACE INTO labels VALUES (?, ?, ?, ?, ?)", changed)

    def close(self) -> None:
        """Close the cache without saving."""
        if self._db is not None:
            self._db.close()
            self._db = None

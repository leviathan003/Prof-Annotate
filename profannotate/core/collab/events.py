"""
profannotate/core/collab/events.py
Per-annotator event logs and the per-image state folded from them.

Every annotator appends only to their own `.profannotate/log/<id>.jsonl`,
one JSON event per line:

  {"t":1764158400.123,"img":"train/x.jpg","ev":"status","v":"done","by":"alice-at-lab.org"}

so two clones never edit the same line, and the `merge=union` attribute on
the logs keeps every line of both sides if git ever has to merge one.

`CollabState.apply` folds events last-writer-wins *per field*, each field
keeping the event with the greatest `(t, by)` key. That makes it commutative
and idempotent: logs can be read in any order, incrementally after a sync,
or twice, and every machine ends with the same state. Claims are kept per
annotator (each annotator's latest claim or release of an image wins), and
the owner is the annotator with the most recent claim still standing; so a
release only ever drops its own annotator's claim, whatever order the lines
arrive in.

Image keys are POSIX paths under `images/` ("train/x.jpg"), or under the
root for a flat dataset, so they match across machines and platforms.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from profannotate.config.constants import YOLO_IMAGES_SUBDIR

logger = logging.getLogger(__name__)

STATUSES = ("todo", "done", "review", "skip", "needs_fix")
EV_CLAIM, EV_RELEASE, EV_STATUS = "claim", "release", "status"
EVENT_TYPES = (EV_CLAIM, EV_RELEASE, EV_STATUS)
_STATUS_SET = frozenset(STATUSES)
_EVENT_SET = frozenset(EVENT_TYPES)
_HEAD_BYTES = 256  # a log whose first bytes changed was rewritten: read it again


class Event(NamedTuple):
    """One line of a log. A NamedTuple rather than a frozen dataclass: replay
    builds hundreds of thousands of them, and a tuple is several times cheaper
    to construct."""

    t: float  # unix seconds, millisecond precision
    img: str  # image key (see module docstring)
    ev: str  # EV_*
    v: str = ""  # the status, for EV_STATUS
    by: str = ""  # annotator id
    note: str = ""

    def to_json(self) -> str:
        d: dict = {"t": self.t, "img": self.img, "ev": self.ev}
        if self.v:
            d["v"] = self.v
        d["by"] = self.by
        if self.note:
            d["note"] = self.note
        return json.dumps(d, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def from_json(line: str, default_by: str = "") -> Event | None:
        """The event on `line`, or None when it is malformed, of an unknown
        type, or a status event with an unknown status."""
        try:
            d = json.loads(line)
        except ValueError:
            return None
        return _event_from_dict(d, default_by)


def _event_from_dict(d, default_by: str) -> Event | None:
    if type(d) is not dict:
        return None
    get = d.get
    ev = get("ev")
    img = get("img")
    t = get("t")
    v = get("v", "")
    if ev not in _EVENT_SET or type(img) is not str or not img or type(v) is not str:
        return None
    if type(t) is not float:
        if type(t) is not int:
            return None
        t = float(t)
    if ev == EV_STATUS and v not in _STATUS_SET:
        return None
    by = get("by") or default_by
    note = get("note", "")
    if type(by) is not str or type(note) is not str:
        return None
    # tuple.__new__ skips the NamedTuple's Python-level __new__ (replay hot path).
    return _new_tuple(Event, (t, img, ev, v, by, note))


_new_tuple = tuple.__new__


@dataclass(slots=True)
class ImageState:
    status: str = "todo"
    status_by: str = ""
    status_t: float = 0.0
    claimed_by: str = ""  # "" = unclaimed
    claim_t: float = 0.0
    note: str = ""
    # annotator → (t of their latest claim/release event, claimed?)
    claims: dict[str, tuple[float, bool]] | None = None


class CollabState:
    """Per-image state: image key → ImageState. See the module docstring for
    why `apply` is commutative and idempotent."""

    def __init__(self) -> None:
        self.images: dict[str, ImageState] = {}
        self.version = 0  # bumps on every change; UI caches key on it

    def __len__(self) -> int:
        return len(self.images)

    def apply(self, ev: Event) -> bool:
        """Fold one event in. True when it changed anything visible."""
        t, img, kind, v, by, note = ev
        st = self.images.get(img)
        if st is None:
            st = self.images[img] = ImageState()
        if kind == EV_STATUS:
            if t < st.status_t or (t == st.status_t and by <= st.status_by):
                return False
            st.status, st.status_by, st.status_t, st.note = v, by, t, note
            self.version += 1
            return True
        claims = st.claims
        if claims is None:
            claims = st.claims = {}
        claimed = kind == EV_CLAIM
        prev = claims.get(by)
        if prev is not None and (t < prev[0] or (t == prev[0] and claimed <= prev[1])):
            return False  # an older (or the same) event of this annotator
        claims[by] = (t, claimed)
        if claimed:
            # A newer claim than the owner's takes over; an older one changes
            # nothing visible (it only matters if the owner releases).
            if t < st.claim_t or (t == st.claim_t and by <= st.claimed_by):
                return False
            st.claimed_by, st.claim_t = by, t
        else:
            if by != st.claimed_by:
                return False  # only the owner's release changes the owner
            # The owner let go: the most recent claim still standing owns it.
            owner, owner_t = "", 0.0
            for who, (ct, active) in claims.items():
                if active and (ct > owner_t or (ct == owner_t and who > owner)):
                    owner, owner_t = who, ct
            st.claimed_by, st.claim_t = owner, owner_t
        self.version += 1
        return True

    def apply_all(self, events: Iterable[Event]) -> int:
        """Fold every event in; how many changed something."""
        apply = self.apply
        return sum(1 for ev in events if apply(ev))

    def get(self, img: str) -> ImageState | None:
        return self.images.get(img)

    def status_of(self, img: str) -> str:
        st = self.images.get(img)
        return st.status if st is not None else "todo"

    def claimed_by(self, img: str) -> str:
        st = self.images.get(img)
        return st.claimed_by if st is not None else ""

    def status_counts(self) -> dict[str, int]:
        """status → images, over images with a status other than todo."""
        out: dict[str, int] = {}
        for st in self.images.values():
            s = st.status
            if s != "todo":
                out[s] = out.get(s, 0) + 1
        return out

    def annotators(self) -> dict[str, dict[str, int]]:
        """annotator → {"done", "review", "skip", "needs_fix", "claimed"}: the
        statuses they set last (todo excluded) and the images they hold."""
        out: dict[str, dict[str, int]] = {}

        def row(who: str) -> dict[str, int]:
            r = out.get(who)
            if r is None:
                r = out[who] = {"done": 0, "review": 0, "skip": 0, "needs_fix": 0, "claimed": 0}
            return r

        for st in self.images.values():
            if st.status != "todo" and st.status_by:
                row(st.status_by)[st.status] += 1
            if st.claimed_by:
                row(st.claimed_by)["claimed"] += 1
        return out


class EventLog:
    """The event logs of one dataset, from the point of view of `annotator`:
    appends go to their own file, reads cover everyone's."""

    def __init__(self, root: str | Path, annotator: str) -> None:
        self.root = Path(root)
        self.annotator = annotator
        self.log_dir = self.root / ".profannotate" / "log"
        self.own_path = self.log_dir / f"{annotator}.jsonl"
        # file name → (bytes consumed, the file's first bytes when last read)
        self._offsets: dict[str, tuple[int, bytes]] = {}
        self._last_ms: int | None = None  # last stamped time of our own events

    # ── writing ──

    def append(self, events: Iterable[Event]) -> list[Event]:
        """Stamp `events` (by = this annotator, t = now, strictly increasing)
        and append them to the annotator's log in one write, flushed and
        fsynced. Returns the stamped events."""
        events = list(events)
        if not events:
            return []
        if self._last_ms is None:
            self._last_ms = self._own_last_ms()
        now = int(time.time() * 1000)
        stamped: list[Event] = []
        last = self._last_ms
        for ev in events:
            last = max(now, last + 1)
            stamped.append(ev._replace(t=last / 1000, by=self.annotator))
        self._last_ms = last
        text = "".join(ev.to_json() + "\n" for ev in stamped)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with open(self.own_path, "a", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        return stamped

    def _own_last_ms(self) -> int:
        """The latest t in our own log (its tail), so stamps never go back."""
        try:
            with open(self.own_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - 65536))
                tail = fh.read()
        except OSError:
            return 0
        best = 0
        for raw in tail.splitlines():
            ev = Event.from_json(raw.decode("utf-8", "replace"), self.annotator)
            if ev is not None:
                best = max(best, int(round(ev.t * 1000)))
        return best

    # ── reading ──

    def _log_files(self) -> list[Path]:
        try:
            return sorted(p for p in self.log_dir.glob("*.jsonl") if p.is_file())
        except OSError:
            return []

    def read_new(self) -> list[Event]:
        """Events not read before, from every log. A file that shrank or whose
        first bytes changed (rewritten by a merge) is read from the start
        again; re-applying events is harmless. A last line without its "\\n"
        is left for the next read."""
        out: list[Event] = []
        with _gc_paused():
            for path in self._log_files():
                out.extend(self._read_one(path))
        return out

    def _read_one(self, path: Path) -> list[Event]:
        try:
            events = self._read_file(path)
        except OSError as exc:
            logger.warning("Could not read %s: %s", path, exc)
            return []
        if path.name == self.own_path.name:
            mine = [round(e.t * 1000) for e in events if e.by == self.annotator]
            if mine and (self._last_ms is None or max(mine) > self._last_ms):
                self._last_ms = max(mine)
        return events

    def _read_file(self, path: Path) -> list[Event]:
        name = path.name
        offset, head = self._offsets.get(name, (0, b""))
        with open(path, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            if offset and (size < offset or fh.read(len(head)) != head):
                offset = 0  # rewritten, not appended to
            if offset >= size:
                return []
            fh.seek(offset)
            data = fh.read(size - offset)
            end = data.rfind(b"\n") + 1  # complete lines only
            if end == 0:
                return []
            consumed = offset + end
            if offset == 0:
                head = data[: min(end, _HEAD_BYTES)]
            elif len(head) < _HEAD_BYTES:
                fh.seek(0)
                head = fh.read(min(consumed, _HEAD_BYTES))
        self._offsets[name] = (consumed, head)
        return _parse_lines(data[:end], path.stem)

    def replay(self) -> CollabState:
        """A fresh state from every log, read from the start."""
        self._offsets.clear()
        state = CollabState()
        events = self.read_new()
        with _gc_paused():
            state.apply_all(events)
        return state


@contextmanager
def _gc_paused() -> Iterator[None]:
    """Replay allocates hundreds of thousands of small objects, which keeps
    triggering the cyclic collector for nothing (they form no cycles):
    pausing it cuts a 300k-event replay by about a third."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _parse_lines(data: bytes, default_by: str) -> list[Event]:
    """Events from complete JSONL lines; malformed lines are skipped (a
    union merge can, in theory, leave a damaged line behind).

    The lines are first parsed as one JSON array: a single call into the C
    decoder instead of one per line, which halves a 300k-event replay. Any
    malformed line makes that fail, and the lines are then parsed one by one."""
    text = data.decode("utf-8", "replace")
    try:
        items = json.loads("[" + text.rstrip("\n").replace("\n", ",") + "]")
    except ValueError:
        items = None
    bad = 0
    if items is None:
        items = []
        for raw in text.splitlines():
            if not raw:
                continue
            try:
                items.append(json.loads(raw))
            except ValueError:
                bad += 1
    out: list[Event] = []
    append = out.append
    for d in items:
        ev = _event_from_dict(d, default_by)
        if ev is None:
            bad += 1
        else:
            append(ev)
    if bad:
        logger.warning("Skipped %d malformed event line(s) in %s's log", bad, default_by)
    return out


# ── image keys ────────────────────────────────────────────────────────────────


def key_prefix(root: str | Path, flat: bool = False) -> str:
    """What to strip from an image path to get its key: `<root>/images/` for
    a structured dataset, `<root>/` for a flat one."""
    base = Path(root) if flat else Path(root) / YOLO_IMAGES_SUBDIR
    return str(base) + os.sep


def image_key(image_path: str, prefix: str) -> str:
    """The event-log key of `image_path` (POSIX separators on every OS)."""
    key = image_path[len(prefix):] if image_path.startswith(prefix) else image_path
    return key.replace(os.sep, "/") if os.sep != "/" else key

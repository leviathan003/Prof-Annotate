"""
profannotate/core/collab/summary.py
The commit message the Source Control tab proposes, e.g.

  annotate: 34 done, 3 review (train) [alice-at-lab.org]

built from the statuses the annotator set since the last commit (the latest
one per image) and the label files that changed. The annotator can edit it.
"""

from __future__ import annotations

from profannotate.core.collab.events import EV_STATUS, STATUSES, Event

_SPLITS = ("train", "val")


def _split_of(path: str) -> str | None:
    """"train"/"val" from an image key ("train/x.jpg") or a label path
    ("labels/train/x.txt", possibly under a subfolder)."""
    parts = path.replace("\\", "/").split("/")
    if "labels" in parts:
        i = len(parts) - 1 - parts[::-1].index("labels")
        if i + 1 < len(parts) and parts[i + 1] in _SPLITS:
            return parts[i + 1]
    for part in parts[:-1]:
        if part in _SPLITS:
            return part
    return None


def _splits_text(paths: list[str]) -> str:
    found = {s for s in map(_split_of, paths) if s}
    ordered = [s for s in _SPLITS if s in found]
    return f" ({'+'.join(ordered)})" if ordered else ""


def commit_message(changed_labels: list[str], my_events: list[Event], me: str) -> str:
    latest: dict[str, Event] = {}
    for ev in my_events:
        if ev.ev != EV_STATUS:
            continue
        prev = latest.get(ev.img)
        if prev is None or ev.t >= prev.t:
            latest[ev.img] = ev
    counts: dict[str, int] = {}
    for ev in latest.values():
        counts[ev.v] = counts.get(ev.v, 0) + 1
    if counts:
        what = ", ".join(
            f"{counts[s]} {s.replace('_', '-')}" for s in STATUSES if counts.get(s)
        )
        where = _splits_text([*latest, *changed_labels])
        return f"annotate: {what}{where} [{me}]"
    if changed_labels:
        n = len(changed_labels)
        noun = "label" if n == 1 else "labels"
        return f"annotate: {n} {noun}{_splits_text(changed_labels)} [{me}]"
    return f"annotate: update [{me}]"

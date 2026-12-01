"""The auto-generated commit message (plan 3.3)."""

from __future__ import annotations

from profannotate.core.collab.events import EV_CLAIM, EV_STATUS, Event
from profannotate.core.collab.summary import commit_message


def _st(t: float, img: str, v: str) -> Event:
    return Event(t, img, EV_STATUS, v, "alice")


def test_status_counts_latest_per_image() -> None:
    events = [
        _st(1, "train/a.jpg", "review"),
        _st(2, "train/a.jpg", "done"),  # a counts once, as done
        _st(1, "train/b.jpg", "done"),
        _st(1, "train/c.jpg", "needs_fix"),
        Event(1, "train/d.jpg", EV_CLAIM, by="alice"),  # claims don't count
    ]
    msg = commit_message(["labels/train/a.txt"], events, "alice")
    assert msg == "annotate: 2 done, 1 needs-fix (train) [alice]"


def test_both_splits() -> None:
    msg = commit_message([], [_st(1, "train/a.jpg", "done"), _st(1, "val/b.jpg", "skip")], "me")
    assert msg == "annotate: 1 done, 1 skip (train+val) [me]"


def test_labels_only_and_subfolder_paths() -> None:
    labels = ["data/ds/labels/val/x.txt", "data/ds/labels/val/y.txt"]
    assert commit_message(labels, [], "me") == "annotate: 2 labels (val) [me]"
    assert commit_message(labels[:1], [], "me") == "annotate: 1 label (val) [me]"
    assert commit_message(["data.yaml"], [], "me") == "annotate: 1 label [me]"


def test_nothing() -> None:
    assert commit_message([], [], "me") == "annotate: update [me]"

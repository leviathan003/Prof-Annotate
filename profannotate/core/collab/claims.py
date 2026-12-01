"""
profannotate/core/collab/claims.py
Soft locks. An annotator claims a batch of todo images; after a sync the
others see the claim, and editing an image someone else holds only warns.
Hard locks can't work offline, so there are none.

The functions here only read the state and return *unstamped* events (t=0);
`EventLog.append` stamps and writes them.
"""

from __future__ import annotations

from collections.abc import Iterable

from profannotate.core.collab.events import EV_CLAIM, EV_RELEASE, CollabState, Event

# Statuses that still need work: what a batch and "next todo" walk through.
_OPEN = frozenset(("todo", "needs_fix"))


def claim_next(state: CollabState, keys: Iterable[str], me: str, n: int) -> list[Event]:
    """Claims for the first `n` of `keys` (in order) that are todo and held by
    nobody. Images I already hold are skipped and don't count toward `n`."""
    out: list[Event] = []
    if n <= 0:
        return out
    images = state.images
    for key in keys:
        st = images.get(key)
        if st is not None and (st.status != "todo" or st.claimed_by):
            continue
        out.append(Event(0.0, key, EV_CLAIM, by=me))
        if len(out) >= n:
            break
    return out


def release(keys: Iterable[str], me: str) -> list[Event]:
    return [Event(0.0, key, EV_RELEASE, by=me) for key in keys]


def release_mine(state: CollabState, me: str, keys: Iterable[str] | None = None) -> list[Event]:
    """Releases for every image I hold (or those of `keys` that I hold)."""
    images = state.images
    if keys is None:
        held = [k for k, st in images.items() if st.claimed_by == me]
    else:
        held = [k for k in keys if (st := images.get(k)) is not None and st.claimed_by == me]
    return release(held, me)


def claimed_by_other(state: CollabState, key: str, me: str) -> str | None:
    """Who else holds `key`, or None when it is free or mine."""
    owner = state.claimed_by(key)
    return owner if owner and owner != me else None


def my_batch(state: CollabState, keys: Iterable[str], me: str) -> list[str]:
    """The images I hold that still need work (todo or needs_fix), in order."""
    images = state.images
    return [
        k
        for k in keys
        if (st := images.get(k)) is not None and st.claimed_by == me and st.status in _OPEN
    ]


def next_todo(state: CollabState, keys: list[str], me: str, after: str | None) -> str | None:
    """The next image to work on after `after` (wrapping around `keys`): the
    next one in my batch; when my batch is empty, the next todo or needs-fix
    image that is free or mine. None when there is none."""
    images = state.images
    n = len(keys)
    if not n:
        return None
    start = 0
    if after is not None:
        try:
            start = keys.index(after) + 1
        except ValueError:
            start = 0

    def scan(accept) -> str | None:
        for i in range(n):
            key = keys[(start + i) % n]
            if key == after:
                continue
            if accept(images.get(key)):
                return key
        return None

    mine = scan(lambda st: st is not None and st.claimed_by == me and st.status in _OPEN)
    if mine is not None:
        return mine
    return scan(lambda st: st is None or (st.status in _OPEN and st.claimed_by in ("", me)))

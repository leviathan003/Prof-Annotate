"""Soft claims (plan 3.1/3.4): claim the next N, release, my batch, next todo,
and conflicting claims."""

from __future__ import annotations

from profannotate.core.collab import claims as C
from profannotate.core.collab.events import EV_CLAIM, EV_RELEASE, EV_STATUS, CollabState, Event

KEYS = [f"train/{i}.jpg" for i in range(8)]


def _state(*events: Event) -> CollabState:
    s = CollabState()
    s.apply_all(events)
    return s


def _status(t, img, v, by="x") -> Event:
    return Event(t, img, EV_STATUS, v, by)


def _claim(t, img, by) -> Event:
    return Event(t, img, EV_CLAIM, by=by)


def test_claim_next_skips_done_and_claimed() -> None:
    s = _state(
        _status(1, KEYS[0], "done"),
        _claim(1, KEYS[1], "bob"),
        _claim(1, KEYS[2], "alice"),  # mine already: not re-claimed, not counted
        _status(1, KEYS[3], "needs_fix"),
    )
    evs = C.claim_next(s, KEYS, "alice", 3)
    assert [e.img for e in evs] == [KEYS[4], KEYS[5], KEYS[6]]
    assert all(e.ev == EV_CLAIM and e.by == "alice" and e.t == 0 for e in evs)
    assert C.claim_next(s, KEYS, "alice", 0) == []
    assert len(C.claim_next(s, KEYS, "alice", 100)) == 4  # everything left


def test_concurrent_claims_surface_after_sync() -> None:
    """alice and bob both claim the first images offline; once both logs are
    read, each image has one owner, and the loser is warned on edit."""
    alice = C.claim_next(CollabState(), KEYS, "alice", 2)
    bob = C.claim_next(CollabState(), KEYS, "bob", 2)
    s = _state(
        *(e._replace(t=10.0 + i) for i, e in enumerate(alice)),
        *(e._replace(t=20.0 + i) for i, e in enumerate(bob)),
    )
    assert s.claimed_by(KEYS[0]) == "bob"  # the later claim wins
    assert C.claimed_by_other(s, KEYS[0], "alice") == "bob"
    assert C.claimed_by_other(s, KEYS[0], "bob") is None
    assert C.claimed_by_other(s, KEYS[5], "alice") is None


def test_release_and_release_mine() -> None:
    s = _state(_claim(1, KEYS[0], "alice"), _claim(1, KEYS[1], "alice"), _claim(1, KEYS[2], "bob"))
    evs = C.release_mine(s, "alice")
    assert sorted(e.img for e in evs) == [KEYS[0], KEYS[1]]
    assert all(e.ev == EV_RELEASE for e in evs)
    assert [e.img for e in C.release_mine(s, "alice", [KEYS[1], KEYS[2]])] == [KEYS[1]]
    s.apply_all(e._replace(t=2.0) for e in evs)
    assert s.claimed_by(KEYS[0]) == "" and s.claimed_by(KEYS[2]) == "bob"


def test_my_batch_and_next_todo() -> None:
    s = _state(
        _claim(1, KEYS[2], "alice"),
        _claim(1, KEYS[4], "alice"),
        _claim(1, KEYS[5], "alice"),
        _status(2, KEYS[4], "done"),
        _status(2, KEYS[5], "needs_fix"),
        _claim(1, KEYS[6], "bob"),
    )
    assert C.my_batch(s, KEYS, "alice") == [KEYS[2], KEYS[5]]
    assert C.next_todo(s, KEYS, "alice", KEYS[2]) == KEYS[5]
    assert C.next_todo(s, KEYS, "alice", KEYS[5]) == KEYS[2]  # wraps
    assert C.next_todo(s, KEYS, "alice", None) == KEYS[2]
    # bob has no batch: the next free todo, skipping alice's claims and done.
    assert C.next_todo(s, KEYS, "bob", KEYS[1]) == KEYS[6]  # his own claim counts as his
    assert C.next_todo(s, KEYS, "carol", KEYS[1]) == KEYS[3]
    assert C.next_todo(s, KEYS, "carol", "not/in/list.jpg") == KEYS[0]
    assert C.next_todo(s, [], "carol", None) is None


def test_next_todo_none_left() -> None:
    s = _state(*(_status(1, k, "done") for k in KEYS))
    assert C.next_todo(s, KEYS, "alice", KEYS[0]) is None

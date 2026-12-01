"""Event logs and the state folded from them (plan 3.1/3.4): append/replay,
last-event-wins in any order, incremental reads, union-merged logs."""

from __future__ import annotations

import itertools
import json
import os
import random
import subprocess
import time
from pathlib import Path

import pytest

from profannotate.core.collab.events import (
    EV_CLAIM,
    EV_RELEASE,
    EV_STATUS,
    CollabState,
    Event,
    EventLog,
    image_key,
    key_prefix,
)


def st(t: float, img: str, v: str, by: str = "a", note: str = "") -> Event:
    return Event(t, img, EV_STATUS, v, by, note)


def cl(t: float, img: str, by: str) -> Event:
    return Event(t, img, EV_CLAIM, by=by)


def rl(t: float, img: str, by: str) -> Event:
    return Event(t, img, EV_RELEASE, by=by)


# ── Event (de)serialisation ───────────────────────────────────────────────────


def test_json_roundtrip() -> None:
    ev = Event(1764158400.123, "train/ü x.jpg", EV_STATUS, "needs_fix", "alice", "elbow off")
    line = ev.to_json()
    assert "\n" not in line and "ü" in line
    assert Event.from_json(line) == ev
    claim = Event(2.0, "val/b.jpg", EV_CLAIM, by="bob")
    assert json.loads(claim.to_json()) == {"t": 2.0, "img": "val/b.jpg", "ev": "claim", "by": "bob"}


@pytest.mark.parametrize(
    "line",
    [
        "",
        "not json",
        "[1, 2]",
        '{"t": 1, "img": "a", "ev": "explode"}',
        '{"t": 1, "img": "a", "ev": "status", "v": "finished"}',
        '{"t": "1", "img": "a", "ev": "claim"}',
        '{"t": 1, "img": "", "ev": "claim"}',
        '{"t": 1, "img": "a", "ev": "claim", "by": 5}',
    ],
)
def test_malformed_lines_are_rejected(line: str) -> None:
    assert Event.from_json(line) is None


def test_missing_by_comes_from_the_file() -> None:
    ev = Event.from_json('{"t": 3, "img": "a", "ev": "status", "v": "done"}', "carol")
    assert ev.by == "carol" and ev.t == 3.0


# ── CollabState ───────────────────────────────────────────────────────────────


def test_last_status_wins_in_any_order() -> None:
    events = [st(1, "x", "done", "a"), st(3, "x", "review", "b"), st(2, "x", "skip", "a")]
    for perm in itertools.permutations(events):
        s = CollabState()
        s.apply_all(perm)
        assert s.status_of("x") == "review"
        assert s.get("x").status_by == "b" and s.get("x").status_t == 3


def test_equal_times_break_ties_by_annotator() -> None:
    a, b = st(5, "x", "done", "alice"), st(5, "x", "needs_fix", "bob")
    for order in ((a, b), (b, a)):
        s = CollabState()
        s.apply_all(order)
        assert s.status_of("x") == "needs_fix"


def test_apply_is_idempotent_and_versions_bump() -> None:
    s = CollabState()
    ev = st(1, "x", "done", note="ok")
    assert s.apply(ev)
    v = s.version
    assert not s.apply(ev)
    assert s.version == v
    assert s.get("x").note == "ok"
    assert s.status_of("unknown") == "todo" and s.claimed_by("unknown") == ""


def test_claims_and_releases_commute() -> None:
    # bob claims, alice takes it over, bob later releases *his* claim:
    # alice still holds it, whatever order the lines are read in.
    events = [cl(1, "x", "bob"), cl(2, "x", "alice"), rl(3, "x", "bob")]
    for perm in itertools.permutations(events):
        s = CollabState()
        s.apply_all(perm)
        assert s.claimed_by("x") == "alice"
        assert s.get("x").claim_t == 2


def test_release_frees_and_reclaim_holds() -> None:
    s = CollabState()
    s.apply_all([cl(1, "x", "a"), rl(2, "x", "a")])
    assert s.claimed_by("x") == ""
    s.apply(cl(3, "x", "a"))
    assert s.claimed_by("x") == "a"
    assert not s.apply(cl(1.5, "x", "a"))  # older than a's latest event


def test_most_recent_standing_claim_owns() -> None:
    s = CollabState()
    s.apply_all([cl(1, "x", "a"), cl(2, "x", "b")])
    assert s.claimed_by("x") == "b"
    s.apply(rl(3, "x", "b"))
    assert s.claimed_by("x") == "a"  # a's claim still stands


def test_counts_and_annotators() -> None:
    s = CollabState()
    s.apply_all(
        [
            st(1, "a", "done", "alice"),
            st(1, "b", "done", "alice"),
            st(1, "c", "review", "bob"),
            st(1, "d", "todo", "bob"),
            cl(1, "e", "bob"),
            cl(1, "f", "bob"),
        ]
    )
    assert s.status_counts() == {"done": 2, "review": 1}
    ann = s.annotators()
    assert ann["alice"]["done"] == 2 and ann["alice"]["claimed"] == 0
    assert ann["bob"] == {"done": 0, "review": 1, "skip": 0, "needs_fix": 0, "claimed": 2}
    assert len(s) == 6


# ── EventLog ──────────────────────────────────────────────────────────────────


def test_append_stamps_and_replays(tmp_path: Path) -> None:
    log = EventLog(tmp_path, "alice")
    before = time.time()
    stamped = log.append([st(0, "train/a.jpg", "done", by="x"), cl(0, "train/b.jpg", "x")])
    assert [e.by for e in stamped] == ["alice", "alice"]
    # Whole milliseconds: a float bound like round(before, 3) - 0.001 can sit a
    # hair above the exact stamp.
    assert round(stamped[0].t * 1000) >= int(before * 1000)
    assert stamped[1].t > stamped[0].t  # strictly increasing
    assert log.own_path == tmp_path / ".profannotate" / "log" / "alice.jsonl"
    lines = log.own_path.read_text().splitlines()
    assert len(lines) == 2

    state = EventLog(tmp_path, "bob").replay()
    assert state.status_of("train/a.jpg") == "done"
    assert state.claimed_by("train/b.jpg") == "alice"


def test_stamps_never_go_back_across_restarts(tmp_path: Path, monkeypatch) -> None:
    log = EventLog(tmp_path, "a")
    (tmp_path / ".profannotate" / "log").mkdir(parents=True)
    future = Event(4102444800.0, "x", EV_STATUS, "done", "a")  # year 2100
    log.own_path.write_text(future.to_json() + "\n")
    fresh = EventLog(tmp_path, "a")
    (ev,) = fresh.append([st(0, "x", "review")])
    assert ev.t > future.t
    s = fresh.replay()
    assert s.status_of("x") == "review"


def test_read_new_is_incremental(tmp_path: Path) -> None:
    alice, bob = EventLog(tmp_path, "alice"), EventLog(tmp_path, "bob")
    reader = EventLog(tmp_path, "carol")
    alice.append([st(0, "a", "done")])
    assert len(reader.read_new()) == 1
    assert reader.read_new() == []
    bob.append([st(0, "b", "skip"), st(0, "c", "skip")])
    alice.append([st(0, "d", "review")])
    new = reader.read_new()
    assert sorted(e.img for e in new) == ["b", "c", "d"]


def test_partial_last_line_waits(tmp_path: Path) -> None:
    log_dir = tmp_path / ".profannotate" / "log"
    log_dir.mkdir(parents=True)
    path = log_dir / "a.jsonl"
    line = st(1, "x", "done", "a").to_json()
    path.write_text(line[:10])
    reader = EventLog(tmp_path, "r")
    assert reader.read_new() == []
    path.write_text(line + "\n")
    assert [e.img for e in reader.read_new()] == ["x"]


def test_rewritten_log_is_read_again(tmp_path: Path) -> None:
    log_dir = tmp_path / ".profannotate" / "log"
    log_dir.mkdir(parents=True)
    path = log_dir / "a.jsonl"
    path.write_text(st(1, "x", "done", "a").to_json() + "\n")
    reader = EventLog(tmp_path, "r")
    state = CollabState()
    state.apply_all(reader.read_new())
    # A merge put another line *before* the one already read.
    path.write_text(st(2, "y", "skip", "a").to_json() + "\n" + st(1, "x", "done", "a").to_json() + "\n")
    state.apply_all(reader.read_new())
    assert state.status_of("y") == "skip" and state.status_of("x") == "done"


def test_malformed_lines_are_skipped(tmp_path: Path) -> None:
    log_dir = tmp_path / ".profannotate" / "log"
    log_dir.mkdir(parents=True)
    (log_dir / "a.jsonl").write_text(
        "garbage\n" + st(1, "x", "done", "a").to_json() + "\n{\"t\":1}\n"
    )
    assert [e.img for e in EventLog(tmp_path, "r").read_new()] == ["x"]


def test_no_log_dir_is_empty(tmp_path: Path) -> None:
    log = EventLog(tmp_path, "a")
    assert log.read_new() == []
    assert len(log.replay()) == 0


def test_image_keys(tmp_path: Path) -> None:
    prefix = key_prefix(tmp_path)
    assert prefix == str(tmp_path / "images") + os.sep
    assert image_key(str(tmp_path / "images" / "train" / "a.jpg"), prefix) == "train/a.jpg"
    flat = key_prefix(tmp_path, flat=True)
    assert image_key(str(tmp_path / "sub" / "b.png"), flat) == "sub/b.png"


@pytest.mark.slow
def test_replay_300k_events_is_fast(tmp_path: Path) -> None:
    """100k images, 300k events over three annotators: about a second."""
    log_dir = tmp_path / ".profannotate" / "log"
    log_dir.mkdir(parents=True)
    rng = random.Random(1)
    statuses = ("done", "review", "skip", "needs_fix", "done")
    for who in ("alice", "bob", "carol"):
        lines = []
        for i in range(100_000):
            img = f"train/img_{rng.randrange(100_000):06d}.jpg"
            if i % 4 == 0:
                ev = cl(1e9 + i, img, who)
            else:
                ev = st(1e9 + i, img, statuses[i % 5], who)
            lines.append(ev.to_json())
        (log_dir / f"{who}.jsonl").write_text("\n".join(lines) + "\n")
    start = time.perf_counter()
    state = EventLog(tmp_path, "alice").replay()
    elapsed = time.perf_counter() - start
    assert len(state) > 90_000
    assert elapsed < 4.0, f"replay took {elapsed:.2f}s"


# ── union merge through git ───────────────────────────────────────────────────


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    return res.stdout


@pytest.mark.git
def test_logs_union_merge_in_git(tmp_path: Path) -> None:
    """Both sides appended to the same log file (one annotator on two
    machines): merge=union keeps every line and the state has all events."""
    from profannotate.core.collab.project import init_project

    repo = tmp_path / "ds"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    init_project(repo, schema="bbox")
    log = EventLog(repo, "alice")
    log.append([st(0, "train/a.jpg", "done")])
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")

    _git(repo, "checkout", "-q", "-b", "laptop")
    EventLog(repo, "alice").append([st(0, "train/b.jpg", "skip")])
    EventLog(repo, "bob").append([cl(0, "train/c.jpg", "bob")])
    _git(repo, "commit", "-qam", "laptop")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "bob")

    _git(repo, "checkout", "-q", "main")
    EventLog(repo, "alice").append([st(0, "train/d.jpg", "review")])
    _git(repo, "commit", "-qam", "desktop")
    _git(repo, "merge", "-q", "--no-edit", "laptop")  # would conflict without union

    assert _git(repo, "diff", "--name-only", "--diff-filter=U") == ""
    state = EventLog(repo, "carol").replay()
    assert state.status_of("train/a.jpg") == "done"
    assert state.status_of("train/b.jpg") == "skip"
    assert state.status_of("train/d.jpg") == "review"
    assert state.claimed_by("train/c.jpg") == "bob"

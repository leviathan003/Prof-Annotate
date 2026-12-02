"""Conflicts on a shared dataset, simulated against real git (1.2.0 RC).

Each case: two or three annotators clone one bare remote, work offline, and
sync with the app's steps (commit the dataset's files, pull --rebase, push).
Every case ends with all clones converged: the same labels, the same
data.yaml, the same folded progress state, and no conflict markers committed.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from profannotate.core.collab.events import EV_STATUS, Event
from profannotate.core.collab.precommit import check_label_files
from profannotate.core.collab.project import link_images
from profannotate.core.dataset.yaml_handler import load_yaml, save_yaml
from profannotate.core.git.repo import GitError

from .test_two_annotators import KEYS, LABEL, Machine, shared  # noqa: F401 (fixture)

pytestmark = pytest.mark.git


def _tree(m: Machine) -> dict[str, str]:
    return {
        str(p.relative_to(m.root)): p.read_text(encoding="utf-8")
        for p in sorted((m.root / "labels").rglob("*.txt"))
    }


def _converged(*machines: Machine) -> None:
    """Sync everyone until quiet, then everything must agree."""
    for _ in range(2):
        for m in machines:
            res = m.sync()
            assert res.ok, (m.name, res.conflicts, res.message)
    first = machines[0]
    for m in machines[1:]:
        assert _tree(m) == _tree(first), f"{m.name} labels differ from {first.name}"
        assert load_yaml(m.root) == load_yaml(first.root)
        a, b = m.state(), first.state()
        assert {k: a.status_of(k) for k in KEYS} == {k: b.status_of(k) for k in KEYS}
    for m in machines:
        labels = list((m.root / "labels").rglob("*.txt"))
        assert check_label_files(labels, 0) == {}, "conflict markers or broken lines committed"
        assert "<<<<<<<" not in (m.root / "data.yaml").read_text()


@pytest.fixture
def carol(shared, tmp_path, bare_remote, clone):  # noqa: F811
    _alice, _bob, images = shared
    m = Machine("Carol", "carol@lab.org", clone(bare_remote, tmp_path / "carol"))
    link_images(m.root, images)
    return m


# ── Label clashes ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("take", ["mine", "theirs"])
def test_both_label_an_unlabelled_image(shared, take) -> None:  # noqa: F811
    alice, bob, _ = shared
    new = "labels/train/img_003.txt"
    (alice.root / new).write_text("0 0.3 0.3 0.1 0.1\n")
    assert alice.sync().ok
    (bob.root / new).write_text("0 0.7 0.7 0.2 0.2\n")
    res = bob.sync()
    assert not res.ok and res.conflicts == [new]  # add/add
    (bob.repo.take_mine if take == "mine" else bob.repo.take_theirs)(new)
    assert bob.repo.continue_operation().ok
    bob.repo.push()
    _converged(alice, bob)
    want = "0 0.7 0.7 0.2 0.2\n" if take == "mine" else "0 0.3 0.3 0.1 0.1\n"
    assert (alice.root / new).read_text() == want


@pytest.mark.parametrize("deleter", ["alice", "bob"])
@pytest.mark.parametrize("take", ["mine", "theirs"])
def test_one_deletes_a_label_the_other_edits(shared, deleter, take) -> None:  # noqa: F811
    alice, bob, _ = shared
    first, second = (alice, bob) if deleter == "alice" else (bob, alice)
    (first.root / LABEL).unlink()
    assert first.sync().ok
    (second.root / LABEL).write_text("0 0.45 0.45 0.25 0.25\n")
    res = second.sync()
    assert not res.ok and res.conflicts == [LABEL]  # modify/delete
    (second.repo.take_mine if take == "mine" else second.repo.take_theirs)(LABEL)
    assert second.repo.continue_operation().ok
    second.repo.push()
    _converged(alice, bob)
    kept = take == "mine"  # the editor kept their edit, or took the deletion
    assert (alice.root / LABEL).exists() == kept


@pytest.mark.parametrize("take", ["mine", "theirs"])
def test_both_change_data_yaml(shared, take) -> None:  # noqa: F811
    alice, bob, _ = shared
    a = load_yaml(alice.root)
    a["names"] = ["human"]
    save_yaml(alice.root, a)
    assert alice.sync().ok
    b = load_yaml(bob.root)
    b["names"], b["nc"] = ["person", "bicycle"], 2
    save_yaml(bob.root, b)
    res = bob.sync()
    assert not res.ok and res.conflicts == ["data.yaml"]
    (bob.repo.take_mine if take == "mine" else bob.repo.take_theirs)("data.yaml")
    assert bob.repo.continue_operation().ok
    bob.repo.push()
    _converged(alice, bob)
    names = load_yaml(alice.root)["names"]
    assert names == (["person", "bicycle"] if take == "mine" else ["human"])


def test_several_conflicts_are_settled_one_by_one(shared) -> None:  # noqa: F811
    alice, bob, _ = shared
    paths = [f"labels/train/img_00{i}.txt" for i in range(3)]
    for p in paths:
        (alice.root / p).write_text("0 0.2 0.2 0.1 0.1\n")
    assert alice.sync().ok
    for p in paths:
        (bob.root / p).write_text("0 0.8 0.8 0.1 0.1\n")
    res = bob.sync()
    assert not res.ok and sorted(res.conflicts) == paths
    bob.repo.take_theirs(paths[0])
    blocked = bob.repo.continue_operation()
    assert not blocked.ok and sorted(blocked.conflicts) == paths[1:]  # refused while any is left
    bob.repo.take_mine(paths[1])
    bob.repo.take_theirs(paths[2])
    assert bob.repo.continue_operation().ok
    bob.repo.push()
    _converged(alice, bob)
    assert (alice.root / paths[1]).read_text() == "0 0.8 0.8 0.1 0.1\n"


def test_abort_returns_to_before_the_sync(shared) -> None:  # noqa: F811
    alice, bob, _ = shared
    (alice.root / LABEL).write_text("0 0.1 0.1 0.1 0.1\n")
    assert alice.sync().ok
    mine = "0 0.9 0.9 0.1 0.1\n"
    (bob.root / LABEL).write_text(mine)
    assert not bob.sync().ok
    bob.repo.abort_operation()
    assert not bob.repo.rebase_in_progress() and not bob.repo.merge_in_progress()
    assert (bob.root / LABEL).read_text() == mine  # Bob's work is intact
    res = bob.sync()  # a later sync meets the same clash again
    assert not res.ok and res.conflicts == [LABEL]
    bob.repo.take_mine(LABEL)
    assert bob.repo.continue_operation().ok
    bob.repo.push()
    _converged(alice, bob)


# ── Progress marks and claims ────────────────────────────────────────────────


def test_conflicting_marks_settle_on_the_latest_everywhere(shared) -> None:  # noqa: F811
    alice, bob, _ = shared
    alice.log().append([Event(0.0, KEYS[0], EV_STATUS, "done")])
    time.sleep(0.01)  # Bob's mark is the later one
    bob.log().append([Event(0.0, KEYS[0], EV_STATUS, "needs_fix")])
    assert alice.sync().ok
    assert bob.sync().ok  # the logs union-merge: never a conflict
    _converged(alice, bob)
    assert alice.state().status_of(KEYS[0]) == "needs_fix"
    assert bob.state().status_of(KEYS[0]) == "needs_fix"


def test_three_way_claim_collision_has_one_owner(shared, carol) -> None:  # noqa: F811
    from profannotate.core.collab.claims import claim_next

    alice, bob, _ = shared
    for m in (alice, bob, carol):
        m.log().append(claim_next(m.state(), KEYS, m.me, 2))
    _converged(alice, bob, carol)
    owners = {alice.state().claimed_by(k) for k in KEYS[:2]}
    assert len(owners) == 1 and owners <= {alice.me, bob.me, carol.me}


# ── Remotes ──────────────────────────────────────────────────────────────────


def test_a_rejected_push_recovers_with_another_sync(shared, carol) -> None:  # noqa: F811
    """Carol pushes between Bob's pull and Bob's push."""
    alice, bob, _ = shared
    (bob.root / "labels/train/img_004.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    bob.commit()
    assert bob.repo.pull_rebase().ok
    (carol.root / "labels/train/img_005.txt").write_text("0 0.4 0.4 0.2 0.2\n")
    assert carol.sync().ok
    with pytest.raises(GitError):
        bob.repo.push()  # non-fast-forward
    assert bob.sync().ok
    _converged(alice, bob, carol)
    assert (alice.root / "labels/train/img_004.txt").exists()
    assert (alice.root / "labels/train/img_005.txt").exists()


def test_a_missing_remote_fails_cleanly(shared, tmp_path) -> None:  # noqa: F811
    alice, _bob, _ = shared
    remote = Path(alice.repo.run("remote", "get-url", "origin").stdout.strip())
    moved = tmp_path / "moved.git"
    remote.rename(moved)
    (alice.root / LABEL).write_text("0 0.33 0.33 0.1 0.1\n")
    assert alice.commit("offline work")
    head = alice.repo.run("rev-parse", "HEAD").stdout
    with pytest.raises(GitError):  # the remote is gone: a clear error, nothing half done
        alice.repo.pull_rebase()
    assert alice.repo.run("rev-parse", "HEAD").stdout == head  # the local commit is kept
    assert not alice.repo.rebase_in_progress()
    moved.rename(remote)
    assert alice.sync().ok


# ── Scale ────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_hundreds_of_labels_with_thirty_conflicts(shared) -> None:  # noqa: F811
    alice, bob, _ = shared
    many = [f"labels/train/bulk_{i:03d}.txt" for i in range(300)]
    for p in many:
        (alice.root / p).write_text("0 0.5 0.5 0.2 0.2\n")
    assert alice.sync().ok
    assert bob.sync().ok
    for p in many:
        (alice.root / p).write_text("0 0.51 0.5 0.2 0.2\n")
    assert alice.sync().ok
    for p in many[:30]:
        (bob.root / p).write_text("0 0.49 0.5 0.2 0.2\n")
    t0 = time.perf_counter()
    res = bob.sync()
    assert not res.ok and sorted(res.conflicts) == many[:30]
    for p in res.conflicts:
        bob.repo.take_theirs(p)
    assert bob.repo.continue_operation().ok
    bob.repo.push()
    assert time.perf_counter() - t0 < 30
    _converged(alice, bob)
    assert all((bob.root / p).read_text() == "0 0.51 0.5 0.2 0.2\n" for p in many)

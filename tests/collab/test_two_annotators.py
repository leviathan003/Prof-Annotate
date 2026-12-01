"""Two annotators, one shared dataset (plan 3.5), headless.

Alice shares a dataset through a bare remote; Bob clones it and links his
own copy of the images. Both work offline and sync with the same steps the
app's Sync runs (commit the dataset's files, pull --rebase, push), against
core.git and core.collab only:

- concurrent claims of the same images settle to one owner on both machines,
  and the other one sees the clash;
- both annotators' progress logs merge (one file each, merge=union);
- the same label edited on both machines stops the pull; either side can be
  taken, and both machines end up with the same file;
- an image copy that differs from the manifest is reported;
- commits made offline sync later on top of the other's work.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from profannotate.core.collab.claims import claim_next, claimed_by_other
from profannotate.core.collab.events import EV_STATUS, Event, EventLog
from profannotate.core.collab.manifest import (
    build_manifest,
    read_manifest,
    verify_images,
    write_manifest,
)
from profannotate.core.collab.project import (
    annotator_id,
    images_dir,
    init_project,
    link_images,
    unlink_images,
)
from profannotate.core.collab.scope import dataset_paths
from profannotate.core.dataset.yaml_handler import save_yaml
from profannotate.core.git.repo import GitRepo, PullResult

from .conftest import commit_all, git

pytestmark = pytest.mark.git

KEYS = [f"train/img_{i:03d}.jpg" for i in range(6)]
LABEL = "labels/train/img_000.txt"


@dataclass
class Machine:
    name: str
    email: str
    repo: GitRepo

    @property
    def root(self) -> Path:
        return self.repo.root

    @property
    def me(self) -> str:
        return annotator_id(self.name, self.email)

    def log(self) -> EventLog:
        return EventLog(self.root, self.me)

    def state(self):
        return self.log().replay()

    def commit(self, message: str = "annotate") -> str | None:
        paths = dataset_paths(self.repo.status())
        return self.repo.commit(message, paths=paths, author=(self.name, self.email))

    def sync(self) -> PullResult:
        """What the app's Sync does."""
        self.commit()
        res = self.repo.pull_rebase()
        if res.ok:
            self.repo.push()
        return res


@pytest.fixture
def shared(tmp_path, bare_remote, clone):
    """(alice, bob, shared image folder): a shared dataset of 6 images."""
    images = tmp_path / "share" / "images"
    for i, key in enumerate(KEYS):
        p = images / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes([i]) * (1000 + i))
    (images / "val").mkdir()

    alice = Machine("Alice", "alice@lab.org", clone(bare_remote, tmp_path / "alice"))
    root = alice.root
    link_images(root, images)
    save_yaml(root, {"nc": 1, "names": ["person"], "kpt_shape": [0, 3], "path": str(root)})
    (root / "labels" / "train").mkdir(parents=True)
    (root / LABEL).write_text("0 0.5 0.5 0.2 0.2\n")
    init_project(root)
    write_manifest(root, build_manifest(images_dir(root)))
    commit_all(alice.repo, "init")
    alice.repo.push()
    assert not [p for p in git(root, "ls-files").split() if p.startswith("images")]
    assert "path:" not in (root / "data.yaml").read_text()

    bob = Machine("Bob", "bob@lab.org", clone(bare_remote, tmp_path / "bob"))
    assert not (bob.root / "images").exists()
    link_images(bob.root, images)
    return alice, bob, images


def test_concurrent_claims_settle_to_one_owner(shared) -> None:
    alice, bob, _ = shared
    for m in (alice, bob):  # both claim the first three, offline
        m.log().append(claim_next(m.state(), KEYS, m.me, 3))
    assert alice.sync().ok
    assert bob.sync().ok
    assert alice.sync().ok  # picks up Bob's claims

    a, b = alice.state(), bob.state()
    owners = {k: a.claimed_by(k) for k in KEYS[:3]}
    assert owners == {k: b.claimed_by(k) for k in KEYS[:3]}  # both agree
    assert set(owners.values()) <= {alice.me, bob.me}
    for key, owner in owners.items():
        loser = bob if owner == alice.me else alice
        assert claimed_by_other(loser.state(), key, loser.me) == owner
    # The next claim skips what is taken.
    nxt = claim_next(b, KEYS, bob.me, 2)
    assert [e.img for e in nxt] == KEYS[3:5]


def test_both_progress_logs_merge(shared) -> None:
    alice, bob, _ = shared
    alice.log().append([Event(0.0, KEYS[0], EV_STATUS, "done")])
    bob.log().append([Event(0.0, KEYS[1], EV_STATUS, "review")])
    assert alice.sync().ok
    assert bob.sync().ok  # no conflict: one log per annotator
    assert alice.sync().ok
    for m in (alice, bob):
        st = m.state()
        assert st.status_of(KEYS[0]) == "done"
        assert st.status_of(KEYS[1]) == "review"
        assert st.annotators()[alice.me]["done"] == 1
        assert st.annotators()[bob.me]["review"] == 1


def test_same_annotator_on_two_machines_merges_its_own_log(
    shared, tmp_path, bare_remote, clone
) -> None:
    alice, _, images = shared
    laptop = Machine("Alice", "alice@lab.org", clone(bare_remote, tmp_path / "laptop"))
    link_images(laptop.root, images)
    alice.log().append([Event(0.0, KEYS[2], EV_STATUS, "done")])
    laptop.log().append([Event(0.0, KEYS[3], EV_STATUS, "skip")])
    assert alice.sync().ok
    assert laptop.sync().ok  # merge=union: both machines appended the same file
    st = laptop.state()
    assert (st.status_of(KEYS[2]), st.status_of(KEYS[3])) == ("done", "skip")


@pytest.mark.parametrize("take", ["mine", "theirs"])
def test_same_label_edited_on_both_machines(shared, take) -> None:
    alice, bob, _ = shared
    (alice.root / LABEL).write_text("0 0.4 0.4 0.3 0.3\n")
    assert alice.sync().ok
    (bob.root / LABEL).write_text("0 0.6 0.6 0.1 0.1\n")
    res = bob.sync()
    assert not res.ok and res.conflicts == [LABEL]
    if take == "mine":
        bob.repo.take_mine(LABEL)
        expected = "0 0.6 0.6 0.1 0.1\n"
    else:
        bob.repo.take_theirs(LABEL)
        expected = "0 0.4 0.4 0.3 0.3\n"
    assert bob.repo.continue_operation().ok
    bob.repo.push()
    assert alice.sync().ok
    assert (alice.root / LABEL).read_text() == expected
    assert (bob.root / LABEL).read_text() == expected


def test_a_different_image_copy_is_reported(shared, tmp_path) -> None:
    _alice, bob, images = shared
    mine = tmp_path / "bob_images"
    shutil.copytree(images, mine)
    (mine / KEYS[0]).unlink()  # missing
    (mine / KEYS[1]).write_bytes(b"x" * 5)  # changed size
    unlink_images(bob.root)
    link_images(bob.root, mine)
    report = verify_images(images_dir(bob.root), read_manifest(bob.root), full=True)
    assert report.missing == [KEYS[0]]
    assert report.size_mismatch == [KEYS[1]]
    assert not report.ok


def test_offline_commits_sync_later(shared) -> None:
    alice, bob, _ = shared
    (alice.root / "labels/train/img_001.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    assert alice.commit("first, offline")
    alice.log().append([Event(0.0, KEYS[1], EV_STATUS, "done")])
    assert alice.commit("second, offline")
    (bob.root / "labels/train/img_002.txt").write_text("0 0.5 0.5 0.3 0.3\n")
    assert bob.sync().ok  # Bob pushes first
    assert alice.sync().ok  # Alice's two commits go on top
    assert bob.sync().ok
    subjects = [c.subject for c in bob.repo.log()]
    assert subjects[:2] == ["second, offline", "first, offline"]
    assert (bob.root / "labels/train/img_001.txt").exists()
    assert bob.state().status_of(KEYS[1]) == "done"

"""The git CLI wrapper (plan 3.2) against real repositories in tmp_path:
status parsing, commits with the annotator's identity, history, push/pull
through a bare remote, and conflicts resolved from the annotator's side in
both a rebase and a merge (where git's ours/theirs are swapped)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from profannotate.core.git import repo as repo_mod
from profannotate.core.git.reader import (
    AnnotationCommit,
    find_repo_root,
    get_last_annotation_commit,
    is_git_repo,
)
from profannotate.core.git.repo import GitError, GitRepo, git_available, git_version

from .conftest import commit_all, git, write

pytestmark = pytest.mark.git

LABEL = "labels/train/a.txt"


@pytest.fixture
def repo(tmp_path: Path) -> GitRepo:
    return GitRepo.init(tmp_path / "work")


@pytest.fixture
def pair(bare_remote, clone, tmp_path):
    """alice and bob share a remote that already holds one label commit."""
    alice = clone(bare_remote, tmp_path / "alice", name="Alice", email="alice@lab.org")
    write(alice, LABEL, "0 0.5 0.5 0.2 0.2\n")
    commit_all(alice, "initial label")
    alice.push()
    bob = clone(bare_remote, tmp_path / "bob", name="Bob", email="bob@lab.org")
    return alice, bob


def _diverge(alice: GitRepo, bob: GitRepo) -> None:
    """Both edit the same label line; alice pushes first."""
    write(alice, LABEL, "0 0.1 0.1 0.1 0.1\n")
    alice.commit("alice edit", paths=[LABEL])
    alice.push()
    write(bob, LABEL, "0 0.9 0.9 0.1 0.1\n")
    bob.commit("bob edit", paths=[LABEL])


# ── availability / discovery ──────────────────────────────────────────────────


def test_git_is_available() -> None:
    assert git_available()
    assert git_version() and git_version()[0].isdigit()


def test_discover_finds_the_top_level_from_a_subfolder_and_a_file(repo) -> None:
    f = write(repo, "labels/train/x.txt", "")
    assert GitRepo.discover(f.parent).root == repo.root
    assert GitRepo.discover(f).root == repo.root


def test_discover_outside_a_repository(tmp_path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    assert GitRepo.discover(plain) is None
    assert GitRepo.discover(tmp_path / "missing" / "deeper") is None


def test_without_git_nothing_is_discovered(repo, monkeypatch, tmp_path) -> None:
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert not git_available()
    assert git_version() is None
    assert GitRepo.discover(repo.root) is None
    assert not is_git_repo(repo.root)
    assert find_repo_root(repo.root) is None


def test_running_git_when_it_is_missing_raises(repo, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(GitError, match="Could not run git"):
        repo.status()


# ── status ────────────────────────────────────────────────────────────────────


def test_fresh_repository_status(repo) -> None:
    st = repo.status()
    assert st.branch == "main"
    assert st.upstream is None
    assert (st.ahead, st.behind) == (0, 0)
    assert st.entries == []
    assert not st.rebase_in_progress and not st.merge_in_progress
    assert repo.head() is None


def test_status_kinds_and_awkward_names(repo) -> None:
    write(repo, "tracked.txt", "a\n")
    write(repo, "gone.txt", "x\n")
    write(repo, "old name.txt", "r\n")
    commit_all(repo, "base")

    write(repo, "tracked.txt", "b\n")  # modified, unstaged
    (repo.root / "gone.txt").unlink()  # deleted
    git(repo.root, "mv", "old name.txt", "new näme.txt")  # rename with space + non-ASCII
    write(repo, "staged new.txt", "s\n")
    git(repo.root, "add", "staged new.txt")
    write(repo, "labels/train/ünï cødé.txt", "u\n")  # untracked, nested

    st = repo.status()
    by_path = {e.path: e for e in st.entries}
    assert by_path["tracked.txt"].kind == "changed" and by_path["tracked.txt"].xy == ".M"
    assert by_path["gone.txt"].xy == ".D"
    assert by_path["new näme.txt"].xy[0] == "R"
    assert "old name.txt" not in by_path
    assert by_path["staged new.txt"].xy == "A."
    assert st.untracked == ["labels/train/ünï cødé.txt"]
    assert set(st.changed) == {"tracked.txt", "gone.txt", "new näme.txt", "staged new.txt"}
    assert st.conflicted == []


def test_status_reports_upstream_ahead_and_behind(pair) -> None:
    alice, bob = pair
    st = alice.status()
    assert st.upstream == "origin/main"
    assert (st.ahead, st.behind) == (0, 0)

    write(alice, "labels/train/b.txt", "1\n")
    alice.commit("b", paths=["labels/train/b.txt"])
    alice.push()
    write(bob, "labels/train/c.txt", "2\n")
    bob.commit("c", paths=["labels/train/c.txt"])
    bob.fetch()
    st = bob.status()
    assert (st.ahead, st.behind) == (1, 1)


def test_detached_head_has_no_branch(repo) -> None:
    write(repo, "f.txt", "1\n")
    first = commit_all(repo, "one")
    write(repo, "f.txt", "2\n")
    commit_all(repo, "two")
    git(repo.root, "checkout", "-q", first)
    assert repo.status().branch is None


# ── commits and history ───────────────────────────────────────────────────────


def test_commit_uses_the_annotators_identity(repo) -> None:
    write(repo, LABEL, "0 0.5 0.5 0.2 0.2\n")
    sha = repo.commit("annotate: 1 label", paths=[LABEL], author=("Alice A.", "alice@lab.org"))
    assert sha == repo.head()
    who = git(repo.root, "log", "-1", "--format=%an|%ae|%cn|%ce|%s").strip()
    assert who == "Alice A.|alice@lab.org|Alice A.|alice@lab.org|annotate: 1 label"


def test_commit_without_identity_anywhere_still_works_with_author(repo, git_env) -> None:
    git_env.write_text("[init]\n\tdefaultBranch = main\n", encoding="utf-8")
    write(repo, LABEL, "0\n")
    assert repo.commit("x", paths=[LABEL], author=("Bob", "bob@lab.org"))


def test_commit_only_takes_the_given_paths(repo) -> None:
    write(repo, "labels/train/a.txt", "a\n")
    write(repo, "labels/train/b.txt", "b\n")
    repo.commit("only a", paths=["labels/train/a.txt"])
    assert repo.status().untracked == ["labels/train/b.txt"]
    assert repo.show("HEAD", "labels/train/a.txt") == "a\n"
    assert repo.show("HEAD", "labels/train/b.txt") is None


def test_commit_with_nothing_staged_returns_none(repo) -> None:
    assert repo.commit("empty") is None
    write(repo, "f.txt", "1\n")
    commit_all(repo, "one")
    assert repo.commit("again", paths=["f.txt"]) is None


def test_commit_stages_deletions(repo) -> None:
    write(repo, LABEL, "0\n")
    commit_all(repo, "add")
    (repo.root / LABEL).unlink()
    assert repo.commit("remove", paths=[LABEL])
    assert repo.show("HEAD", LABEL) is None


def test_add_takes_thousands_of_paths(repo) -> None:
    paths = [f"labels/train/img_{i:05d}.txt" for i in range(3000)]
    for p in paths:
        write(repo, p, "0\n")
    repo.add(paths)
    staged = git(repo.root, "diff", "--cached", "--name-only").split()
    assert len(staged) == 3000


def test_multiline_message_round_trips(repo) -> None:
    write(repo, "f.txt", "1\n")
    repo.commit("subject line\n\nbody line one\nbody line two", paths=["f.txt"])
    assert git(repo.root, "log", "-1", "--format=%B").strip().endswith("body line two")


def test_log_last_commit_and_show(repo) -> None:
    write(repo, LABEL, "v1\n")
    first = repo.commit("first", paths=[LABEL], author=("A", "a@x"))
    write(repo, "other.txt", "o\n")
    repo.commit("unrelated", paths=["other.txt"])
    write(repo, LABEL, "v2\n")
    repo.commit("second", paths=[LABEL], author=("B", "b@x"))

    commits = repo.log(LABEL)
    assert [c.subject for c in commits] == ["second", "first"]
    assert commits[1].hash == first and commits[1].short and first.startswith(commits[1].short)
    assert commits[0].author == "B" and commits[0].email == "b@x"
    assert commits[0].date[:4].isdigit() and "T" in commits[0].date
    assert len(repo.log()) == 3
    assert len(repo.log(n=1)) == 1
    assert repo.last_commit(repo.root / LABEL).subject == "second"
    assert repo.show(first, LABEL) == "v1\n"
    assert repo.show("HEAD", repo.root / LABEL) == "v2\n"  # absolute path accepted
    assert repo.show(first, "nope.txt") is None
    assert repo.last_commit("never-committed.txt") is None


def test_log_of_an_unborn_branch_is_empty(repo) -> None:
    assert repo.log() == []
    assert repo.log("x.txt") == []


def test_rel_handles_absolute_relative_and_outside_paths(repo, tmp_path) -> None:
    assert repo.rel(repo.root / "labels" / "train" / "a.txt") == "labels/train/a.txt"
    assert repo.rel("labels/train/a.txt") == "labels/train/a.txt"
    with pytest.raises(GitError):
        repo.rel(tmp_path / "elsewhere.txt")


def test_rel_through_a_symlinked_parent(repo, tmp_path) -> None:
    link = tmp_path / "link-to-work"
    link.symlink_to(repo.root, target_is_directory=True)
    assert repo.rel(link / "labels" / "a.txt") == "labels/a.txt"


def test_added_lines(repo) -> None:
    log = ".profannotate/log/alice.jsonl"
    write(repo, log, '{"n":1}\n{"n":2}\n')
    assert repo.added_lines(log) == ['{"n":1}', '{"n":2}']  # unborn, untracked
    commit_all(repo, "log")
    assert repo.added_lines(log) == []
    with (repo.root / log).open("a", encoding="utf-8") as fh:
        fh.write('{"n":3}\n')
    git(repo.root, "add", log)  # staged …
    with (repo.root / log).open("a", encoding="utf-8") as fh:
        fh.write('{"n":4}\n')  # … and unstaged both count
    assert repo.added_lines(log) == ['{"n":3}', '{"n":4}']
    assert repo.added_lines("missing.jsonl") == []


def test_failing_command_raises_with_details(repo) -> None:
    with pytest.raises(GitError) as err:
        repo.run("definitely-not-a-git-command")
    assert err.value.returncode not in (None, 0)
    assert "failed" in str(err.value)
    res = repo.run("definitely-not-a-git-command", check=False)
    assert res.returncode != 0


def test_timeout_raises_git_error(repo, monkeypatch) -> None:
    def _slow(*_a, **_k):
        raise subprocess.TimeoutExpired(cmd="git", timeout=1)

    monkeypatch.setattr(repo_mod.subprocess, "run", _slow)
    with pytest.raises(GitError, match="longer than"):
        repo.run("status", timeout=1)


# ── remotes: push and pull ────────────────────────────────────────────────────


def test_pull_without_a_remote_is_a_no_op(repo) -> None:
    write(repo, "f.txt", "1\n")
    commit_all(repo, "one")
    res = repo.pull_rebase()
    assert res.ok and res.up_to_date and res.message == "no remote"
    with pytest.raises(GitError, match="no remote"):
        repo.push()


def test_first_push_to_an_empty_remote_sets_the_upstream(bare_remote, clone, tmp_path) -> None:
    alice = clone(bare_remote, tmp_path / "alice")
    assert alice.remotes() == ["origin"]
    assert not alice.has_upstream()
    res = alice.pull_rebase()  # nothing on the remote yet
    assert res.ok and res.up_to_date
    write(alice, LABEL, "0\n")
    alice.commit("first", paths=[LABEL])
    alice.push()
    assert alice.has_upstream()
    assert alice.status().upstream == "origin/main"
    assert git(bare_remote, "log", "--format=%s", "main").strip() == "first"


def test_pull_fast_forwards_and_reports_up_to_date(pair) -> None:
    alice, bob = pair
    assert bob.pull_rebase().up_to_date
    write(alice, "labels/train/b.txt", "1\n")
    alice.commit("b", paths=["labels/train/b.txt"])
    alice.push()
    res = bob.pull_rebase()
    assert res.ok and not res.up_to_date
    assert (bob.root / "labels/train/b.txt").read_text() == "1\n"


def test_pull_replays_local_commits_on_top(pair) -> None:
    alice, bob = pair
    write(alice, "labels/train/b.txt", "alice\n")
    alice.commit("alice b", paths=["labels/train/b.txt"])
    alice.push()
    write(bob, "labels/train/c.txt", "bob\n")
    bob.commit("bob c", paths=["labels/train/c.txt"])
    res = bob.pull_rebase()
    assert res.ok and res.conflicts == []
    assert [c.subject for c in bob.log(n=3)] == ["bob c", "alice b", "initial label"]
    bob.push()
    st = bob.status()
    assert (st.ahead, st.behind) == (0, 0)


def test_union_merged_logs_never_conflict(pair) -> None:
    """With `merge=union`, both annotators appending to a shared file merge
    line-wise (each has their own log in practice; this is the safety net)."""
    alice, bob = pair
    log = ".profannotate/log/shared.jsonl"
    write(alice, ".gitattributes", ".profannotate/log/*.jsonl merge=union\n")
    write(alice, log, '{"a":0}\n')
    commit_all(alice, "attrs")
    alice.push()
    assert bob.pull_rebase().ok
    with (alice.root / log).open("a") as fh:
        fh.write('{"a":1}\n')
    alice.commit("a1", paths=[log])
    alice.push()
    with (bob.root / log).open("a") as fh:
        fh.write('{"b":1}\n')
    bob.commit("b1", paths=[log])
    res = bob.pull_rebase()
    assert res.ok and res.conflicts == []
    lines = (bob.root / log).read_text().splitlines()
    assert sorted(lines) == sorted(['{"a":0}', '{"a":1}', '{"b":1}'])


# ── conflicts ─────────────────────────────────────────────────────────────────


def test_rebase_conflict_is_reported_with_mine_and_theirs(pair) -> None:
    alice, bob = pair
    _diverge(alice, bob)
    res = bob.pull_rebase()
    assert not res.ok
    assert res.conflicts == [LABEL]
    assert bob.rebase_in_progress() and not bob.merge_in_progress()
    st = bob.status()
    assert st.rebase_in_progress and st.conflicted == [LABEL]
    # git calls the upstream "ours" during a rebase; the wrapper doesn't.
    assert bob.mine_text(LABEL) == "0 0.9 0.9 0.1 0.1\n"
    assert bob.theirs_text(LABEL) == "0 0.1 0.1 0.1 0.1\n"


def test_rebase_take_mine_then_continue(pair) -> None:
    alice, bob = pair
    _diverge(alice, bob)
    bob.pull_rebase()
    bob.take_mine(LABEL)
    assert (bob.root / LABEL).read_text() == "0 0.9 0.9 0.1 0.1\n"
    assert bob.conflicts() == []
    res = bob.continue_operation()
    assert res.ok and not bob.rebase_in_progress()
    assert [c.subject for c in bob.log(n=3)] == ["bob edit", "alice edit", "initial label"]
    assert [c.author for c in bob.log(n=2)] == ["Bob", "Alice"]
    bob.push()


def test_rebase_take_theirs_skips_the_emptied_commit(pair) -> None:
    alice, bob = pair
    _diverge(alice, bob)
    alice_head = alice.head()
    bob.pull_rebase()
    bob.take_theirs(LABEL)
    assert (bob.root / LABEL).read_text() == "0 0.1 0.1 0.1 0.1\n"
    res = bob.continue_operation()
    assert res.ok and not bob.rebase_in_progress()
    assert bob.head() == alice_head  # bob's commit had nothing left
    assert bob.status().entries == []


def test_edited_resolution_is_marked_resolved(pair) -> None:
    alice, bob = pair
    _diverge(alice, bob)
    bob.pull_rebase()
    write(bob, LABEL, "0 0.5 0.5 0.3 0.3\n")  # merged by hand
    bob.mark_resolved(LABEL)
    assert bob.continue_operation().ok
    assert bob.show("HEAD", LABEL) == "0 0.5 0.5 0.3 0.3\n"


def test_continue_with_unresolved_conflicts_returns_them(pair) -> None:
    alice, bob = pair
    _diverge(alice, bob)
    bob.pull_rebase()
    res = bob.continue_operation()
    assert not res.ok and res.conflicts == [LABEL]
    assert bob.rebase_in_progress()


def test_abort_returns_to_before_the_pull(pair) -> None:
    alice, bob = pair
    _diverge(alice, bob)
    before = bob.head()
    bob.pull_rebase()
    bob.abort_operation()
    assert not bob.rebase_in_progress()
    assert bob.head() == before
    assert (bob.root / LABEL).read_text() == "0 0.9 0.9 0.1 0.1\n"
    bob.abort_operation()  # nothing in progress: no-op
    assert bob.continue_operation().ok


def _merge_conflict(repo: GitRepo) -> None:
    """Local branch `main` and branch `other` edit the same line; merge."""
    write(repo, LABEL, "base\n")
    commit_all(repo, "base")
    git(repo.root, "checkout", "-q", "-b", "other")
    write(repo, LABEL, "other side\n")
    commit_all(repo, "other")
    git(repo.root, "checkout", "-q", "main")
    write(repo, LABEL, "my side\n")
    commit_all(repo, "mine")
    res = repo.run("merge", "--no-edit", "other", check=False)
    assert res.returncode != 0


@pytest.mark.parametrize("take, expected", [("mine", "my side\n"), ("theirs", "other side\n")])
def test_merge_conflict_sides(repo, take, expected) -> None:
    _merge_conflict(repo)
    assert repo.merge_in_progress() and not repo.rebase_in_progress()
    assert repo.conflicts() == [LABEL]
    assert repo.mine_text(LABEL) == "my side\n"
    assert repo.theirs_text(LABEL) == "other side\n"
    getattr(repo, f"take_{take}")(LABEL)
    assert (repo.root / LABEL).read_text() == expected
    res = repo.continue_operation()
    assert res.ok and not repo.merge_in_progress()
    assert len(git(repo.root, "log", "-1", "--format=%P").split()) == 2  # a merge commit


def test_merge_abort(repo) -> None:
    _merge_conflict(repo)
    repo.abort_operation()
    assert not repo.merge_in_progress()
    assert (repo.root / LABEL).read_text() == "my side\n"


def test_modify_delete_conflict_take_the_deletion(pair) -> None:
    alice, bob = pair
    (alice.root / LABEL).unlink()
    alice.commit("alice deletes", paths=[LABEL])
    alice.push()
    write(bob, LABEL, "0 0.7 0.7 0.1 0.1\n")
    bob.commit("bob edits", paths=[LABEL])
    res = bob.pull_rebase()
    assert res.conflicts == [LABEL]
    assert bob.theirs_text(LABEL) is None
    bob.take_theirs(LABEL)
    assert not (bob.root / LABEL).exists()
    assert bob.continue_operation().ok


def test_merge_fallback_when_rebase_cannot_start(pair) -> None:
    """A dirty tree stops `pull --rebase` before it begins; the merge pull
    still brings in non-overlapping remote work."""
    alice, bob = pair
    write(alice, "labels/train/b.txt", "alice\n")
    alice.commit("alice b", paths=["labels/train/b.txt"])
    alice.push()
    write(bob, "labels/train/c.txt", "bob\n")
    bob.commit("bob c", paths=["labels/train/c.txt"])
    write(bob, LABEL, "uncommitted edit\n")  # unrelated to alice's change
    res = bob.pull_rebase()
    assert res.ok
    assert (bob.root / "labels/train/b.txt").read_text() == "alice\n"
    assert (bob.root / LABEL).read_text() == "uncommitted edit\n"
    assert not bob.rebase_in_progress() and not bob.merge_in_progress()


# ── the status-bar reader ─────────────────────────────────────────────────────


def test_reader_last_annotation_commit(repo) -> None:
    lbl = write(repo, LABEL, "0\n")
    assert get_last_annotation_commit(lbl) is None
    sha = repo.commit("annotate: one", paths=[LABEL], author=("Alice", "alice@lab.org"))
    assert is_git_repo(lbl.parent)
    assert find_repo_root(lbl.parent) == repo.root
    for root in (None, repo.root):
        c = get_last_annotation_commit(lbl, root)
        assert isinstance(c, AnnotationCommit)
        assert c.author == "Alice" and c.email == "alice@lab.org"
        assert c.commit_hash == sha[:8]
        assert c.message == "annotate: one"
        assert c.timestamp[:4].isdigit()


def test_reader_outside_a_repository(tmp_path) -> None:
    f = tmp_path / "x.txt"
    f.write_text("0\n")
    assert not is_git_repo(tmp_path)
    assert find_repo_root(tmp_path) is None
    assert get_last_annotation_commit(f) is None
    assert get_last_annotation_commit(f, tmp_path) is None


def test_identity_lets_a_rebase_commit_without_any_git_config(
    bare_remote, clone, tmp_path, monkeypatch
) -> None:
    """An annotator with no git identity (only the app's settings) can still
    sync: the rebase that replays their commit needs a committer."""
    alice = clone(bare_remote, tmp_path / "alice")
    write(alice, "a.txt", "a\n")
    commit_all(alice, "a")
    alice.push()
    bob = clone(bare_remote, tmp_path / "bob")
    write(alice, "b.txt", "b\n")
    commit_all(alice, "b")
    alice.push()

    empty = tmp_path / "empty-gitconfig"
    empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("EMAIL", "")  # git's last-resort identity source
    write(bob, "c.txt", "c\n")
    assert bob.commit("c", paths=["c.txt"], author=("Bob", "bob@lab.org"))
    bob.identity = ("Bob", "bob@lab.org")
    assert bob.pull_rebase().ok
    head = git(bob.root, "log", "-1", "--format=%an|%cn|%s").strip()
    assert head == "Bob|Bob|c"

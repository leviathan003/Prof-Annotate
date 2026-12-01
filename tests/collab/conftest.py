"""Fixtures for the collaboration tests (plan 3.5).

`git_env` (autouse here) gives every test its own global git config: a
throwaway identity, `main` as the default branch, no signing, no system
config. Nothing reads or writes the developer's ~/.gitconfig.

`bare_remote` is an empty bare repository standing in for the shared remote;
`clone(remote, dest, name=, email=)` makes a working copy of it with its own
annotator identity (alice, bob, …).
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from profannotate.core.git.repo import GitRepo

_GIT_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_AUTHOR_NAME",
    "GIT_AUTHOR_EMAIL",
    "GIT_AUTHOR_DATE",
    "GIT_COMMITTER_NAME",
    "GIT_COMMITTER_EMAIL",
    "GIT_COMMITTER_DATE",
    "GIT_EDITOR",
    "GIT_SEQUENCE_EDITOR",
)


@pytest.fixture(autouse=True)
def git_env(tmp_path_factory, monkeypatch) -> Path:
    """An isolated global git config for the test."""
    cfg = tmp_path_factory.mktemp("gitconfig") / "config"
    cfg.write_text(
        "[user]\n\tname = Test Annotator\n\temail = test@example.com\n"
        "[init]\n\tdefaultBranch = main\n"
        "[commit]\n\tgpgsign = false\n"
        "[tag]\n\tgpgsign = false\n"
        "[core]\n\tautocrlf = false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    for var in _GIT_VARS:
        monkeypatch.delenv(var, raising=False)
    return cfg


def git(cwd: Path, *args: str) -> str:
    """Run git directly (test setup), returning stdout; fails the test on error."""
    res = subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, f"git {' '.join(args)}: {res.stderr}"
    return res.stdout


@pytest.fixture
def bare_remote(tmp_path: Path) -> Path:
    """An empty bare repository on `main`: the shared remote."""
    remote = tmp_path / "remote.git"
    subprocess.run(
        ["git", "init", "--bare", "--initial-branch=main", str(remote)],
        capture_output=True,
        check=True,
    )
    return remote


CloneFactory = Callable[..., GitRepo]


@pytest.fixture
def clone() -> CloneFactory:
    """clone(remote, dest, name="Alice", email="alice@lab.org") → GitRepo."""

    def _clone(
        remote: Path, dest: Path, *, name: str | None = None, email: str | None = None
    ) -> GitRepo:
        subprocess.run(
            ["git", "clone", "--quiet", str(remote), str(dest)],
            capture_output=True,
            check=True,
        )
        if name:
            git(dest, "config", "user.name", name)
        if email:
            git(dest, "config", "user.email", email)
        return GitRepo(dest)

    return _clone


def write(repo: GitRepo, rel: str, text: str) -> Path:
    path = repo.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def commit_all(repo: GitRepo, message: str) -> str:
    """Stage everything and commit (test setup)."""
    git(repo.root, "add", "-A")
    git(repo.root, "commit", "-q", "-m", message)
    return git(repo.root, "rev-parse", "HEAD").strip()

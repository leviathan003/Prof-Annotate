"""
profannotate/core/git/repo.py
A thin wrapper around the `git` command line (plan 3.2), replacing GitPython.

Why the CLI: it picks up the annotator's own credential helpers, ssh-agent and
config, and its porcelain output is a stable interface. Every call runs
`git -C <root>` in a subprocess with a timeout; nothing here touches the GUI,
so callers run it through ui.workers.

Conventions:

- Paths in the API are repo-relative POSIX strings ("labels/train/x.txt").
  Methods also accept absolute paths and convert them with `rel()`; a
  relative path is taken as already repo-relative.
- The environment pins what parsing relies on: LC_ALL=C (English messages),
  core.quotepath=off (non-ASCII names come back as they are),
  GIT_TERMINAL_PROMPT=0 (a missing credential fails instead of waiting on a
  terminal the GUI doesn't have), and on Windows no console window flashes up.
- "Mine" and "theirs" follow the annotator's point of view. During a rebase
  git swaps them (`--ours` is the upstream being rebased onto, `--theirs` the
  local commit being replayed); `take_mine` / `take_theirs` and the matching
  `*_text` readers hide that.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

LOCAL_TIMEOUT = 30  # seconds: status, log, show, add, commit …
NETWORK_TIMEOUT = 300  # fetch / pull / push over a slow link

_FIELD = "\x1f"
_RECORD = "\x1e"
_LOG_FORMAT = f"--format=%H{_FIELD}%h{_FIELD}%an{_FIELD}%ae{_FIELD}%aI{_FIELD}%s{_RECORD}"

# Rebase step that ends up changing nothing (the conflict was resolved to the
# upstream's version): `rebase --continue` refuses, `rebase --skip` moves on.
_EMPTY_STEP_HINTS = ("No changes - did you forget", "nothing to commit", "nothing added to commit")
_NO_REMOTE_REF_HINTS = ("couldn't find remote ref", "no such ref was fetched")


class GitError(RuntimeError):
    """A git command failed (non-zero exit, timeout, or git missing).
    `args[0]` is a message fit for the annotator."""

    def __init__(
        self, message: str, *, returncode: int | None = None, stderr: str = "", cmd=()
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr
        self.cmd = tuple(cmd)


def git_available() -> bool:
    """True when a `git` executable is on PATH (looked up on every call, so a
    test or a fresh install is seen at once)."""
    return shutil.which("git") is not None


def git_version() -> str | None:
    """`git --version`'s version number ("2.56.0"), None when git is missing."""
    if not git_available():
        return None
    try:
        res = subprocess.run(
            ["git", "--version"],
            capture_output=True,
            text=True,
            timeout=LOCAL_TIMEOUT,
            env=_env(),
            **_no_window(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    words = res.stdout.split()
    return words[2] if res.returncode == 0 and len(words) >= 3 else None


def _env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "LC_ALL": "C",
            "LANGUAGE": "C",
            "GIT_OPTIONAL_LOCKS": "0",
        }
    )
    if extra:
        env.update(extra)
    return env


def _no_window() -> dict:
    """subprocess kwargs that keep the windowed Windows exe from flashing a
    console for every git call."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


@dataclass(frozen=True, slots=True)
class Commit:
    hash: str
    short: str
    author: str
    email: str
    date: str  # ISO 8601, author date
    subject: str


@dataclass(frozen=True, slots=True)
class StatusEntry:
    path: str  # repo-relative posix; for a rename, the new path
    xy: str  # porcelain XY code: ".M", "A.", "??", "UU", …
    kind: str  # "changed" | "untracked" | "conflict"


@dataclass
class RepoStatus:
    branch: str | None  # None when HEAD is detached (e.g. mid-rebase)
    upstream: str | None
    ahead: int = 0
    behind: int = 0
    entries: list[StatusEntry] = field(default_factory=list)
    rebase_in_progress: bool = False
    merge_in_progress: bool = False

    def _paths(self, kind: str) -> list[str]:
        return [e.path for e in self.entries if e.kind == kind]

    @property
    def changed(self) -> list[str]:
        return self._paths("changed")

    @property
    def untracked(self) -> list[str]:
        return self._paths("untracked")

    @property
    def conflicted(self) -> list[str]:
        return self._paths("conflict")


@dataclass
class PullResult:
    ok: bool
    conflicts: list[str] = field(default_factory=list)
    message: str = ""
    up_to_date: bool = False


def _parse_status(out: str) -> RepoStatus:
    """Parse `git status --porcelain=v2 --branch -z`."""
    st = RepoStatus(branch=None, upstream=None)
    records = out.split("\0")
    i = 0
    while i < len(records):
        rec = records[i]
        i += 1
        if not rec:
            continue
        if rec.startswith("# "):
            key, _, value = rec[2:].partition(" ")
            if key == "branch.head":
                st.branch = None if value == "(detached)" else value
            elif key == "branch.upstream":
                st.upstream = value
            elif key == "branch.ab":
                parts = value.split()
                if len(parts) == 2:
                    st.ahead = abs(int(parts[0]))
                    st.behind = abs(int(parts[1]))
            continue
        kind = rec[0]
        if kind == "1":
            # 1 XY sub mH mI mW hH hI path
            parts = rec.split(" ", 8)
            st.entries.append(StatusEntry(parts[8], parts[1], "changed"))
        elif kind == "2":
            # 2 XY sub mH mI mW hH hI Xscore path, then the original path as
            # the next NUL-separated record
            parts = rec.split(" ", 9)
            st.entries.append(StatusEntry(parts[9], parts[1], "changed"))
            i += 1  # skip origPath
        elif kind == "u":
            # u XY sub m1 m2 m3 mW h1 h2 h3 path
            parts = rec.split(" ", 10)
            st.entries.append(StatusEntry(parts[10], parts[1], "conflict"))
        elif kind == "?":
            st.entries.append(StatusEntry(rec[2:], "??", "untracked"))
        # "!" (ignored) is never requested
    return st


def _parse_log(out: str) -> list[Commit]:
    commits: list[Commit] = []
    for rec in out.split(_RECORD):
        rec = rec.strip("\n")
        if not rec:
            continue
        parts = rec.split(_FIELD)
        if len(parts) != 6:
            continue
        commits.append(Commit(*parts))
    return commits


class GitRepo:
    """One git working tree, addressed by its top-level folder."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        # (name, email) used for every commit git makes on our behalf: a
        # rebase replaying local commits and a merge commit need a committer
        # too, and the annotator may have no git identity configured at all.
        self.identity: tuple[str, str] | None = None

    def __repr__(self) -> str:
        return f"GitRepo({str(self.root)!r})"

    # ── Finding / creating ────────────────────────────────────────────────────

    @classmethod
    def discover(cls, path: str | Path) -> GitRepo | None:
        """The repository containing `path` (a file or folder), or None when
        git is missing or `path` is not inside a working tree."""
        if not git_available():
            return None
        p = Path(path)
        start = p if p.is_dir() else p.parent
        if not start.is_dir():
            return None
        try:
            res = subprocess.run(
                ["git", "-C", str(start), "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=LOCAL_TIMEOUT,
                env=_env(),
                **_no_window(),
            )
        except (OSError, subprocess.SubprocessError):
            return None
        top = res.stdout.strip()
        if res.returncode != 0 or not top:
            return None
        return cls(top)

    @classmethod
    def init(cls, path: str | Path, initial_branch: str = "main") -> GitRepo:
        """`git init` at `path` (created if needed) on `initial_branch`."""
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        repo = cls(target)
        res = repo.run("init", f"--initial-branch={initial_branch}", check=False)
        if res.returncode != 0:
            # git < 2.28 has no --initial-branch
            repo.run("init")
            repo.run("symbolic-ref", "HEAD", f"refs/heads/{initial_branch}")
        return repo

    # ── Running git ───────────────────────────────────────────────────────────

    def run(
        self,
        *args: str,
        timeout: float = LOCAL_TIMEOUT,
        check: bool = True,
        env: dict[str, str] | None = None,
        input: str | None = None,  # noqa: A002 - mirrors subprocess.run
    ) -> subprocess.CompletedProcess[str]:
        """Run `git <args>` in this repository. With `check`, a non-zero exit
        raises GitError; a timeout or a missing git always does."""
        cmd = ["git", "-c", "core.quotepath=off"]
        if self.identity is not None:
            name, email = self.identity
            cmd += ["-c", f"user.name={name}", "-c", f"user.email={email}"]
            env = {"GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email, **(env or {})}
        cmd += ["-C", str(self.root), *args]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=_env(env),
                input=input,
                **_no_window(),
            )
        except subprocess.TimeoutExpired as exc:
            raise GitError(
                f"git {' '.join(args[:2])} took longer than {timeout:g} s and was stopped.",
                cmd=cmd,
            ) from exc
        except OSError as exc:
            raise GitError(f"Could not run git: {exc}", cmd=cmd) from exc
        if check and res.returncode != 0:
            detail = (res.stderr or res.stdout).strip()
            raise GitError(
                f"git {' '.join(args[:2])} failed: {detail}" if detail else
                f"git {' '.join(args[:2])} failed (exit {res.returncode}).",
                returncode=res.returncode,
                stderr=res.stderr,
                cmd=cmd,
            )
        return res

    def rel(self, path: str | Path) -> str:
        """`path` relative to the repository, as a POSIX string. An absolute
        path is made relative to the root (also through symlinked parents); a
        relative one is taken as already repo-relative."""
        p = Path(path)
        if not p.is_absolute():
            return PurePosixPath(*p.parts).as_posix() if p.parts else ""
        for candidate in (p, Path(os.path.realpath(p.parent)) / p.name):
            try:
                return candidate.relative_to(self.root).as_posix()
            except ValueError:
                continue
        raise GitError(f"{path} is not inside the repository {self.root}")

    # ── Reading ───────────────────────────────────────────────────────────────

    def _git_paths(self, *names: str) -> list[Path]:
        args: list[str] = ["rev-parse"]
        for n in names:
            args += ["--git-path", n]
        out = self.run(*args).stdout.splitlines()
        return [p if p.is_absolute() else self.root / p for p in map(Path, out)]

    def rebase_in_progress(self) -> bool:
        merge_dir, apply_dir = self._git_paths("rebase-merge", "rebase-apply")
        return merge_dir.exists() or apply_dir.exists()

    def merge_in_progress(self) -> bool:
        (merge_head,) = self._git_paths("MERGE_HEAD")
        return merge_head.exists()

    def status(self) -> RepoStatus:
        out = self.run(
            "status", "--porcelain=v2", "--branch", "-z", "--untracked-files=all"
        ).stdout
        st = _parse_status(out)
        merge_dir, apply_dir, merge_head = self._git_paths(
            "rebase-merge", "rebase-apply", "MERGE_HEAD"
        )
        st.rebase_in_progress = merge_dir.exists() or apply_dir.exists()
        st.merge_in_progress = merge_head.exists()
        return st

    def head(self) -> str | None:
        """HEAD's commit hash, None on a branch with no commits yet."""
        res = self.run("rev-parse", "--verify", "-q", "HEAD", check=False)
        out = res.stdout.strip()
        return out if res.returncode == 0 and out else None

    def log(self, path: str | Path | None = None, n: int = 50) -> list[Commit]:
        """The last `n` commits (touching `path`, when given), newest first."""
        args = ["log", f"-n{int(n)}", _LOG_FORMAT]
        if path is not None:
            args += ["--", self.rel(path)]
        res = self.run(*args, check=False)
        if res.returncode != 0:
            if self.head() is None:
                return []  # no commits yet
            raise GitError(
                f"git log failed: {res.stderr.strip()}",
                returncode=res.returncode,
                stderr=res.stderr,
            )
        return _parse_log(res.stdout)

    def last_commit(self, path: str | Path) -> Commit | None:
        commits = self.log(path, 1)
        return commits[0] if commits else None

    def show(self, rev: str, path: str | Path) -> str | None:
        """The text of `path` at `rev`, None when it doesn't exist there."""
        res = self.run("show", f"{rev}:{self.rel(path)}", check=False)
        return res.stdout if res.returncode == 0 else None

    def show_stage(self, stage: int, path: str | Path) -> str | None:
        """A conflicted file's version in index stage 1 (base), 2 or 3."""
        res = self.run("show", f":{int(stage)}:{self.rel(path)}", check=False)
        return res.stdout if res.returncode == 0 else None

    def remotes(self) -> list[str]:
        return self.run("remote").stdout.split()

    def has_upstream(self) -> bool:
        res = self.run(
            "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", check=False
        )
        return res.returncode == 0

    def conflicts(self) -> list[str]:
        out = self.run("diff", "--name-only", "--diff-filter=U", "-z").stdout
        return sorted({p for p in out.split("\0") if p})

    def added_lines(self, path: str | Path) -> list[str]:
        """Lines added to `path` since HEAD (staged and unstaged). A file
        that isn't in HEAD yet: all of its lines."""
        rel = self.rel(path)
        in_head = self.run("cat-file", "-e", f"HEAD:{rel}", check=False).returncode == 0
        if not in_head:
            try:
                text = (self.root / rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                return []
            return text.splitlines()
        out = self.run(
            "diff", "HEAD", "--no-color", "--no-ext-diff", "--no-textconv", "-U0", "--", rel
        ).stdout
        return [
            line[1:]
            for line in out.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]

    # ── Writing ───────────────────────────────────────────────────────────────

    def add(self, paths: Iterable[str | Path]) -> None:
        """Stage `paths`, deletions included. The pathspecs go through stdin,
        so thousands of label files don't overflow the command line."""
        rels = [self.rel(p) for p in paths]
        if not rels:
            return
        self.run(
            "add",
            "-A",
            "--pathspec-from-file=-",
            "--pathspec-file-nul",
            input="\0".join(rels),
        )

    def commit(
        self,
        message: str,
        *,
        paths: Iterable[str | Path] | None = None,
        author: tuple[str, str] | None = None,
    ) -> str | None:
        """Stage `paths` (if given) and commit everything staged. `author`
        (name, email) becomes both author and committer, so a machine with no
        git identity can still commit. Returns the new HEAD, or None when
        there was nothing to commit."""
        if paths is not None:
            self.add(paths)
        staged = self.run("diff", "--cached", "--quiet", check=False)
        if staged.returncode == 0:
            return None
        env: dict[str, str] = {}
        cfg: list[str] = []
        if author is not None:
            name, email = author
            env = {
                "GIT_AUTHOR_NAME": name,
                "GIT_AUTHOR_EMAIL": email,
                "GIT_COMMITTER_NAME": name,
                "GIT_COMMITTER_EMAIL": email,
            }
            cfg = ["-c", f"user.name={name}", "-c", f"user.email={email}"]
        self.run(*cfg, "commit", "--file=-", input=message, env=env)
        return self.head()

    def fetch(self) -> None:
        self.run("fetch", timeout=NETWORK_TIMEOUT)

    def _current_branch(self) -> str | None:
        res = self.run("symbolic-ref", "--quiet", "--short", "HEAD", check=False)
        return res.stdout.strip() if res.returncode == 0 else None

    def _pull_args(self) -> list[str] | None:
        """The remote/branch arguments for a pull: none with an upstream,
        `origin <branch>` without one; None when there is no remote."""
        if self.has_upstream():
            return []
        remotes = self.remotes()
        if not remotes:
            return None
        remote = "origin" if "origin" in remotes else remotes[0]
        branch = self._current_branch()
        return [remote, branch] if branch else [remote]

    def pull_rebase(self) -> PullResult:
        """Bring in the remote's commits, replaying local ones on top.

        Conflicts stop the rebase and are returned for the annotator to
        resolve (`take_mine` / `take_theirs`, then `continue_operation`). A
        rebase that fails for another reason is aborted and the pull retried
        as a merge."""
        target = self._pull_args()
        if target is None:
            return PullResult(ok=True, up_to_date=True, message="no remote")
        before = self.head()
        res = self.run(
            "pull", "--rebase", "--no-edit", *target, timeout=NETWORK_TIMEOUT, check=False
        )
        if res.returncode == 0:
            return PullResult(ok=True, up_to_date=self.head() == before, message=res.stdout.strip())
        detail = (res.stderr or res.stdout).strip()
        if any(h in detail for h in _NO_REMOTE_REF_HINTS):
            return PullResult(ok=True, up_to_date=True, message="nothing on the remote yet")
        if self.rebase_in_progress():
            conflicts = self.conflicts()
            if conflicts:
                return PullResult(ok=False, conflicts=conflicts, message=detail)
            self.run("rebase", "--abort", check=False)
        # Merge fallback: e.g. a rebase git refused to start.
        res = self.run(
            "pull", "--no-rebase", "--no-edit", "--ff", *target,
            timeout=NETWORK_TIMEOUT, check=False,
        )
        if res.returncode == 0:
            return PullResult(ok=True, up_to_date=self.head() == before, message=res.stdout.strip())
        detail = (res.stderr or res.stdout).strip()
        if self.merge_in_progress():
            conflicts = self.conflicts()
            if conflicts:
                return PullResult(ok=False, conflicts=conflicts, message=detail)
        raise GitError(f"git pull failed: {detail}", returncode=res.returncode, stderr=res.stderr)

    def push(self) -> None:
        """Push the current branch; the first push sets its upstream."""
        if self.has_upstream():
            self.run("push", timeout=NETWORK_TIMEOUT)
            return
        remotes = self.remotes()
        if not remotes:
            raise GitError("This repository has no remote to push to.")
        remote = "origin" if "origin" in remotes else remotes[0]
        self.run("push", "-u", remote, "HEAD", timeout=NETWORK_TIMEOUT)

    # ── Conflicts ─────────────────────────────────────────────────────────────

    def _mine_stage(self) -> int:
        # Rebase: stage 2 ("ours") is the upstream, stage 3 the local commit
        # being replayed. Merge: stage 2 is the local branch.
        return 3 if self.rebase_in_progress() else 2

    def mine_text(self, path: str | Path) -> str | None:
        return self.show_stage(self._mine_stage(), path)

    def theirs_text(self, path: str | Path) -> str | None:
        return self.show_stage(5 - self._mine_stage(), path)

    def _take(self, path: str | Path, mine: bool) -> None:
        rel = self.rel(path)
        stage = self._mine_stage() if mine else 5 - self._mine_stage()
        side = "--ours" if stage == 2 else "--theirs"
        if self.show_stage(stage, rel) is None:
            # That side deleted the file (modify/delete conflict).
            self.run("rm", "--quiet", "--", rel)
            return
        self.run("checkout", side, "--", rel)
        self.run("add", "--", rel)

    def take_mine(self, path: str | Path) -> None:
        """Resolve `path` with the local version and stage it."""
        self._take(path, mine=True)

    def take_theirs(self, path: str | Path) -> None:
        """Resolve `path` with the remote version and stage it."""
        self._take(path, mine=False)

    def mark_resolved(self, path: str | Path) -> None:
        """The working-tree file is the resolution: stage it."""
        self.add([path])

    def continue_operation(self) -> PullResult:
        """Carry on with the rebase or merge once its conflicts are resolved.
        A later rebase step may conflict again: those are returned."""
        editor = {"GIT_EDITOR": "true"}
        if self.rebase_in_progress():
            res = self.run(
                "-c", "core.editor=true", "rebase", "--continue", env=editor, check=False
            )
            # A step resolved to exactly the upstream's content is empty.
            while res.returncode != 0 and self.rebase_in_progress() and not self.conflicts():
                detail = res.stdout + res.stderr
                if not any(h in detail for h in _EMPTY_STEP_HINTS):
                    break
                res = self.run("rebase", "--skip", env=editor, check=False)
            if self.rebase_in_progress():
                conflicts = self.conflicts()
                if conflicts:
                    return PullResult(ok=False, conflicts=conflicts, message=res.stderr.strip())
                raise GitError(
                    f"git rebase --continue failed: {(res.stderr or res.stdout).strip()}",
                    returncode=res.returncode,
                    stderr=res.stderr,
                )
            return PullResult(ok=True, message=res.stdout.strip())
        if self.merge_in_progress():
            conflicts = self.conflicts()
            if conflicts:
                return PullResult(ok=False, conflicts=conflicts, message="unresolved conflicts")
            res = self.run("commit", "--no-edit", env=editor, check=False)
            if res.returncode != 0 and self.merge_in_progress():
                raise GitError(
                    f"git commit failed: {(res.stderr or res.stdout).strip()}",
                    returncode=res.returncode,
                    stderr=res.stderr,
                )
            return PullResult(ok=True, message=res.stdout.strip())
        return PullResult(ok=True, message="nothing to continue")

    def abort_operation(self) -> None:
        """Abandon a rebase or merge in progress, back to before the pull."""
        if self.rebase_in_progress():
            self.run("rebase", "--abort")
        elif self.merge_in_progress():
            self.run("merge", "--abort")

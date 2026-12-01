"""
profannotate/core/git/reader.py
The last commit that touched a label file, for the status bar. Built on the
git CLI wrapper (core/git/repo.py); every failure reads as "no commit".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from profannotate.core.git.repo import GitError, GitRepo

logger = logging.getLogger(__name__)


@dataclass
class AnnotationCommit:
    author: str
    email: str
    timestamp: str  # ISO 8601
    commit_hash: str  # first 8 hex digits
    message: str


def is_git_repo(path: str | Path) -> bool:
    return GitRepo.discover(path) is not None


def get_last_annotation_commit(
    label_path: str | Path,
    repo_root: Optional[str | Path] = None,
) -> Optional[AnnotationCommit]:
    try:
        repo = GitRepo(repo_root) if repo_root else GitRepo.discover(Path(label_path).parent)
        if repo is None:
            return None
        c = repo.last_commit(Path(label_path))
    except GitError as exc:
        logger.debug("Git read failed for %s: %s", label_path, exc)
        return None
    if c is None:
        return None
    return AnnotationCommit(
        author=c.author or "Unknown",
        email=c.email,
        timestamp=c.date,
        commit_hash=c.hash[:8],
        message=c.subject.strip()[:80],
    )


def find_repo_root(path: str | Path) -> Optional[Path]:
    repo = GitRepo.discover(path)
    return repo.root if repo is not None else None

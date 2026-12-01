"""
profannotate/core/collab/scope.py
What a sync commits from a shared dataset: its labels, the progress logs and
project files under .profannotate/ (not .profannotate/local/), data.yaml and
the git config files. Never images, never data.local.yaml, never anything
else that happens to sit in the dataset or the repository around it.
"""

from __future__ import annotations

from profannotate.core.git.repo import RepoStatus

_FILES = ("data.yaml", ".gitignore", ".gitattributes")
_DIRS = ("labels/", ".profannotate/")
_LOCAL_DIR = ".profannotate/local/"


def dataset_paths(status: RepoStatus, prefix: str = "") -> list[str]:
    """Changed (or new, or deleted) files of the dataset, repo-relative.
    `prefix` is the dataset root relative to the repository: "" when the
    dataset is the repository, else "sub/dir/". Conflicted files are left
    out: they are settled first."""
    out = []
    for e in status.entries:
        if e.kind == "conflict" or not e.path.startswith(prefix):
            continue
        rel = e.path[len(prefix) :]
        if rel.startswith(_LOCAL_DIR):
            continue
        if rel in _FILES or rel.startswith(_DIRS):
            out.append(e.path)
    return out


def is_label_path(path: str, prefix: str = "") -> bool:
    """A repo-relative path is one of the dataset's YOLO label files."""
    return path.startswith(prefix + "labels/") and path.endswith(".txt")

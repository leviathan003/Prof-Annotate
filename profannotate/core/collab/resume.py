"""
profannotate/core/collab/resume.py
Where an annotator left off in a dataset, on this machine: the last image,
the explorer filter and the like. Kept in the user state directory, keyed by
dataset root and annotator, so it is never committed and two annotators
sharing one machine don't resume each other's place.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from profannotate.utils.fs import atomic_write_text
from profannotate.utils.paths import user_state_dir

logger = logging.getLogger(__name__)


def resume_path(root: str | Path, annotator: str) -> Path:
    key = f"{Path(root).resolve()}\0{annotator}".encode()
    return user_state_dir() / "resume" / f"{hashlib.sha256(key).hexdigest()[:16]}.json"


def load_resume(root: str | Path, annotator: str) -> dict:
    """The saved state, {} when there is none or it can't be read."""
    try:
        data = json.loads(resume_path(root, annotator).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_resume(root: str | Path, annotator: str, data: dict) -> bool:
    """Write the state; False (logged, never raised) when that fails."""
    try:
        atomic_write_text(
            resume_path(root, annotator),
            json.dumps(data, ensure_ascii=False, separators=(",", ":")),
            mkdir=True,
        )
        return True
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("Could not save the resume point: %s", exc)
        return False

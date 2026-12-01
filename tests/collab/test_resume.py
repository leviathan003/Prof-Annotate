"""Per-machine resume point (plan 3.4)."""

from __future__ import annotations

from pathlib import Path

from profannotate.core.collab.resume import load_resume, resume_path, save_resume
from profannotate.utils.paths import user_state_dir


def test_roundtrip_per_dataset_and_annotator(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    assert load_resume(a, "alice") == {}
    assert save_resume(a, "alice", {"image": "train/x.jpg", "filter": {"text": "x"}})
    assert load_resume(a, "alice") == {"image": "train/x.jpg", "filter": {"text": "x"}}
    assert load_resume(a, "bob") == {}
    assert load_resume(b, "alice") == {}
    path = resume_path(a, "alice")
    assert path.parent == user_state_dir() / "resume"
    assert resume_path(a, "alice") == resume_path(tmp_path / "x" / ".." / "a", "alice")


def test_broken_file_reads_empty(tmp_path: Path) -> None:
    path = resume_path(tmp_path, "alice")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{broken")
    assert load_resume(tmp_path, "alice") == {}
    path.write_text("[1, 2]")
    assert load_resume(tmp_path, "alice") == {}


def test_save_never_raises(tmp_path: Path, monkeypatch) -> None:
    from profannotate.core.collab import resume

    def _fail(*_a, **_k):
        raise OSError("read-only")

    monkeypatch.setattr(resume, "atomic_write_text", _fail)
    assert save_resume(tmp_path, "alice", {"image": "a"}) is False
    assert save_resume(tmp_path, "alice", {"bad": object()}) is False

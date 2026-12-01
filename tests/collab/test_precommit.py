"""Pre-commit label checks (plan 3.3): a label the app or a training run
can't read never reaches the shared history."""

from __future__ import annotations

from pathlib import Path

import pytest

from profannotate.core.annotation.parser import _line_accepts, line_accepts
from profannotate.core.collab.precommit import check_label_files, check_label_text

BBOX = "0 0.5 0.5 0.2 0.3"
POSE2 = "0 0.5 0.5 0.2 0.3 0.4 0.4 2 0.6 0.6 1"
COMBINED2 = POSE2 + " 0.4 0.4 0.6 0.4 0.6 0.6"
SEG = "1 0.5 0.5 0.2 0.2 0.4 0.4 0.6 0.4 0.6 0.6"


def test_line_accepts_is_public_with_alias() -> None:
    assert line_accepts(4, 17) and _line_accepts is line_accepts


@pytest.mark.parametrize("text", ["", BBOX, POSE2, COMBINED2, f"{BBOX}\n\n{POSE2}\n"])
def test_valid_labels_pass(text: str) -> None:
    assert check_label_text(text, 2) == []


def test_segmentation_lines_pass_without_keypoints() -> None:
    assert check_label_text(SEG, 0) == []


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("<<<<<<< HEAD\n" + BBOX + "\n=======\n" + BBOX + "\n>>>>>>> abc\n", "conflict marker"),
        ("x 0.5 0.5 0.2 0.2", "class id"),
        ("-1 0.5 0.5 0.2 0.2", "negative class id"),
        ("0 0.5 nan? 0.2 0.2", "not a number"),
        ("0 0.5 0.5 0.2", "3 values"),
        ("0 0.5 0.5 0.2 0.2 0.1 0.1 2", "7 values"),
        ("0 1.5 0.5 0.2 0.2", "outside 0..1"),
        ("0 0.5 0.5 0.2 0.3 0.4 -0.5 2 0.6 0.6 1", "outside 0..1"),
    ],
)
def test_problems_are_reported_with_line_numbers(text: str, fragment: str) -> None:
    problems = check_label_text(text, 2)
    assert problems and problems[0].startswith("line ")
    assert any(fragment in p for p in problems), problems


def test_visibility_flags_are_not_coordinates() -> None:
    # v = 2 is outside 0..1 but it is a visibility flag, not a coordinate.
    assert check_label_text(POSE2, 2) == []


def test_conflict_reports_each_marker() -> None:
    text = "<<<<<<< HEAD\n" + BBOX + "\n=======\n" + BBOX + "\n>>>>>>> abc\n"
    lines = [p.split(":")[0] for p in check_label_text(text, 0)]
    assert lines == ["line 1", "line 3", "line 5"]


def test_check_label_files(tmp_path: Path) -> None:
    good = tmp_path / "good.txt"
    good.write_text(BBOX + "\n")
    bad = tmp_path / "bad.txt"
    bad.write_text("0 0.5 0.5\n")
    binary = tmp_path / "bin.txt"
    binary.write_bytes(b"\xff\xfe\x00")
    result = check_label_files([good, bad, binary, tmp_path / "deleted.txt"], 0)
    assert set(result) == {str(bad), str(binary)}
    assert "UTF-8" in result[str(binary)][0]

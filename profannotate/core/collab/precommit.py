"""
profannotate/core/collab/precommit.py
Checks run on every changed label before a commit: a label that the app (or
a training run) can't read must not reach the shared history. Each problem
is reported as "line N: …" so the annotator can find it.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from profannotate.core.annotation.parser import line_accepts

CONFLICT_MARKERS = ("<<<<<<< ", "=======", ">>>>>>> ")
_LO, _HI = -0.01, 1.01  # normalised coordinates, with a little slack for rounding


def check_label_text(text: str, num_keypoints: int) -> list[str]:
    """Problems in one label file's text (empty list: it is fine)."""
    problems: list[str] = []
    k3 = 3 * num_keypoints
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if raw.startswith(CONFLICT_MARKERS) or line == "=======":
            problems.append(f"line {lineno}: unresolved merge conflict marker")
            continue
        parts = line.split()
        try:
            class_id = int(parts[0])
        except ValueError:
            problems.append(f"line {lineno}: class id {parts[0]!r} is not a whole number")
            continue
        if class_id < 0:
            problems.append(f"line {lineno}: negative class id {class_id}")
            continue
        try:
            vals = [float(p) for p in parts[1:]]
        except ValueError:
            problems.append(f"line {lineno}: a value is not a number")
            continue
        n = len(vals)
        if not line_accepts(n, num_keypoints):
            problems.append(
                f"line {lineno}: {n} values after the class id; no label layout with "
                f"{num_keypoints} keypoints has that many"
            )
            continue
        coords = _coordinates(vals, n, k3)
        bad = next((v for v in coords if not (_LO <= v <= _HI)), None)
        if bad is not None:
            problems.append(f"line {lineno}: coordinate {bad:g} is outside 0..1")
    return problems


def _coordinates(vals: list[float], n: int, k3: int) -> list[float]:
    """The values of a line that are normalised coordinates (keypoint
    visibility flags excluded), following the parser's layout order."""
    if n == 4:
        return vals
    if n == 4 + k3 or (n > 4 + k3 and (n - 4 - k3) % 2 == 0):
        kpts = vals[4 : 4 + k3]
        xy = [v for i, v in enumerate(kpts) if i % 3 != 2]
        return vals[:4] + xy + vals[4 + k3 :]
    return vals  # bbox + polygon (or a bare polygon)


def check_label_files(paths: Iterable[str | Path], num_keypoints: int) -> dict[str, list[str]]:
    """path → problems, for the files that have any. A deleted file is fine."""
    out: dict[str, list[str]] = {}
    for p in paths:
        path = Path(p)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        except UnicodeDecodeError:
            out[str(p)] = ["the file is not UTF-8 text"]
            continue
        except OSError as exc:
            out[str(p)] = [f"could not be read: {exc}"]
            continue
        problems = check_label_text(text, num_keypoints)
        if problems:
            out[str(p)] = problems
    return out

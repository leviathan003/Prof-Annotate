"""Signal payload regressions.

PySide6 maps `Signal(dict)` to QVariantMap, which only holds str keys. A dict
with int or Path keys printed "_pythonToCppCopy: Cannot copy-convert (dict)"
and the slot received `{}`: the class distribution never showed, and undo
after a bulk keypoint removal restored nothing.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import profannotate

pytestmark = pytest.mark.gui

PKG = Path(profannotate.__file__).parent


def _dict_signals() -> list[str]:
    hits = []
    for py in PKG.rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "Signal"
                and any(isinstance(a, ast.Name) and a.id == "dict" for a in node.args)
            ):
                hits.append(f"{py.relative_to(PKG)}:{node.lineno}")
    return hits


def test_no_signal_dict_declarations() -> None:
    assert _dict_signals() == [], "use Signal(object) to pass a dict unchanged"


def test_class_counts_reach_the_stats_panel(qapp, make_dataset) -> None:
    from profannotate.core.dataset.loader import load_dataset
    from profannotate.ui.widgets.stats_panel import _ClassScanWorker

    root = make_dataset(
        train=2,
        labels={
            "train/img_000": "0 .5 .5 .1 .1\n2 .5 .5 .1 .1\n",
            "train/img_001": "0 .5 .5 .1 .1\n",
        },
    )
    entries = load_dataset(root).entries
    worker = _ClassScanWorker(entries)
    got: list = []
    worker.batch_ready.connect(got.append)
    worker.run()
    assert got == [[(entries[0], ((0, 1), (2, 1))), (entries[1], ((0, 1),))]]


def test_bulk_kpt_edit_undo_payload_survives(qapp, make_dataset) -> None:
    from profannotate.ui.dialogs.kpt_bulk_edit_dialog import _BulkKptWorker

    line = "0 .5 .5 .4 .4 .4 .4 2 .5 .5 2 .6 .6 1\n"
    root = make_dataset(
        train=1,
        labels={"train/img_000": line},
        yaml={"nc": 1, "names": ["p"], "kpt_shape": [3, 3], "keypoint_names": ["a", "b", "c"]},
    )
    lbl = root / "labels" / "train" / "img_000.txt"
    worker = _BulkKptWorker(root, {1}, ["a", "b", "c"])
    got: list = []
    worker.finished.connect(got.append)
    worker.failed.connect(lambda e: pytest.fail(e))
    worker.run()
    (originals,) = got
    assert originals[lbl] == line, "pre-edit label kept for undo"
    assert root / "data.yaml" in originals
    assert lbl.read_text(encoding="utf-8") != line

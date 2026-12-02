"""Signal payload regressions.

PySide6 maps `Signal(dict)` to QVariantMap, which only holds str keys. A dict
with int or Path keys printed "_pythonToCppCopy: Cannot copy-convert (dict)"
and the slot received `{}`: the class distribution never showed, and undo
after a bulk keypoint removal restored nothing.
"""

from __future__ import annotations

import ast
import time
from pathlib import Path

import pytest
from PySide6.QtCore import Qt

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


def test_class_batches_survive_the_loader_signal(qapp, make_dataset) -> None:
    """The loader sends the histograms the index cache lacked as a list of
    (entry, histogram) through Signal(int, object)."""
    from profannotate.ui.controllers.index_loader import DatasetIndexLoader as _DatasetIndexLoader

    root = make_dataset(
        train=3,
        labels={
            "train/img_000": "0 .5 .5 .1 .1\n2 .5 .5 .1 .1\n",
            "train/img_001": "0 .5 .5 .1 .1\n",
        },
    )
    worker = _DatasetIndexLoader(root, gen=7)
    chunks: list = []
    got: list = []
    worker.chunk_ready.connect(lambda gen, chunk: chunks.extend(chunk))
    worker.classes_ready.connect(lambda gen, batch: got.append((gen, batch)))
    worker.run()
    assert got == [(7, [(chunks[0], ((0, 1), (2, 1))), (chunks[1], ((0, 1),))])]
    assert chunks[2].classes == (), "an unlabelled image is never read"


def test_bulk_kpt_edit_undo_payload_survives(qapp, make_dataset) -> None:
    from profannotate.ui.dialogs.kpt_bulk_edit_dialog import _BulkKptWorker

    line = "0 .5 .5 .4 .4 .4 .4 2 .5 .5 2 .6 .6 1\n"
    root = make_dataset(
        train=1,
        labels={"train/img_000": line},
        yaml={"nc": 1, "names": ["p"], "kpt_shape": [3, 3], "keypoint_names": ["a", "b", "c"]},
    )
    lbl = root / "labels" / "train" / "img_000.txt"
    # The file as written: make_dataset writes in text mode, so CRLF on Windows.
    before = lbl.read_bytes().decode("utf-8")
    worker = _BulkKptWorker(root, {1}, ["a", "b", "c"])
    got: list = []
    worker.finished.connect(got.append)
    worker.failed.connect(lambda e: pytest.fail(e))
    worker.run()
    (originals,) = got
    assert originals[lbl] == before, "pre-edit label kept byte for byte for undo"
    assert root / "data.yaml" in originals
    assert lbl.read_text(encoding="utf-8") != line


def test_loader_merges_chunks_after_the_first(qapp, make_dataset, monkeypatch) -> None:
    """The first chunk goes at once (first image on screen early); later scan
    steps are merged so the GUI thread takes a few large inserts, not one
    per 2000 entries (each one relaid out the whole tree)."""
    from profannotate.ui.controllers.index_loader import DatasetIndexLoader

    monkeypatch.setattr(DatasetIndexLoader, "chunk_size", 2)
    monkeypatch.setattr(DatasetIndexLoader, "batch_interval", 60.0)
    root = make_dataset(train=9)
    worker = DatasetIndexLoader(root, gen=1)
    sizes: list[int] = []
    worker.chunk_ready.connect(lambda gen, chunk: sizes.append(len(chunk)))
    worker.run()
    assert sizes == [2, 7]


def test_paced_loader_waits_for_the_first_chunk_to_be_taken(qapp, make_dataset, monkeypatch) -> None:
    """With pace_first_chunk() the scan holds after the first chunk until the
    GUI says it has it (the first image renders without GIL contention)."""
    import threading

    from profannotate.ui.controllers.index_loader import DatasetIndexLoader

    monkeypatch.setattr(DatasetIndexLoader, "chunk_size", 2)
    monkeypatch.setattr(DatasetIndexLoader, "batch_interval", 0)
    root = make_dataset(train=6)
    worker = DatasetIndexLoader(root, gen=1)
    worker.pace_first_chunk(timeout=5)
    sizes: list[int] = []
    worker.chunk_ready.connect(lambda gen, chunk: sizes.append(len(chunk)), Qt.ConnectionType.DirectConnection)
    thread = threading.Thread(target=worker.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 2
    while not sizes and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.15)
    assert sizes == [2], "held after the first chunk"
    worker.first_chunk_taken()
    thread.join(5)
    assert sizes == [2, 2, 2]

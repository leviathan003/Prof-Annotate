"""The app on a real dataset (1.2.0 RC): every label of the 19-keypoint
fine-tune set, real photos, the real model.

Skipped unless PROFANNOTATE_REAL_DATASET points at a YOLO dataset root — the
photos are never in the repo or CI. Point it at a working COPY (labels copied,
images may be symlinks): the GUI tests save and share inside it.

    PROFANNOTATE_REAL_DATASET=/path/to/copy pytest tests/realdata -v
"""

from __future__ import annotations

import os
import shutil
import statistics
import time
from pathlib import Path

import pytest

REAL = os.environ.get("PROFANNOTATE_REAL_DATASET", "")
pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(not REAL or not Path(REAL).is_dir(), reason="PROFANNOTATE_REAL_DATASET not set"),
]


@pytest.fixture(scope="module")
def root() -> Path:
    return Path(REAL).resolve()


@pytest.fixture(scope="module")
def k(root) -> int:
    from profannotate.core.dataset.loader import read_dataset_config

    count = read_dataset_config(root).keypoint_count
    assert count, "data.yaml must give kpt_shape"
    return count


def _labels(root: Path) -> list[Path]:
    return sorted((root / "labels").rglob("*.txt"))


def _image_for(root: Path, label: Path) -> Path:
    rel = label.relative_to(root / "labels").with_suffix(".jpg")
    return root / "images" / rel


# ── Every real label survives parse → write → parse ─────────────────────────


def test_every_label_round_trips(root, k) -> None:
    from profannotate.core.annotation.parser import parse_label_file
    from profannotate.core.annotation.writer import _serialize

    labels = _labels(root)
    assert len(labels) > 1000
    people = mismatched = 0
    for lbl in labels:
        ann = parse_label_file(_image_for(root, lbl), lbl, k)
        text = "".join(_serialize(i, k) + "\n" for i in ann.instances)
        lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(ann.instances) == len(lines), lbl
        people += len(lines)
        # Same numbers after a write: the canonical form may only drop
        # trailing zeros, never change a value.
        for orig, new in zip(lines, text.splitlines()):
            a = [float(x) for x in orig.split()]
            b = [float(x) for x in new.split()]
            if len(a) != len(b) or max(abs(x - y) for x, y in zip(a, b)) > 1e-6:
                mismatched += 1
    assert mismatched == 0
    assert people > 10 * len(labels) / 10  # multi-person images are parsed, not skipped


# ── The window on the whole dataset ─────────────────────────────────────────


@pytest.fixture
def opened(main_window, root, qtbot):
    win = main_window
    t0 = time.perf_counter()
    win.dataset.open_dataset(root)
    qtbot.waitUntil(
        lambda: win.canvas.image_path is not None and win.progress.dialog is None,
        timeout=60000,
    )
    win.first_image_s = time.perf_counter() - t0
    qtbot.waitUntil(lambda: not win.dataset.index.classes_pending, timeout=120000)
    return win


def test_open_counts_every_image_and_person(opened, root) -> None:
    index = opened.dataset.index
    images = sum(1 for _ in (root / "images").rglob("*.jpg"))
    assert index.total == images
    lines = sum(
        1 for lbl in _labels(root) for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()
    )
    instances, _imgs = index.class_counts()[0]
    assert instances == lines
    assert opened.first_image_s < 10, f"first image after {opened.first_image_s:.1f} s"
    assert opened.nav_strip.counter.text().endswith(f"/ {index.total:,}")


def test_navigating_real_photos(opened, qtbot) -> None:
    """Step through 150 real photos; each shows its own label, quickly."""
    win = opened
    times = []
    for _ in range(150):
        before = win.canvas.image_path
        t0 = time.perf_counter()
        win.nav.next()
        qtbot.waitUntil(lambda b=before: win.canvas.image_path != b, timeout=5000)
        times.append(time.perf_counter() - t0)
        ann = win.canvas.annotations()
        assert Path(ann.label_path).stem == Path(ann.image_path).stem
    med = statistics.median(times)
    assert med < 0.25, f"median step {med * 1000:.0f} ms"


# ── The real model on real people ───────────────────────────────────────────


def _centred_in(found, labelled) -> bool:
    return abs(found.cx - labelled.cx) < labelled.w / 2 and abs(found.cy - labelled.cy) < labelled.h / 2


def test_auto_annotation_finds_the_labelled_people(root, k) -> None:
    """On real photos with 1–3 labelled people, the model finds a person
    centred on a labelled one on nearly every image. (Not IoU: these labels'
    boxes hug the keypoints, +5 px, while the model boxes the whole person,
    so their overlap is naturally low even when both mark the same person.)"""
    import numpy as np
    from PIL import Image

    from profannotate.core.annotation.parser import parse_label_file
    from profannotate.core.inference.engine import make_engine
    from profannotate.core.inference.postprocess import postprocess

    picks = []
    for lbl in _labels(root)[::97]:
        ann = parse_label_file(_image_for(root, lbl), lbl, k)
        big = [i for i in ann.instances if i.bbox and i.bbox.w * i.bbox.h > 0.05]
        if 1 <= len(ann.instances) <= 3 and big:
            picks.append((lbl, big))
        if len(picks) == 20:
            break
    assert len(picks) >= 10
    engine = make_engine()
    engine.load()
    hits = empty = 0
    try:
        for lbl, big in picks:
            with Image.open(_image_for(root, lbl)) as im:
                rgb = np.asarray(im.convert("RGB"))
            found = postprocess(engine.run(rgb), rgb.shape[1], rgb.shape[0])
            empty += not found
            if any(_centred_in(f.bbox, b.bbox) for f in found if f.bbox for b in big):
                hits += 1
    finally:
        engine.unload()
    assert empty == 0, f"no one found on {empty} photo(s) of people"
    assert hits >= 0.9 * len(picks), f"{hits}/{len(picks)} images matched"


def test_auto_annotate_through_the_window_and_save(opened, qtbot, monkeypatch, dialogs) -> None:
    from profannotate.ui.dialogs.autoannotate_prompt import AutoAnnotatePrompt

    from ..ui.conftest import ACCEPT

    win = opened
    monkeypatch.setattr(AutoAnnotatePrompt, "exec", lambda self: ACCEPT)
    win.tool_strip.auto_btn.click()
    qtbot.waitUntil(win.canvas.has_diff, timeout=60000)
    assert dialogs.errors == []
    win.canvas.accept_diff()
    n = len(win.canvas.annotations().instances)
    assert n >= 1
    assert win.canvas.save()
    label = Path(win.canvas.annotations().label_path)
    assert sum(1 for ln in label.read_text(encoding="utf-8").splitlines() if ln.strip()) == n


# ── Sharing the real dataset through git ────────────────────────────────────


@pytest.mark.git
def test_sharing_real_labels_with_a_conflict(main_window, root, qtbot, dialogs, tmp_path, monkeypatch) -> None:
    """Share a 300-image slice, a second annotator edits a real label, both
    sides changed it: resolved, and both clones end with the same labels."""
    import subprocess

    from profannotate.core.git.repo import GitRepo
    from profannotate.utils import settings

    from ..ui.conftest import ACCEPT

    monkeypatch.setattr(settings, "annotator", lambda: ("Alice", "alice@lab.org"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    cfg = tmp_path / "gitconfig"
    cfg.write_text("[user]\n\tname = T\n\temail = t@e.org\n[init]\n\tdefaultBranch = main\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    slice_root = tmp_path / "slice"
    for split in ("train", "val"):
        (slice_root / "images" / split).mkdir(parents=True)
        (slice_root / "labels" / split).mkdir(parents=True)
        for lbl in sorted((root / "labels" / split).glob("*.txt"))[:150]:
            shutil.copy2(lbl, slice_root / "labels" / split / lbl.name)
            os.symlink(_image_for(root, lbl).resolve(), slice_root / "images" / split / f"{lbl.stem}.jpg")
    shutil.copy2(root / "data.yaml", slice_root / "data.yaml")
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)

    win = main_window
    win.dataset.start_index_load(slice_root, flat=False, gen_yaml=False)
    qtbot.waitUntil(lambda: not win.scm_panel.init_btn.isHidden(), timeout=15000)
    dialogs.confirm_answer = ACCEPT
    win.scm.share_dataset()
    qtbot.waitUntil(lambda: win.scm.repo is not None and not win.scm._busy, timeout=60000)
    win.scm.add_remote(str(remote))
    win.scm.sync()
    qtbot.waitUntil(lambda: not win.scm._busy, timeout=60000)

    bob_root = tmp_path / "bob"
    subprocess.run(["git", "clone", "-q", str(remote), str(bob_root)], check=True)
    bob = GitRepo(bob_root)
    # A label with several people, so a reorder is a real change.
    crowded = [p for p in sorted((slice_root / "labels" / "train").glob("*.txt")) if p.read_text().count("\n") >= 3]
    label = "labels/train/" + crowded[0].name
    lines = (bob_root / label).read_text().splitlines()
    (bob_root / label).write_text("\n".join(lines[:1]) + "\n")  # Bob keeps one person
    bob.commit("bob trims", paths=[label])
    bob.push()

    entry = win.dataset.index.entry_for_path(str((slice_root / "images" / "train" / f"{Path(label).stem}.jpg")))
    win.nav.select_entry(entry)
    qtbot.waitUntil(lambda: Path(win.canvas.image_path).stem == Path(label).stem, timeout=5000)
    ann = win.canvas.annotations()
    ann.instances = ann.instances[::-1]  # Alice reorders: a different file
    win.canvas.set_annotations(ann)
    assert win.canvas.save()
    win.scm.sync()
    qtbot.waitUntil(lambda: not win.scm._busy, timeout=60000)
    assert win.scm._conflicts == [label]
    win.scm._resolve(label, mine=False)
    win.scm.continue_sync()
    qtbot.waitUntil(lambda: not win.scm._busy, timeout=60000)
    assert win.scm._conflicts == []
    bob.pull_rebase()
    assert (bob_root / label).read_text() == (slice_root / label).read_text()
    assert not (bob_root / "images").exists()

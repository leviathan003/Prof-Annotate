"""
tools/screenshots.py
The documentation screenshots, taken from the real app on an offscreen
1920x1080 screen at a 1600x940 window, through real flows: open, annotate,
auto-annotate, share over git, a conflict, history, dialogs.

    python tools/screenshots.py --dataset /path/to/dataset            # -> docs/images
    python tools/screenshots.py --dataset ... --out /tmp/shots --pictures ~/Pictures/ProfAnnotate-ui

It works on a slice of `--dataset` (default: the committed dataset/): the
photos with several clearly posed people. Labels are copied and images
linked into a throwaway folder, with a throwaway HOME, settings and git
remote, so nothing outside is changed. Full-window shots are saved as JPEG
(photos), interface crops as PNG.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCREEN = {"width": 1920, "height": 1080}
REMOTE_URL = "git@git.example.org:team/people.git"  # shown in the Git tab; mapped to a local bare repo


def _pick_slice(dataset: Path, dest: Path, n_train: int = 24, n_val: int = 6) -> None:
    """Copy the labels (and link the images) of the best-posed photos."""

    def score(lbl: Path) -> float:
        people = [ln.split() for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not 2 <= len(people) <= 5:
            return -1.0
        vis = [sum(1 for v in p[7::3] if v == "2") for p in people]
        area = [float(p[3]) * float(p[4]) for p in people]
        return min(vis) + 40 * sum(area) / len(area)

    for split, n in (("train", n_train), ("val", n_val)):
        labels = sorted((dataset / "labels" / split).glob("*.txt"))
        best = sorted(labels, key=score, reverse=True)[:n]
        (dest / "images" / split).mkdir(parents=True)
        (dest / "labels" / split).mkdir(parents=True)
        for i, lbl in enumerate(sorted(best, key=lambda p: p.name), 1):
            img = dataset / "images" / split / f"{lbl.stem}.jpg"
            name = f"{split}_{i:03d}"
            shutil.copy2(lbl, dest / "labels" / split / f"{name}.txt")
            os.symlink(img.resolve(), dest / "images" / split / f"{name}.jpg")
    text = (dataset / "data.yaml").read_text(encoding="utf-8")
    (dest / "data.yaml").write_text(
        "".join(ln for ln in text.splitlines(True) if not ln.startswith("path:")), encoding="utf-8"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "images")
    ap.add_argument("--pictures", type=Path, help="also copy every shot here")
    args = ap.parse_args()

    home = Path(tempfile.mkdtemp(prefix="pa-shots-"))
    screen = home / "screen.json"
    screen.write_text(
        '{"synchronousWindowSystemEvents": true, "windowFrameMargins": false, "screens": [{"name": "s0",'
        f' "x": 0, "y": 0, "width": {SCREEN["width"]}, "height": {SCREEN["height"]},'
        ' "logicalDpi": 96, "logicalBaseDpi": 96, "dpr": 1}]}'
    )
    os.environ.update(
        HOME=str(home),  # a standard layout: paths show as ~/.local/share/...
        XDG_CONFIG_HOME=str(home / ".config"),
        XDG_CACHE_HOME=str(home / ".cache"),
        XDG_DATA_HOME=str(home / ".local" / "share"),
        XDG_STATE_HOME=str(home / ".local" / "state"),
        QT_QPA_PLATFORM=f"offscreen:configfile={screen}",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_TERMINAL_PROMPT="0",
        GIT_CONFIG_GLOBAL=str(home / "gitconfig"),
    )
    # The shots show a realistic remote URL; git maps it to the local bare repo.
    (home / "gitconfig").write_text(
        "[user]\n\tname = Alice\n\temail = alice@lab.org\n[init]\n\tdefaultBranch = main\n"
        "[commit]\n\tgpgsign = false\n"
        f'[url "{home / "remote.git"}"]\n\tinsteadOf = {REMOTE_URL}\n'
    )
    sys.path.insert(0, str(ROOT))
    ds = home / "people"
    _pick_slice(args.dataset.resolve(), ds)
    args.out.mkdir(parents=True, exist_ok=True)
    shots = _take(ds, home, args.out)
    if args.pictures:
        args.pictures.expanduser().mkdir(parents=True, exist_ok=True)
        for p in shots:
            shutil.copy2(p, args.pictures.expanduser() / p.name)
    print(f"{len(shots)} screenshots in {args.out}" + (f" and {args.pictures}" if args.pictures else ""))
    shutil.rmtree(home, ignore_errors=True)
    return 0


def _clean_auto_example(win) -> int:
    """The first photo where the model proposes as many people as are
    labelled (at least two): a fair example of a good auto-annotation."""
    from profannotate.core.annotation.models import Modality
    from profannotate.core.annotation.parser import parse_label_file
    from profannotate.ui.controllers.inference_controller import annotate_one

    index = win.dataset.index
    names = index.active_keypoint_names or None
    every = {Modality.BBOX, Modality.KEYPOINTS, Modality.SEGMENTATION}
    for gidx, entry in enumerate(index.entries):
        labelled = parse_label_file(entry.image_path, entry.label_path, index.num_keypoints).instances
        if len(labelled) >= 2 and len(annotate_one(entry, every, names)) == len(labelled):
            return gidx
    return 0


def _take(ds: Path, home: Path, out: Path) -> list[Path]:  # noqa: C901 - a linear script
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
    from PySide6.QtWidgets import QApplication, QDialog

    app = QApplication.instance() or QApplication([])
    from profannotate.ui.theme import apply_theme
    from profannotate.utils import settings

    settings.set("app/tutorial_seen", True)
    settings.set("general/annotator_name", "Alice")
    settings.set("general/annotator_email", "alice@lab.org")
    apply_theme(app, 1.0)

    from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog
    from profannotate.ui.dialogs.error_dialog import ErrorDialog

    accepted = int(QDialog.DialogCode.Accepted.value)
    ConfirmDialog.exec = lambda self: accepted  # Prof.'s questions answered yes
    ErrorDialog.exec = lambda self: print("  (error dialog)", self.message_label.text()[:100]) or 1

    from profannotate.ui.main_window import MainWindow

    saved: list[Path] = []

    def spin(ms: int) -> None:
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    def wait(cond, ms: int = 30000) -> None:
        for _ in range(ms // 50):
            if cond():
                return
            spin(50)
        raise TimeoutError(getattr(cond, "__name__", "condition"))

    def save(widget_or_pixmap, name: str, *, photo: bool = False) -> None:
        spin(300)
        pm = widget_or_pixmap if isinstance(widget_or_pixmap, QPixmap) else widget_or_pixmap.grab()
        path = out / f"{name}.{'jpg' if photo else 'png'}"
        img = pm.toImage()
        if photo:
            flat = QImage(img.size(), QImage.Format.Format_RGB32)
            flat.fill(QColor(13, 13, 16))
            QPainter(flat).drawImage(0, 0, img)
            flat.save(str(path), "JPG", 88)
        else:
            img.save(str(path), "PNG", 0)  # 0 = smallest file
        saved.append(path)
        print("  saved", path.name)

    def git(cwd: Path, *a: str) -> None:
        subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)

    # ── First start ──────────────────────────────────────────────────────────
    from profannotate.ui.dialogs.splash_screen import SplashScreen

    splash = SplashScreen(duration_ms=60000)
    splash.show()
    save(splash, "splashscreen")
    splash.close()

    win = MainWindow()
    win.resize(1600, 940)
    win.show()
    save(win, "empty-state")

    from profannotate.ui.dialogs.prof_dialog import ProfMessageDialog
    from profannotate.ui.prof_annotate import TUTORIAL_INTRO, TUTORIAL_OUTRO

    for name, text, primary, secondary in (
        ("tutorial-start", TUTORIAL_INTRO, "> Begin the Tour", "Skip"),
        ("tutorial-conclusion", TUTORIAL_OUTRO, "> So be it", None),
    ):
        dlg = ProfMessageDialog(text, primary_label=primary, secondary_label=secondary, parent=win)
        dlg.show()
        save(dlg, name)
        dlg.close()

    # ── A dataset of real people ─────────────────────────────────────────────
    win.dataset.open_dataset(ds)
    wait(lambda: win.canvas.image_path and win.progress.dialog is None and win.collab.active and not win.collab._loading)
    wait(lambda: not win.dataset.index.classes_pending, 30000)
    win.nav.show_index(2)
    spin(600)
    win.canvas.select_instance(0)
    save(win, "demo-interface", photo=True)
    save(win.top_bar, "top-bar")
    save(win.file_explorer.parentWidget(), "file-explorer")
    save(win.stats_panel, "stats-panel")
    save(win.tool_strip, "tool-strip")
    save(win.nav_strip, "nav-strip")
    win.inspector.setCurrentWidget(win.json_editor)
    win.canvas.select_instance(0)
    save(win.inspector.parentWidget().parentWidget(), "json-viewer")
    win.inspector.setCurrentWidget(win.yaml_editor)
    save(win.inspector.parentWidget().parentWidget(), "data-yaml")
    win.inspector.setCurrentWidget(win.instances_panel)

    win.canvas.toggle_draw_mode("bbox")
    save(win.canvas, "canvas", photo=True)
    win.canvas.toggle_draw_mode("bbox")

    # Prof.'s suggestion drawn over the image (the real model).
    from profannotate.ui.dialogs.autoannotate_prompt import AutoAnnotatePrompt

    AutoAnnotatePrompt.exec = lambda self: accepted
    win.nav.show_index(_clean_auto_example(win))
    spin(400)
    win.tool_strip.auto_btn.click()
    wait(win.canvas.has_diff, 60000)
    save(win, "auto-annotate", photo=True)
    win.canvas.reject_diff()

    # ── Share over git, a second annotator, a conflict, history ──────────────
    wait(lambda: not win.scm_panel.init_btn.isHidden())
    win.scm.share_dataset()
    wait(lambda: win.scm.repo is not None and not win.scm._busy, 60000)
    remote = home / "remote.git"
    git(home, "init", "--bare", "-q", str(remote))
    win.scm.add_remote(REMOTE_URL)
    for _ in range(2):
        win.collab.mark_done()
        spin(250)
    win.collab.mark_review()
    spin(250)
    win.scm.sync()
    wait(lambda: not win.scm._busy, 60000)
    win.nav.show_index(4)
    spin(400)
    win.stats_panel.refresh()
    win.inspector.setCurrentWidget(win.scm_panel)
    save(win, "git-tab", photo=True)

    bob = home / "bob"
    git(home, "clone", "-q", REMOTE_URL, str(bob))
    first = sorted((ds / "labels" / "train").glob("*.txt"))[0]
    lines = first.read_text().splitlines()
    (bob / "labels" / "train" / first.name).write_text("\n".join(lines[:1]) + "\n")
    git(bob, "-c", "user.name=Bob", "-c", "user.email=bob@lab.org", "commit", "-qam", "bob: keep the closest person")
    git(bob, "push", "-q")
    entry = win.dataset.index.entry_for_path(str(ds / "images" / "train" / f"{first.stem}.jpg"))
    win.nav.select_entry(entry)
    spin(400)
    ann = win.canvas.annotations()
    ann.instances = ann.instances[::-1][: max(1, len(ann.instances) - 1)]
    win.canvas.set_annotations(ann)
    win.canvas._mark_dirty()
    win.canvas.save()
    win.scm.sync()
    wait(lambda: not win.scm._busy, 60000)
    if win.scm._conflicts:
        win.scm.open_conflict(win.scm._conflicts[0])
        wait(win.canvas.has_diff, 10000)
    win.inspector.setCurrentWidget(win.scm_panel)
    save(win, "conflict", photo=True)
    if win.scm._conflicts:
        win.scm._resolve(win.scm._conflicts[0], mine=False)
        win.scm.continue_sync()
        wait(lambda: not win.scm._busy, 60000)
    win.inspector.setCurrentWidget(win.history_panel)
    wait(lambda: len(win.history_panel.commits()) >= 2, 15000)
    win.scm.show_version(win.history_panel.commits()[-1])
    spin(400)
    save(win, "history", photo=True)
    if win.canvas.has_diff():
        win.canvas.reject_diff()

    # ── Tutorial step over the real layout ───────────────────────────────────
    ProfMessageDialog.exec = lambda self: accepted
    tut = win._tutorial_walkthrough()
    tut.start()
    spin(300)
    for _ in range(6):
        tut._on_next()
        spin(120)
    save(win, "tutorial-step", photo=True)
    tut.cancel()

    # ── Dialogs ──────────────────────────────────────────────────────────────
    from profannotate.ui.dialogs.dataset_wizard import DatasetWizard
    from profannotate.ui.dialogs.prof_progress_dialog import ProfProgressDialog
    from profannotate.ui.dialogs.settings_dialog import SettingsDialog

    sd = SettingsDialog(win)
    sd.tabs.setCurrentIndex(sd._model_tab_index)
    sd.show()
    spin(1500)  # the model's details are read in the background
    save(sd, "settings-model")
    sd.close()

    src = home / "raw-images"
    src.mkdir()
    wiz = DatasetWizard([src], home, parent=win)
    wiz.show()
    save(wiz, "wizard")
    wiz.close()

    sheet_parts = []
    confirm = ConfirmDialog(
        "Remove Annotation Instance?", "Instance #2 and its 19 keypoints will be removed.", parent=win
    )
    error = ErrorDialog("data.yaml could not be written:\nthe dataset folder is read-only.", win)
    progress = ProfProgressDialog(parent=win)
    progress.add_log("Reading data.yaml", "done")
    progress.add_log("Indexing 18,379 images…")
    auto = AutoAnnotatePrompt(win)
    for d in (confirm, error, progress, auto):
        d.show()
        spin(250)
        sheet_parts.append(d.grab())
        d.close()
    gap = 16
    width = max(p.width() for p in sheet_parts[::2]) + max(p.width() for p in sheet_parts[1::2]) + 3 * gap
    rows = [sheet_parts[i : i + 2] for i in range(0, len(sheet_parts), 2)]
    height = sum(max(p.height() for p in r) for r in rows) + (len(rows) + 1) * gap
    sheet = QPixmap(width, height)
    sheet.fill(QColor(13, 13, 16))
    painter = QPainter(sheet)
    y = gap
    for r in rows:
        x = gap
        for p in r:
            painter.drawPixmap(x, y, p)
            x += p.width() + gap
        y += max(p.height() for p in r) + gap
    painter.end()
    save(sheet, "dialogs")

    # ── A laptop screen ──────────────────────────────────────────────────────
    win.resize(1366, 768)
    spin(500)
    save(win, "layout-1366", photo=True)
    win.close()
    return saved


if __name__ == "__main__":
    sys.exit(main())

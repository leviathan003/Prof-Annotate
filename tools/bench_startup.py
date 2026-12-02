"""
tools/bench_startup.py
Startup time and memory of the real app (`profannotate.app.main`), measured
in fresh processes with a throwaway HOME on the offscreen Qt platform.

Milestones (ms since the process started, and VmRSS / VmHWM in MB):
  imports        `import profannotate.app` done
  splash         the splash screen is shown
  window_built   MainWindow() constructed
  window_ready   the main window is shown and the event loop has run once
  first_image    the committed sample dataset (dataset/) is open with an image on the canvas
  model_warm     one auto-annotation inference ran (with --model)
  model_idle     the warm model was released again (with --model)

    python tools/bench_startup.py                       # this checkout, 5 runs
    python tools/bench_startup.py --repo /tmp/head -n 7 # another checkout (A/B)
    python tools/bench_startup.py --model --json out.json

Each run is its own interpreter, so imports and caches start cold for Python
(the OS file cache stays warm, as on a real second launch).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MILESTONES = ("imports", "splash", "window_built", "window_ready", "first_image", "model_warm", "model_idle")

# Runs inside the child process. Hooks the app's own classes, then calls
# main(); prints one JSON line with the milestones.
_CHILD = r"""
import json, os, shutil, sys, time
T0 = time.perf_counter()
REPO, DATASET, WITH_MODEL = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
sys.path.insert(0, REPO)

def rss():
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("VmRSS", "VmHWM")):
                k, v = line.split(":")
                out[k] = int(v.split()[0]) // 1024
    return out

marks = {}
def mark(name):
    if name not in marks:
        marks[name] = {"ms": round((time.perf_counter() - T0) * 1000, 1), **rss()}

import profannotate.app as app_mod
mark("imports")
from profannotate.utils import settings
settings.set("app/tutorial_seen", True)
try:
    settings.set("performance/keep_model_minutes", 5)
except KeyError:  # an older checkout without the setting
    pass

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from profannotate.ui.dialogs import splash_screen
from profannotate.ui import main_window as mw

_splash_show = splash_screen.SplashScreen.showEvent
def splash_show(self, ev):
    mark("splash"); _splash_show(self, ev)
splash_screen.SplashScreen.showEvent = splash_show

_init = mw.MainWindow.__init__
def init(self, *a, **k):
    _init(self, *a, **k); mark("window_built")
mw.MainWindow.__init__ = init

def after_ready(win):
    mark("window_ready")
    root = os.path.join(os.environ["HOME"], "ds")
    shutil.copytree(DATASET, root, symlinks=True)
    from pathlib import Path
    win.dataset.open_dataset(Path(root))
    def poll():
        if win.canvas.image_path and win.progress.dialog is None:
            mark("first_image")
            QTimer.singleShot(300, lambda: model(win))
        else:
            QTimer.singleShot(10, poll)
    poll()

def model(win):
    if WITH_MODEL:
        import numpy as np
        try:
            from profannotate.core.inference.engine import release_shared_engine, shared_engine
        except ImportError:  # an older checkout: load and drop an engine by hand
            from profannotate.core.inference.engine import InferenceEngine
            engine = InferenceEngine(); engine.load()
            engine.run(np.zeros((480, 640, 3), np.uint8)); mark("model_warm")
            engine.unload(); del engine
        else:
            with shared_engine() as engine:
                engine.run(np.zeros((480, 640, 3), np.uint8))
            mark("model_warm")
            release_shared_engine()
        import gc; gc.collect()
        mark("model_idle")
    print("BENCH " + json.dumps(marks), flush=True)
    QApplication.instance().quit()

_show = mw.MainWindow.showEvent
def show(self, ev):
    _show(self, ev)
    QTimer.singleShot(0, lambda: after_ready(self))
mw.MainWindow.showEvent = show

app_mod.main()
"""


def run_once(repo: Path, with_model: bool, dataset: Path = ROOT / "dataset") -> dict:
    home = Path(tempfile.mkdtemp(prefix="pa-startup-"))
    env = dict(os.environ)
    env.update(
        HOME=str(home),
        XDG_CONFIG_HOME=str(home / "cfg"),
        XDG_CACHE_HOME=str(home / "cache"),
        XDG_DATA_HOME=str(home / "data"),
        XDG_STATE_HOME=str(home / "state"),
        QT_QPA_PLATFORM="offscreen",
        PYTHONDONTWRITEBYTECODE="1",
    )
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, str(repo), str(dataset), "1" if with_model else "0"],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    for line in out.stdout.splitlines():
        if line.startswith("BENCH "):
            return json.loads(line[6:])
    raise RuntimeError(f"no result (exit {out.returncode}):\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")


def summarise(runs: list[dict]) -> dict:
    out = {}
    for m in MILESTONES:
        vals = [r[m] for r in runs if m in r]
        if vals:
            out[m] = {
                "ms": round(statistics.median(v["ms"] for v in vals), 1),
                "rss_mb": round(statistics.median(v.get("VmRSS", 0) for v in vals)),
                "peak_mb": round(statistics.median(v.get("VmHWM", 0) for v in vals)),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, default=ROOT, help="checkout to measure (default: this one)")
    ap.add_argument("-n", "--runs", type=int, default=5)
    ap.add_argument("--model", action="store_true", help="also measure one inference and its release")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset", help="dataset for first_image")
    args = ap.parse_args()
    runs = [run_once(args.repo.resolve(), args.model, args.dataset.resolve()) for _ in range(args.runs)]
    summary = summarise(runs)
    print(f"{args.repo}  ({args.runs} runs, medians)")
    print(f"  {'milestone':<13} {'ms':>8} {'RSS MB':>8} {'peak MB':>8}")
    for m, v in summary.items():
        print(f"  {m:<13} {v['ms']:>8} {v['rss_mb']:>8} {v['peak_mb']:>8}")
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "runs": runs}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

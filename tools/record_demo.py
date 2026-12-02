"""
tools/record_demo.py
A usage video of the real app: rendered offscreen at 1920x1080 and driven
in-process (real widgets, real model, real git), with an animated cursor,
click ripples, a keystroke overlay and chapter captions, encoded to H.264.
It never touches the desktop's own screen, mouse or keyboard.

    python tools/record_demo.py --dataset /path/to/dataset --out ~/Videos/prof-annotate.mp4

`--dataset` is sliced as in tools/screenshots.py (labels copied, images
linked into a throwaway folder; a throwaway HOME, settings and git remote).
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W, H, FPS = 1920, 1080, 30
REMOTE_URL = "git@git.example.org:team/people.git"  # shown in the Git tab; mapped to a local bare repo
CAPTION_TOP = H - 214  # the step caption's top edge, above the navigation strip


def _load_screenshots_module():
    spec = importlib.util.spec_from_file_location("pa_screenshots", ROOT / "tools" / "screenshots.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ease(t: float) -> float:
    return 4 * t * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


class Director:
    """Owns the timeline: every frame() composites the window, its dialogs
    and the overlays, and pipes the frame to ffmpeg."""

    def __init__(self, win, out: Path) -> None:
        from PySide6.QtCore import QPointF

        from profannotate.ui.theme import tokens

        self.win = win
        self.c = tokens.color
        self.family = tokens.FONT_STACK.split(",")[0].strip('" ')
        self.cursor = QPointF(W * 0.62, H * 0.55)
        self.ripples: list[tuple] = []  # (QPointF, frame started)
        self.hud: tuple | None = None  # (keys text, frame started)
        self.caption: tuple | None = None  # (title, subtitle, frame started)
        self.card: tuple | None = None  # (painter fn, alpha 0..1)
        self.n = 0
        self.dialog_actions: list = []
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
             "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
            stdin=subprocess.PIPE,
        )  # fmt: skip

    # ── frames ───────────────────────────────────────────────────────────────

    def frame(self) -> None:
        from PySide6.QtCore import QEventLoop
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 8)
        img = self._compose()
        self.ffmpeg.stdin.write(img.constBits().tobytes())
        self.n += 1

    def hold(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds * FPS))):
            self.frame()

    def wait(self, cond, max_s: float = 60.0, min_s: float = 0.0) -> None:
        start = self.n
        while (not cond() or self.n - start < min_s * FPS) and self.n - start < max_s * FPS:
            self.frame()

    def _compose(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QColor, QImage, QPainter
        from PySide6.QtWidgets import QApplication

        img = QImage(W, H, QImage.Format.Format_RGB888)
        img.fill(QColor(self.c("bg")))
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        win = self.win
        p.drawPixmap(0, 0, win.grab())
        origin = win.mapToGlobal(QPoint(0, 0))
        for top in QApplication.topLevelWidgets():
            if top is win or not top.isVisible() or top.width() < 8:
                continue
            p.drawPixmap(top.mapToGlobal(QPoint(0, 0)) - origin, top.grab())
        if self.card is not None:
            paint, alpha = self.card
            p.setOpacity(alpha)
            paint(p)
            p.setOpacity(1.0)
        if self.card is None:  # title cards stay clean
            self._draw_caption(p)
            self._draw_hud(p)
            self._draw_ripples(p)
            self._draw_cursor(p)
        p.end()
        return img

    # ── overlays ─────────────────────────────────────────────────────────────

    def _font(self, px: int, bold: bool = False):
        from PySide6.QtGui import QFont

        f = QFont(self.family)
        f.setPixelSize(px)
        f.setWeight(QFont.Weight.Bold if bold else QFont.Weight.Medium)
        return f

    def _fade(self, started: int, length_s: float, fade_s: float = 0.25) -> float:
        t = (self.n - started) / FPS
        if t < 0 or t > length_s:
            return 0.0
        return max(0.0, min(1.0, t / fade_s, (length_s - t) / fade_s))

    def say(self, title: str, subtitle: str = "", read: float = 0.5) -> None:
        """A chapter caption, with a moment to read it before the action."""
        self.caption = (title, subtitle, self.n)
        self.hold(read)

    def _draw_caption(self, p) -> None:
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor, QFontMetrics, QPen

        if self.caption is None:
            return
        title, sub, started = self.caption
        alpha = min(1.0, (self.n - started) / (0.3 * FPS))
        tf, sf = self._font(26, True), self._font(17)
        tw = QFontMetrics(tf).horizontalAdvance(title)
        sw = QFontMetrics(sf).horizontalAdvance(sub) if sub else 0
        width = max(tw, sw) + 56
        box = QRectF((W - width) / 2, CAPTION_TOP, width, 92 if sub else 62)  # bottom centre
        p.setOpacity(alpha)
        bg = QColor(self.c("night"))
        bg.setAlpha(238)
        p.setPen(QPen(QColor(self.c("gold_dim")), 1.2))
        p.setBrush(bg)
        p.drawRoundedRect(box, 8, 8)
        p.setPen(QColor(self.c("gold_bright")))
        p.setFont(tf)
        p.drawText(box.adjusted(28, 14, -20, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, title)
        if sub:
            p.setPen(QColor(self.c("parchment")))
            p.setFont(sf)
            p.drawText(box.adjusted(28, 52, -20, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, sub)
        p.setOpacity(1.0)

    def keys(self, text: str) -> None:
        self.hud = (text, self.n)

    def _draw_hud(self, p) -> None:
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor, QFontMetrics, QPen

        if self.hud is None:
            return
        text, started = self.hud
        alpha = self._fade(started, 1.6)
        if alpha <= 0:
            return
        parts = [t.strip() for t in text.split("+")]
        f = self._font(22, True)
        fm = QFontMetrics(f)
        caps = [max(46, fm.horizontalAdvance(k) + 30) for k in parts]
        plus = fm.horizontalAdvance("+") + 16
        total = sum(caps) + plus * (len(parts) - 1)
        x, y = (W - total) / 2, CAPTION_TOP - 66  # centred, just above the caption
        p.setOpacity(alpha)
        p.setFont(f)
        for i, (k, w) in enumerate(zip(parts, caps)):
            r = QRectF(x, y, w, 50)
            shadow = QColor(0, 0, 0, 150)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(shadow)
            p.drawRoundedRect(r.translated(0, 4), 8, 8)
            p.setPen(QPen(QColor(self.c("border_hover")), 1.5))
            p.setBrush(QColor(self.c("surface_raised")))
            p.drawRoundedRect(r, 8, 8)
            p.setPen(QColor(self.c("text_strong")))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, k)
            x += w
            if i < len(parts) - 1:
                p.setPen(QColor(self.c("text_muted")))
                p.drawText(QRectF(x, y, plus, 50), Qt.AlignmentFlag.AlignCenter, "+")
                x += plus
        p.setOpacity(1.0)

    def _draw_ripples(self, p) -> None:
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtGui import QColor, QPen

        keep = []
        for pos, started in self.ripples:
            t = (self.n - started) / (0.45 * FPS)
            if t > 1:
                continue
            keep.append((pos, started))
            c = QColor(self.c("gold_bright"))
            c.setAlphaF(0.85 * (1 - t))
            p.setPen(QPen(c, 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            r = 8 + 26 * t
            p.drawEllipse(QPointF(pos), r, r)
        self.ripples = keep

    def _draw_cursor(self, p) -> None:
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QColor, QPainterPath, QPen

        pts = [(0, 0), (0, 22), (5.5, 17), (9.5, 26), (13, 24.5), (9, 15.5), (16, 15.5)]
        path = QPainterPath()
        path.moveTo(QPointF(*pts[0]))
        for x, y in pts[1:]:
            path.lineTo(QPointF(x, y))
        path.closeSubpath()
        path.translate(self.cursor)
        p.setPen(QPen(QColor(0, 0, 0, 90), 6))
        p.drawPath(path.translated(1.5, 2.5))
        p.setPen(QPen(QColor(0, 0, 0), 1.6))
        p.setBrush(QColor(255, 255, 255))
        p.drawPath(path)

    # ── input ────────────────────────────────────────────────────────────────

    def pt(self, widget, local=None):
        """`local` (default: the centre) of `widget`, in frame coordinates."""
        from PySide6.QtCore import QPoint, QPointF

        local = local if local is not None else widget.rect().center()
        g = widget.mapToGlobal(QPoint(int(local.x()), int(local.y())))
        o = self.win.mapToGlobal(QPoint(0, 0))
        return QPointF(g - o)

    def move_to(self, target, seconds: float | None = None) -> None:
        start = self.cursor
        dist = math.hypot(target.x() - start.x(), target.y() - start.y())
        seconds = seconds if seconds is not None else 0.35 + min(0.65, dist / 1800)
        frames = max(2, round(seconds * FPS))
        for i in range(1, frames + 1):
            k = _ease(i / frames)
            self.cursor = start + (target - start) * k
            self.frame()

    def _press_ripple(self) -> None:
        self.ripples.append((self.cursor, self.n))

    def click(self, widget, local=None, *, double: bool = False, hold: float = 0.25) -> None:
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        local = local if local is not None else widget.rect().center()
        self.move_to(self.pt(widget, local))
        self.hold(0.12)
        self._press_ripple()
        pos = QPoint(int(local.x()), int(local.y()))
        if double:
            QTest.mouseDClick(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
        else:
            QTest.mouseClick(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
        self.hold(hold)

    def _send(self, widget, kind, local, button, buttons) -> None:
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtWidgets import QApplication

        ev = QMouseEvent(
            kind, QPointF(local), QPointF(widget.mapToGlobal(local.toPoint())), button, buttons,
            Qt.KeyboardModifier.NoModifier,
        )  # fmt: skip
        QApplication.sendEvent(widget, ev)

    def drag(self, widget, a, b, seconds: float = 0.9) -> None:
        from PySide6.QtCore import QEvent, Qt

        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        self.move_to(self.pt(widget, a))
        self.hold(0.1)
        self._press_ripple()
        self._send(widget, QEvent.Type.MouseButtonPress, a, left, left)
        frames = max(3, round(seconds * FPS))
        for i in range(1, frames + 1):
            q = a + (b - a) * _ease(i / frames)
            self._send(widget, QEvent.Type.MouseMove, q, none, left)
            self.cursor = self.pt(widget, q)
            self.frame()
        self._send(widget, QEvent.Type.MouseButtonRelease, b, left, none)
        self.hold(0.3)

    def key(self, label: str, key, mods=None, widget=None, *, hold: float = 0.5) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        self.keys(label)
        self.hold(0.18)
        QTest.keyClick(widget, key, mods or Qt.KeyboardModifier.NoModifier)
        self.hold(hold)

    def shortcut(self, label: str, action, *, hold: float = 0.6) -> None:
        """A window shortcut: shown, then run (QShortcut needs a real focus window)."""
        self.keys(label)
        self.hold(0.2)
        action()
        self.hold(hold)

    def type_text(self, widget, text: str) -> None:
        from PySide6.QtTest import QTest

        for ch in text:
            QTest.keyClicks(widget, ch)
            self.hold(0.11)

    # ── modal dialogs ────────────────────────────────────────────────────────

    def run_dialog(self, dlg) -> int:
        """Replaces ProfDialog.exec while recording: show it, play the next
        queued action (default: press its default button), return the result."""
        dlg.show()
        dlg.raise_()
        self.hold(0.6)
        action = self.dialog_actions.pop(0) if self.dialog_actions else None
        if action is not None:
            action(dlg)
        else:
            self.click_default(dlg)
        if dlg.isVisible():
            dlg.accept()
        self.hold(0.3)
        return int(dlg.result())

    def click_default(self, dlg, after: float = 0.8) -> None:
        from PySide6.QtWidgets import QPushButton

        self.hold(after)
        btn = getattr(dlg, "_default_button", None) or next(
            (b for b in dlg.findChildren(QPushButton) if b.isDefault() and b.isVisible()), None
        )
        if btn is not None:
            self.click(btn)

    def button(self, parent, text: str):
        from PySide6.QtWidgets import QPushButton

        return next(b for b in parent.findChildren(QPushButton) if b.isVisible() and text in b.text())

    # ── cards ────────────────────────────────────────────────────────────────

    def show_card(self, paint, seconds: float, fade: float = 0.5) -> None:
        frames = round(seconds * FPS)
        f = max(1, round(fade * FPS))
        for i in range(frames):
            self.card = (paint, min(1.0, (i + 1) / f, (frames - i) / f))
            self.frame()
        self.card = None

    def close(self) -> None:
        self.ffmpeg.stdin.close()
        self.ffmpeg.wait()


def _title_painter(d: Director, title: str, version: str, lines: list[str]):
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor

    from profannotate.ui.prof_annotate import PROF_PORTRAIT

    def paint(p) -> None:
        p.fillRect(0, 0, W, H, QColor(d.c("night")))
        p.setPen(QColor(d.c("gold")))
        p.setFont(d._font(34, True))
        y = 330
        for line in PROF_PORTRAIT.splitlines():
            p.drawText(QRectF(560, y, 260, 44), Qt.AlignmentFlag.AlignLeft, line)
            y += 44
        p.setFont(d._font(64, True))
        p.setPen(QColor(d.c("gold")))
        p.drawText(QRectF(860, 380, 1000, 90), Qt.AlignmentFlag.AlignLeft, title)
        p.setFont(d._font(26, True))
        p.setPen(QColor(d.c("violet")))
        p.drawText(QRectF(866, 470, 1000, 40), Qt.AlignmentFlag.AlignLeft, version)
        p.setFont(d._font(22))
        p.setPen(QColor(d.c("parchment")))
        for i, line in enumerate(lines):
            p.drawText(QRectF(866, 540 + i * 38, 1000, 36), Qt.AlignmentFlag.AlignLeft, line)

    return paint


def record(ds: Path, home: Path, out: Path) -> None:  # noqa: C901 - one linear script
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtWidgets import QApplication, QFileDialog

    app = QApplication.instance() or QApplication([])
    from profannotate.config.constants import APP_VERSION
    from profannotate.core.annotation.models import Modality
    from profannotate.ui.theme import apply_theme
    from profannotate.utils import settings

    settings.set("app/tutorial_seen", True)
    settings.set("general/annotator_name", "Alice")
    settings.set("general/annotator_email", "alice@lab.org")
    apply_theme(app, 1.0)

    from profannotate.ui.dialogs.prof_dialog import ProfDialog
    from profannotate.ui.dialogs.splash_screen import SplashScreen
    from profannotate.ui.main_window import MainWindow

    win = MainWindow()
    win.setGeometry(0, 0, W, H)
    win.show()
    d = Director(win, out)
    ProfDialog.exec = lambda self: d.run_dialog(self)
    QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: str(ds))
    canvas, view = win.canvas, win.canvas._view
    vp = view.viewport()

    def img_pt(x: float, y: float) -> QPointF:
        """Image fractions → canvas viewport coordinates."""
        return QPointF(view.mapFromScene(QPointF(x * canvas._img_w, y * canvas._img_h)))

    def tab(widget) -> None:
        bar = win.inspector.tabBar()
        d.click(bar, bar.tabRect(win.inspector.indexOf(widget)).center())

    # ── Title, splash, first start ──────────────────────────────────────────
    d.show_card(
        _title_painter(d, "PROF ANNOTATE", f"version {APP_VERSION}", [
            "An annotation workbench for YOLO datasets:",
            "boxes, keypoints and masks, auto-annotation,",
            "and a whole team on one dataset over git.",
        ]),
        4.0,
    )  # fmt: skip
    splash = SplashScreen(duration_ms=60000)
    splash.setGeometry((W - splash.width()) // 2, (H - splash.height()) // 2, splash.width(), splash.height())
    splash.show()
    d.hold(1.6)
    splash.close()
    d.say("First start", "The canvas and the explorer offer to open or create a dataset")
    d.hold(1.4)

    # ── Open ────────────────────────────────────────────────────────────────
    d.say("Open a dataset", "Any YOLO dataset folder · Ctrl+O")
    d.click(canvas.empty_state.buttons["open"])
    d.wait(lambda: canvas.image_path and win.progress.dialog is None and win.collab.active and not win.collab._loading)
    d.wait(lambda: not win.dataset.index.classes_pending, 20)
    d.hold(1.0)

    # ── Browse ──────────────────────────────────────────────────────────────
    d.say("Browse and filter", "Rows are coloured by state · Ctrl+P filters by name")
    d.click(win.file_explorer._filter_edit)
    d.type_text(win.file_explorer._filter_edit, "val")
    d.hold(1.0)
    d.key("Esc", Qt.Key.Key_Escape, widget=win.file_explorer._filter_edit, hold=0.3)
    d.key("Esc", Qt.Key.Key_Escape, widget=win.file_explorer._filter_edit, hold=0.5)
    d.say("Step through images", "D / → next · A / ← previous")
    d.move_to(QPointF(W * 0.5, H * 0.5))
    for _ in range(3):
        d.key("D", Qt.Key.Key_D, widget=view, hold=0.7)
    d.key("A", Qt.Key.Key_A, widget=view, hold=0.8)

    # ── Inspect ─────────────────────────────────────────────────────────────
    d.say("Every instance, one click away", "Click a person · the Instances tab follows")
    ann = canvas.annotations()
    b = ann.instances[0].bbox
    d.click(vp, img_pt(b.cx, b.cy).toPoint(), hold=0.8)
    rows = win.instances_panel.list
    if rows.count() > 1:
        d.click(rows.viewport(), rows.visualItemRect(rows.item(1)).center(), hold=0.8)
    d.say("Label JSON", "Double-click an instance to edit its numbers")
    d.click(rows.viewport(), rows.visualItemRect(rows.item(0)).center(), double=True, hold=1.4)

    # ── Edit ────────────────────────────────────────────────────────────────
    d.say("Edit by dragging", "Corners resize the box · the frame turns yellow while unsaved")
    b = canvas.annotations().instances[0].bbox
    corner = img_pt(b.cx + b.w / 2, b.cy + b.h / 2)
    d.drag(vp, corner, corner + QPointF(46, 30), 0.9)
    d.hold(0.6)
    d.key("Ctrl + Z", Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier, view, hold=0.8)

    d.say("Draw a box", "B draws a box · K places keypoints inside it · Esc leaves the mode")
    d.key("B", Qt.Key.Key_B, widget=view, hold=0.4)
    d.drag(vp, img_pt(0.08, 0.10), img_pt(0.30, 0.42), 1.0)
    d.key("K", Qt.Key.Key_K, widget=view, hold=0.3)
    for x, y in ((0.19, 0.17), (0.17, 0.15), (0.21, 0.15)):
        d.click(vp, img_pt(x, y).toPoint(), hold=0.25)
    d.key("Esc", Qt.Key.Key_Escape, widget=view, hold=0.4)
    d.shortcut("Ctrl + S", canvas.save)

    d.say("Show or hide layers", "Boxes, keypoints and masks · Ctrl+1 / 2 / 3")
    pill = win.modality_selector._buttons[Modality.KEYPOINTS]
    d.click(pill, hold=0.9)
    d.click(pill, hold=0.6)

    # ── Auto-annotate ───────────────────────────────────────────────────────
    shots = _load_screenshots_module()
    target = shots._clean_auto_example(win)
    entry = win.dataset.index.entries[target]
    tree = win.file_explorer._tree
    idx = win.file_explorer._model.index_for_path(entry.image_path)
    tree.scrollTo(idx)
    d.say("Let Prof. annotate", "Auto asks what to fill in, then draws his proposal over yours")
    d.click(tree.viewport(), tree.visualRect(idx).center(), hold=0.8)
    d.click(win.tool_strip.auto_btn, hold=0.1)
    d.wait(canvas.has_diff, 60)
    d.say("Review the proposal", "Enter accepts it as one undoable step · Esc rejects it")
    d.move_to(QPointF(W * 0.55, H * 0.45))
    d.hold(1.6)
    d.key("Enter", Qt.Key.Key_Return, widget=view, hold=0.8)
    d.shortcut("Ctrl + S", canvas.save, hold=0.8)
    tab(win.yaml_editor)
    d.say("data.yaml", "The dataset's classes and keypoints, editable · Ctrl+S saves")
    d.hold(1.6)

    # ── Collaboration ───────────────────────────────────────────────────────
    d.say("Share with your team", "Labels and progress go into git · images stay out of it")
    tab(win.scm_panel)
    d.wait(lambda: not win.scm_panel.init_btn.isHidden(), 10)
    d.click(win.scm_panel.init_btn, hold=0.1)  # the confirmation plays its default
    d.wait(lambda: win.scm.repo is not None and not win.scm._busy, 60)
    remote = home / "team.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    win.scm.add_remote(REMOTE_URL)
    d.hold(0.8)
    d.say("Mark progress", "Ctrl+Enter marks done and moves on · the chips keep count")
    d.shortcut("Ctrl + Enter", win.collab.mark_done, hold=0.8)
    d.shortcut("Ctrl + Enter", win.collab.mark_done, hold=0.8)
    d.shortcut("Ctrl + Shift + R", win.collab.mark_review, hold=0.8)
    d.say("Sync", "Commit, pull the others' work, push · Ctrl+Shift+S")
    d.shortcut("Ctrl + Shift + S", win.scm.sync, hold=0.2)
    d.wait(lambda: not win.scm._busy, 60, min_s=1.0)

    # A teammate changes the same label meanwhile.
    current = win.nav.current_entry
    rel = os.path.relpath(current.label_path, ds)
    bob = home / "bob"
    subprocess.run(["git", "clone", "-q", REMOTE_URL, str(bob)], check=True)
    lines = (bob / rel).read_text().splitlines()
    (bob / rel).write_text("\n".join(lines[:1]) + "\n")
    subprocess.run(["git", "-c", "user.name=Bob", "-c", "user.email=bob@lab.org", "commit", "-qam", "bob: one person only"], cwd=bob, check=True)  # fmt: skip
    subprocess.run(["git", "push", "-q"], cwd=bob, check=True)

    d.say("Two annotators, one label", "Bob kept one person; Alice removes another and syncs")
    b = canvas.annotations().instances[-1].bbox
    d.click(vp, img_pt(b.cx, b.cy).toPoint(), hold=0.5)
    d.key("Del", Qt.Key.Key_Delete, widget=view, hold=0.2)  # confirmation plays its default
    d.shortcut("Ctrl + S", canvas.save, hold=0.4)
    d.shortcut("Ctrl + Shift + S", win.scm.sync, hold=0.2)
    d.wait(lambda: not win.scm._busy, 60, min_s=1.0)
    if win.scm._conflicts:
        d.say("Resolve the conflict", "Yours with theirs drawn over it · keep mine, take theirs, or merge")
        d.click(d.button(win.scm_panel, "Open on canvas"), hold=0.2)
        d.wait(canvas.has_diff, 10)
        d.hold(2.0)
        d.click(d.button(win.scm_panel, "Take theirs"), hold=0.6)
        d.click(win.scm_panel.continue_btn, hold=0.2)
        d.wait(lambda: not win.scm._busy, 60, min_s=1.0)

    d.say("History", "Every committed version of this label · Enter restores one")
    tab(win.history_panel)
    hist = win.history_panel.list
    d.wait(lambda: hist.count() >= 2, 15)
    last = hist.item(hist.count() - 1)
    d.click(hist.viewport(), hist.visualItemRect(last).center(), hold=1.8)
    d.key("Esc", Qt.Key.Key_Escape, widget=view, hold=0.6)

    # ── Settings, keys, workshop, tutorial ──────────────────────────────────
    def settings_flow(dlg) -> None:
        bar = dlg.tabs.tabBar()
        d.click(bar, bar.tabRect(dlg._model_tab_index).center(), hold=1.8)
        d.click(bar, bar.tabRect(2).center(), hold=1.2)
        d.click(d.button(dlg, "Cancel"))

    d.say("Settings", "Model picker, performance, appearance · Ctrl+,")
    d.dialog_actions.append(settings_flow)
    d.shortcut("Ctrl + ,", win.show_settings, hold=0.4)

    def keys_flow(dlg) -> None:
        from PySide6.QtWidgets import QScrollArea

        area = dlg.findChild(QScrollArea, "keybindings_scroll")
        bar = area.verticalScrollBar()
        for i in range(1, 46):
            bar.setValue(int(bar.maximum() * i / 45))
            d.frame()
        d.hold(0.6)
        d.click(d.button(dlg, "Close"))

    d.say("Every shortcut", "Keys in the top bar")
    d.dialog_actions.append(keys_flow)
    d.click(win.keybindings_btn, hold=0.4)

    d.say("Prof.'s workshop", "He works while you do · fold it away when you need the room")
    d.click(win.workshop.header, hold=1.0)
    d.click(win.workshop.header, hold=0.8)

    def intro_flow(dlg) -> None:
        d.hold(1.2)
        d.click(d.button(dlg, "Begin"))

    d.say("A guided tour", "Tutorial in the top bar, any time")
    d.dialog_actions.append(intro_flow)
    d.click(win.tutorial_btn, hold=0.0)
    d.caption = None  # the tour's own popups narrate it; a caption would cover them
    d.hold(0.6)
    tut = win._tutorial
    for _ in range(3):
        d.hold(1.3)
        d.click(tut._panel._next_btn, hold=0.3)
    d.hold(1.4)
    d.click(tut._panel._skip_btn, hold=0.8)
    d.caption = None
    d.hold(0.6)

    d.show_card(
        _title_painter(d, "PROF ANNOTATE", f"version {APP_VERSION}", [
            "Linux and Windows · CPU only · GPL v2",
            "github.com/leviathan003/Prof-Annotate",
            "Photos: WIDER FACE (CC BY-NC-ND 4.0), OCHuman",
        ]),
        4.5,
    )  # fmt: skip
    d.close()
    win.close()
    print(f"{d.n} frames ({d.n / FPS:.0f} s) -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    ap.add_argument("--out", type=Path, default=Path.home() / "Videos" / "prof-annotate-demo.mp4")
    args = ap.parse_args()

    home = Path(tempfile.mkdtemp(prefix="pa-video-"))
    screen = home / "screen.json"
    screen.write_text(
        '{"synchronousWindowSystemEvents": true, "windowFrameMargins": false, "screens": [{"name": "s0",'
        f' "x": 0, "y": 0, "width": {W}, "height": {H}, "logicalDpi": 96, "logicalBaseDpi": 96, "dpr": 1}}]}}'
    )
    os.environ.update(  # a standard home layout: paths show as ~/.local/share/...
        HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), XDG_CACHE_HOME=str(home / ".cache"),
        XDG_DATA_HOME=str(home / ".local" / "share"), XDG_STATE_HOME=str(home / ".local" / "state"),
        QT_QPA_PLATFORM=f"offscreen:configfile={screen}", GIT_CONFIG_NOSYSTEM="1",
        GIT_TERMINAL_PROMPT="0", GIT_CONFIG_GLOBAL=str(home / "gitconfig"),
    )  # fmt: skip
    # The video shows a realistic remote URL; git maps it to the local bare repo.
    (home / "gitconfig").write_text(
        "[user]\n\tname = Alice\n\temail = alice@lab.org\n[init]\n\tdefaultBranch = main\n[commit]\n\tgpgsign = false\n"
        f'[url "{home / "team.git"}"]\n\tinsteadOf = {REMOTE_URL}\n'
    )
    sys.path.insert(0, str(ROOT))
    ds = home / "people"
    _load_screenshots_module()._pick_slice(args.dataset.resolve(), ds)
    args.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
    record(ds, home, args.out.expanduser())
    return 0


if __name__ == "__main__":
    sys.exit(main())

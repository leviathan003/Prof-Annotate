"""
profannotate/ui/widgets/canvas.py
The annotation canvas: shows one image with its instances and edits them.

It remembers the label file's size and mtime as they were when the label was
read (or last written here), so a save over a label that changed on disk in
the meantime (another tool, a git pull) asks first instead of silently
overwriting it.
"""

from __future__ import annotations

import copy
from typing import Optional

from PySide6.QtCore import (
    QEvent,
    QPointF,
    QRectF,
    Qt,
    Signal,
)
from PySide6.QtGui import QKeyEvent, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QVBoxLayout,
)

from profannotate.config import shortcuts as SC
from profannotate.config.constants import (
    ARROW_KEY_NUDGE_PX,
    CANVAS_SCROLL_SENSITIVITY,
    CANVAS_ZOOM_MAX,
    CANVAS_ZOOM_MIN,
    NUM_KEYPOINTS,
)
from profannotate.core.annotation.models import (
    Annotation,
    BBox,
    ImageAnnotations,
    Keypoint,
    Modality,
    SegmentationMask,
)
from profannotate.core.annotation.undo import UndoStack
from profannotate.ui.drawing.bbox_tool import BBoxTool
from profannotate.ui.drawing.keypoint_tool import KeypointTool
from profannotate.ui.drawing.segmentation_tool import SegmentationTool
from profannotate.ui.overlays.bbox_overlay import (
    HANDLE_BC,
    HANDLE_BL,
    HANDLE_BR,
    HANDLE_ML,
    HANDLE_MOVE,
    HANDLE_MR,
    HANDLE_NONE,
    HANDLE_TC,
    HANDLE_TL,
    HANDLE_TR,
    BBoxOverlay,
)
from profannotate.ui.overlays.diff_overlay import DiffOverlay
from profannotate.ui.overlays.keypoint_overlay import KeypointOverlay
from profannotate.ui.overlays.segmentation_overlay import SegmentationOverlay
from profannotate.ui.theme import set_state
from profannotate.ui.widgets.empty_state import EmptyState
from profannotate.ui.widgets.image_prefetcher import ImagePrefetcher, label_key

_DIFF_BANNER = "[ DIFF PREVIEW ]  Enter = accept  ·  Esc = reject"


def _to_scene(view: QGraphicsView, event: QMouseEvent) -> QPointF:
    return view.mapToScene(event.position().toPoint())


class AnnotationCanvas(QFrame):
    annotations_changed = Signal(object)
    save_requested = Signal(object)
    undo_requested = Signal()
    redo_requested = Signal()
    image_loaded = Signal(str, int, int, bool, bool)
    auto_annotate_triggered = Signal()
    navigate_next = Signal()
    navigate_prev = Signal()
    next_todo_requested = Signal()  # N: next todo image in the annotator's batch
    instance_selected = Signal(object, int)
    instance_deselected = Signal()
    draw_mode_changed = Signal(str)  # "bbox" | "kpts" | "seg" | "" (none)
    position_changed = Signal(int, int)  # 1-based image position, total
    open_dataset_requested = Signal()  # from the empty state
    create_dataset_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("canvas_frame")

        self._annotations: Optional[ImageAnnotations] = None
        self._img_w = 1
        self._img_h = 1
        self._zoom = 1.0
        self._undo = UndoStack()
        self._dirty = False
        self._visible_modalities: set[Modality] = {
            Modality.BBOX,
            Modality.KEYPOINTS,
            Modality.SEGMENTATION,
        }

        self._num_keypoints: int = NUM_KEYPOINTS
        self._active_kpt_names: list[str] | None = None

        self._selected_instance: Optional[int] = None
        self._selected_kpt_idx: Optional[int] = None
        self._selected_pt_idx: Optional[int] = None

        self._dragging = False
        self._drag_type: Optional[str] = None
        self._drag_undo_pushed = False

        self._bbox_drag_handle: int = HANDLE_NONE
        self._bbox_drag_orig: Optional[BBox] = None
        self._bbox_kpts_orig: Optional[list] = None
        self._bbox_seg_orig: Optional[SegmentationMask] = None
        self._bbox_drag_scene_orig: Optional[QPointF] = None

        self._violation_active = False

        self._panning = False
        self._pan_origin: Optional[QPointF] = None

        self._bbox_tool: Optional[BBoxTool] = None
        self._kpt_tool: Optional[KeypointTool] = None
        self._seg_tool: Optional[SegmentationTool] = None
        self._active_draw_mode: Optional[str] = None

        self._bbox_items: list[BBoxOverlay] = []
        self._kpt_items: list[KeypointOverlay] = []
        self._seg_items: list[SegmentationOverlay] = []
        self._bbox_inst_map: list[int] = []
        self._kpt_inst_map: list[int] = []
        self._seg_inst_map: list[int] = []

        self._diff_item: Optional[DiffOverlay] = None
        # The label file's (size, mtime_ns) when it was read or last written
        # here; (None, None) when it didn't exist. None before any image.
        self._label_stat: Optional[tuple] = None
        self._seg_preview_item: Optional[SegmentationOverlay] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._scene = QGraphicsScene(self)
        self._view = QGraphicsView(self._scene)
        self._view.setRenderHint(self._view.renderHints().Antialiasing, True)
        self._view.setDragMode(QGraphicsView.DragMode.NoDrag)
        self._view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._view.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._view.setFrameShape(QFrame.Shape.NoFrame)
        self._view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout.addWidget(self._view, stretch=1)

        # The draw-mode / diff banner floats in the view's top-right corner
        # and the empty state over its middle (the navigation and progress
        # moved to the strip below the canvas, plan 4.1).
        viewport = self._view.viewport()
        self._draw_mode_label = QLabel("", viewport)
        self._draw_mode_label.setObjectName("draw_mode_indicator")
        self._draw_mode_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._draw_mode_label.hide()
        self.empty_state = EmptyState(
            "image",
            "No dataset open",
            "Open a YOLO dataset folder, or create one from a folder of images.",
            actions=(("open", "Open dataset", "folder"), ("create", "Create dataset", "plus")),
            parent=viewport,
        )
        self.empty_state.action_triggered.connect(self._on_empty_action)
        self._position_overlays()

        viewport.installEventFilter(self)
        self._view.installEventFilter(self)

        self._pixmap_item: Optional[QGraphicsPixmapItem] = None
        self._set_border("empty")  # no image yet: a neutral frame

        # Decoding, label parsing and the neighbour window live here; the
        # canvas only shows what it hands over.
        self.prefetcher = ImagePrefetcher(self, max_side=self._decode_cap)
        self.prefetcher.foreground_ready.connect(self._on_frame_ready)
        self.prefetcher.foreground_failed.connect(self._on_frame_failed)
        self._pending: Optional[tuple] = None  # (entry, unsaved) being loaded

    # ── Public API ────────────────────────────────────────────────────────────

    def load_entry(
        self,
        entry,
        num_keypoints: int = NUM_KEYPOINTS,
        active_kpt_names: list[str] | None = None,
        unsaved: ImageAnnotations | None = None,
    ) -> None:
        """Show `entry`. `unsaved` (edits recovered from a crash session, or
        kept after a failed save) is shown instead of the label on disk, and
        the canvas starts dirty so the next save or autosave writes it.

        A prefetched frame paints at once; otherwise it paints when its decode
        lands. Until then the previous image stays on screen."""
        self._num_keypoints = num_keypoints
        self._active_kpt_names = active_kpt_names
        self._pending = (entry, unsaved)
        img, label = self.prefetcher.request(entry, num_keypoints, want_label=unsaved is None)
        if img is not None:
            self._show_frame(img, label)

    def prefetch_window(self, rows, pos: int, direction: int = 0) -> list[str]:
        """Decode the neighbours of `rows[pos]` the arrow keys reach next
        (see ImagePrefetcher.set_window). Skipped while the window is hidden:
        no point spending disk and CPU on images nobody is looking at."""
        window = self.window()
        if window is not None and not window.isVisible():
            return []
        return self.prefetcher.set_window(rows, pos, direction, self._num_keypoints)

    def annotations(self) -> Optional[ImageAnnotations]:
        """The annotations on screen (edited in place), None before the first
        image renders."""
        return self._annotations

    @property
    def num_keypoints(self) -> int:
        return self._num_keypoints

    @property
    def image_path(self) -> str | None:
        """Image the displayed annotations belong to (None before the first
        image renders). Lags the requested entry while a load is in flight."""
        return self._annotations.image_path if self._annotations is not None else None

    def is_dirty(self) -> bool:
        return self._dirty

    def mark_saved(self) -> None:
        """The displayed annotations were written to disk outside `save`
        (autosave on navigation): clear the dirty state and undo history."""
        self._dirty = False
        self._undo.clear()
        self._update_border()
        if self._annotations is not None:
            self.prefetcher.forget_label(self._annotations.image_path)
            self._label_stat = label_key(self._annotations.label_path, 0)[1:]

    # ── The label on disk ─────────────────────────────────────────────────────

    def label_changed_on_disk(self) -> bool:
        """True when the label file is no longer what was read (or written)
        here: another program or a git pull changed it."""
        ann = self._annotations
        if ann is None or self._label_stat is None:
            return False
        return label_key(ann.label_path, 0)[1:] != self._label_stat

    def confirm_overwrite(self) -> bool:
        """Before writing over a label that changed on disk since it was read,
        ask. True when the write may go ahead."""
        if not self.label_changed_on_disk():
            return True
        from pathlib import Path

        from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog

        name = Path(self._annotations.label_path).name
        dlg = ConfirmDialog(
            "Label Changed on Disk",
            f"Annotator, {name} changed on disk after I read it (another program, "
            "or a sync brought in someone else's version).\n\n"
            "Shall I overwrite it with what is on the canvas? Choosing 'Keep theirs' "
            "leaves the file alone; your edits stay here, unsaved.",
            "> Overwrite with mine",
            "Keep theirs",
            self.window(),
        )
        if dlg.exec() == dlg.DialogCode.Accepted:
            return True
        return False

    def reload_label(self) -> None:
        """Read the label from disk again, dropping unsaved edits and the
        undo history (it changed on disk and nothing here was edited)."""
        ann = self._annotations
        if ann is None:
            return
        from profannotate.core.annotation.parser import parse_label_file

        self._clear_diff()
        self._deselect()
        self._label_stat = label_key(ann.label_path, 0)[1:]
        fresh = parse_label_file(ann.image_path, ann.label_path, self._num_keypoints)
        fresh.is_corrupted = ann.is_corrupted
        self.prefetcher.forget_label(ann.image_path)
        self._annotations = fresh
        self._dirty = False
        self._undo.clear()
        self._rebuild_overlays()
        self._update_border()

    def find_violations(self) -> list[int]:
        """Instances with keypoints or mask points outside their bbox. The same
        check gates Ctrl+S and the autosave on navigation."""
        return self._validate_annotations()

    def show_violations(self, violations: list[int]) -> None:
        self._mark_violations(violations)
        count = len(violations)
        noun = "One entity has" if count == 1 else f"{count} entities have"
        self._show_persistent_warning(
            f"{noun} annotation points outside their bounding box, Annotator. "
            "Correct the violations before we can commit this to disk."
        )

    def set_annotations(self, ann: ImageAnnotations) -> None:
        self._annotations = ann
        # The new annotations may have fewer instances than the old ones;
        # a stale index would crash every handler that does instances[sel].
        if self._selected_instance is not None and self._selected_instance >= len(ann.instances):
            self._deselect()
        self._rebuild_overlays()
        self._update_border()
        self.annotations_changed.emit(ann)

    def set_visible_modalities(self, modalities: set[Modality]) -> None:
        self._visible_modalities = modalities
        self._apply_selection_visibility()

    def set_nav_label(self, current: int, total: int) -> None:
        """The navigation strip shows it (position_changed)."""
        self.position_changed.emit(current, total)

    def draw_mode(self) -> str:
        """The active draw mode ("" for none)."""
        return self._active_draw_mode or ""

    def toggle_draw_mode(self, mode: str) -> None:
        """What B / K / S do; the tool strip calls it too."""
        if self._annotations is None:
            return
        self._toggle_draw_mode(mode)
        self._view.setFocus(Qt.FocusReason.OtherFocusReason)

    def request_auto_annotate(self) -> None:
        self.auto_annotate_triggered.emit()

    def select_instance(self, idx: int) -> None:
        """Select instance `idx` as a click on it would (Instances tab)."""
        if self._annotations is None or not 0 <= idx < len(self._annotations.instances):
            return
        self._selected_kpt_idx = None
        self._selected_pt_idx = None
        self._select_instance(idx)
        self.instance_selected.emit(self._annotations, idx)
        self._view.setFocus(Qt.FocusReason.OtherFocusReason)

    def _set_banner(self, text: str) -> None:
        self._draw_mode_label.setText(text)
        self._position_overlays()

    def _on_empty_action(self, action: str) -> None:
        if action == "open":
            self.open_dataset_requested.emit()
        elif action == "create":
            self.create_dataset_requested.emit()

    def _position_overlays(self) -> None:
        viewport = self._view.viewport()
        self.empty_state.setGeometry(viewport.rect())
        label = self._draw_mode_label
        label.adjustSize()
        label.move(max(0, viewport.width() - label.width() - 10), 8)

    def show_diff(
        self,
        old: list[Annotation],
        new: list[Annotation],
        *,
        old_tag: str = "OLD",
        new_tag: str = "NEW",
        banner: str = _DIFF_BANNER,
    ) -> None:
        """Draw `new` over `old` (the canvas's own overlays dim). Enter makes
        `new` the canvas's annotations, as one undoable step; Esc closes it.
        Auto-annotation previews its result this way, History a committed
        version and the conflict resolver the other side's label."""
        self._clear_diff()
        self._diff_item = DiffOverlay(
            old,
            new,
            self._img_w,
            self._img_h,
            active_kpt_names=self._active_kpt_names,
            old_tag=old_tag,
            new_tag=new_tag,
        )
        self._diff_item.setZValue(10)  # always above bbox/seg/kpt overlays
        self._scene.addItem(self._diff_item)
        # Dim the existing overlays so the diff reads clearly on top.
        for item in self._bbox_items + self._kpt_items + self._seg_items:
            item.setOpacity(0.25)
        self._set_banner(banner)
        set_state(self._draw_mode_label, "state", "diff")
        self._draw_mode_label.show()
        # Reclaim focus — after _set_loading(False) re-enables the canvas,
        # tab-order focus lands on the first top-bar button instead of the
        # view, so Enter would activate it instead of accepting the diff.
        self._view.setFocus(Qt.FocusReason.OtherFocusReason)

    def has_diff(self) -> bool:
        return self._diff_item is not None

    def accept_diff(self) -> None:
        if self._diff_item is not None:
            self._undo.push(self._annotations)
            self._annotations.instances = copy.deepcopy(self._diff_item.new_annotations)
            self._clear_diff()
            self._rebuild_overlays()
            # Deselect first so instance_deselected fires before we re-select
            self._deselect()
            self._mark_dirty()
            # Select first instance and force JSON panel update
            if self._annotations.instances:
                self._select_instance(0)
                self.instance_selected.emit(self._annotations, 0)
            self._restore_mode_label()

    def reject_diff(self) -> None:
        self._clear_diff()
        self._restore_mode_label()

    def _restore_mode_label(self) -> None:
        """The banner shows the draw mode again once a diff is closed."""
        set_state(self._draw_mode_label, "state", "")
        if self._active_draw_mode == "kpts":
            self._update_kpt_mode_label()
        elif self._active_draw_mode:
            self._set_banner(f"[ {self._active_draw_mode.upper()} MODE ]")
        else:
            self._draw_mode_label.hide()

    # ── Image loading ─────────────────────────────────────────────────────────

    def _decode_cap(self) -> int:
        """Decode at up to ~2x the screen's long side (JPEG draft mode):
        invisible at normal zoom, and huge photos stop costing seconds of
        decode and 70+ MB each on weak CPUs."""
        from profannotate.utils.ui_scaling import screen_for

        screen = screen_for(self)
        return 2 * max(screen.width, screen.height)

    def _on_frame_ready(self, path: str, img, label) -> None:
        if self._pending is not None and self._pending[0].image_path == path:
            self._show_frame(img, label)

    def _on_frame_failed(self, path: str) -> None:
        if self._pending is not None and self._pending[0].image_path == path:
            self._pending = None
            self._on_image_failed()

    def _show_frame(self, img, label) -> None:
        """Paint the pending entry: `img` is its decoded QImage, `label` its
        parsed label `(key, annotations)` when the prefetcher had a current
        one (else it is read here)."""
        entry, unsaved = self._pending
        self._pending = None
        if unsaved is not None:
            ann, dirty = unsaved, True
            stat = label_key(entry.label_path, 0)[1:]
        elif label is not None:
            ann, dirty = label[1], False
            stat = tuple(label[0][1:])  # the stat taken before it was parsed
        else:
            from profannotate.core.annotation.parser import parse_label_file

            stat = label_key(entry.label_path, 0)[1:]
            ann = parse_label_file(entry.image_path, entry.label_path, self._num_keypoints)
            dirty = False
        self._pending_stat = stat
        self._pending_ann = ann
        self._pending_dirty = dirty
        self._on_image_loaded(QPixmap.fromImage(img), img.width(), img.height())

    def _on_image_loaded(self, pixmap, w: int, h: int) -> None:
        self._img_w = w
        self._img_h = h
        self._bbox_items.clear()
        self._kpt_items.clear()
        self._seg_items.clear()
        self._bbox_inst_map.clear()
        self._kpt_inst_map.clear()
        self._seg_inst_map.clear()
        self._diff_item = None
        self._seg_preview_item = None
        self._scene.clear()

        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._pixmap_item.setZValue(0)
        self.empty_state.hide()
        self._scene.setSceneRect(QRectF(0, 0, w, h))
        self._view.fitInView(QRectF(0, 0, w, h), Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom = 1.0

        self._annotations = self._pending_ann
        self._label_stat = getattr(self, "_pending_stat", None)
        self._selected_instance = None
        self._selected_kpt_idx = None
        self._selected_pt_idx = None
        self._dragging = False
        self._drag_type = None
        self._init_tools()
        self._rebuild_overlays()
        self._dirty = getattr(self, "_pending_dirty", False)
        self._pending_dirty = False
        self._update_border()
        self._undo.clear()
        self.instance_deselected.emit()

        ann = self._annotations
        self.image_loaded.emit(ann.image_path, w, h, ann.is_corrupted, ann.is_annotated())

    def _on_image_failed(self) -> None:
        self._set_border("unannotated")

    # ── Tools ─────────────────────────────────────────────────────────────────

    def _init_tools(self) -> None:
        self._bbox_tool = BBoxTool(self._scene, self._img_w, self._img_h, self._on_bbox_drawn)
        # Keypoint tool only exists for keypoint datasets (N > 0). A keypoint-free
        # dataset (bbox-only / bbox+seg) leaves it None so keypoint mode can't be
        # entered and no phantom keypoints can be placed.
        if self._num_keypoints > 0:
            self._kpt_tool = KeypointTool(
                self._scene,
                self._img_w,
                self._img_h,
                self._on_keypoint_placed,
                active_kpt_names=self._active_kpt_names,
            )
        else:
            self._kpt_tool = None
        self._seg_tool = SegmentationTool(
            self._scene, self._img_w, self._img_h, self._on_seg_closed
        )

    # ── Overlays ──────────────────────────────────────────────────────────────

    def _rebuild_overlays(self) -> None:
        scene = self._scene
        # Avoid the temporary list allocation from `a + b + c`.
        for item in self._bbox_items:
            scene.removeItem(item)
        for item in self._kpt_items:
            scene.removeItem(item)
        for item in self._seg_items:
            scene.removeItem(item)
        self._bbox_items.clear()
        self._kpt_items.clear()
        self._seg_items.clear()
        self._bbox_inst_map.clear()
        self._kpt_inst_map.clear()
        self._seg_inst_map.clear()

        if not self._annotations:
            return

        sel = self._selected_instance
        iw, ih = self._img_w, self._img_h
        akn = self._active_kpt_names
        for i, inst in enumerate(self._annotations.instances):
            if inst.has_bbox():
                item = BBoxOverlay(inst.bbox, iw, ih, inst.class_id, i)
                item.setZValue(1)
                item.set_selected(i == sel)
                scene.addItem(item)
                self._bbox_items.append(item)
                self._bbox_inst_map.append(i)
            if inst.has_keypoints():
                item = KeypointOverlay(
                    inst.keypoints,
                    iw,
                    ih,
                    i,
                    active_kpt_names=akn,
                )
                item.setZValue(2)
                scene.addItem(item)
                self._kpt_items.append(item)
                self._kpt_inst_map.append(i)
            if inst.has_mask():
                item = SegmentationOverlay(inst.mask, iw, ih, i)
                item.setZValue(1)
                scene.addItem(item)
                self._seg_items.append(item)
                self._seg_inst_map.append(i)

        self._apply_selection_visibility()
        if getattr(self, "_violation_active", False):
            violations = self._validate_annotations()
            self._mark_violations(violations)

    def _apply_selection_visibility(self) -> None:
        sel = self._selected_instance
        # Hoist the modality-membership checks out of the loops — previously
        # recomputed once per overlay item (3*N set lookups per call).
        vis = self._visible_modalities
        bbox_on = Modality.BBOX in vis
        kpt_on = Modality.KEYPOINTS in vis
        seg_on = Modality.SEGMENTATION in vis
        if sel is None:
            for item in self._bbox_items:
                item.setVisible(bbox_on)
            for item in self._kpt_items:
                item.setVisible(kpt_on)
            for item in self._seg_items:
                item.setVisible(seg_on)
        else:
            bb_map = self._bbox_inst_map
            kp_map = self._kpt_inst_map
            sg_map = self._seg_inst_map
            for j, item in enumerate(self._bbox_items):
                item.setVisible(bbox_on and bb_map[j] == sel)
            for j, item in enumerate(self._kpt_items):
                item.setVisible(kpt_on and kp_map[j] == sel)
            for j, item in enumerate(self._seg_items):
                item.setVisible(seg_on and sg_map[j] == sel)

    def _refresh_instance_overlays(self, inst_idx: int) -> None:
        if self._annotations is None:
            return
        inst = self._annotations.instances[inst_idx]
        for j, item in enumerate(self._bbox_items):
            if self._bbox_inst_map[j] == inst_idx and inst.bbox:
                item.update_bbox(inst.bbox)
        for j, item in enumerate(self._kpt_items):
            if self._kpt_inst_map[j] == inst_idx and inst.keypoints:
                item.update_keypoints(inst.keypoints)
                if self._drag_type == "kpt":
                    item.select_keypoint(self._selected_kpt_idx)
        for j, item in enumerate(self._seg_items):
            if self._seg_inst_map[j] == inst_idx and inst.mask:
                item.update_mask(inst.mask)
                if self._drag_type == "seg":
                    item.select_point(self._selected_pt_idx)

    def _clear_diff(self) -> None:
        if self._diff_item is not None:
            self._scene.removeItem(self._diff_item)
            self._diff_item = None
            for item in self._bbox_items + self._kpt_items + self._seg_items:
                item.setOpacity(1.0)

    def _update_kpt_mode_label(self) -> None:
        if self._active_draw_mode == "kpts" and self._kpt_tool:
            self._set_banner("[ KPTS MODE ]")
            self._refresh_kpt_cursor()

    def _refresh_kpt_cursor(self) -> None:
        if self._active_draw_mode != "kpts" or self._kpt_tool is None:
            return
        from profannotate.ui.drawing.keypoint_tool import _build_dot_cursor

        label = f"{self._kpt_tool._current_idx:02d} · {self._kpt_tool.current_name()}"
        viewport = self._view.viewport()
        viewport.unsetCursor()
        viewport.setCursor(_build_dot_cursor(label))

    def _create_seg_preview(self) -> None:
        if self._seg_preview_item is not None:
            self._scene.removeItem(self._seg_preview_item)
        self._seg_preview_item = SegmentationOverlay(
            SegmentationMask(), self._img_w, self._img_h, is_drawing=True
        )
        self._seg_preview_item.setZValue(3)
        self._scene.addItem(self._seg_preview_item)

    def _remove_seg_preview(self) -> None:
        if self._seg_preview_item is not None:
            self._scene.removeItem(self._seg_preview_item)
            self._seg_preview_item = None

    def _update_seg_preview(self) -> None:
        if self._seg_preview_item is None or self._seg_tool is None:
            return
        pts = self._seg_tool.in_progress_points
        mask = SegmentationMask(points=[(px / self._img_w, py / self._img_h) for px, py in pts])
        self._seg_preview_item.update_mask(mask)

    # ── Warning popups ────────────────────────────────────────────────────────

    def _show_warning(self, msg: str) -> None:
        """Surface a transient annotation error as a proper popup, Annotator.
        Replaces the older inline draw-mode flash."""
        from profannotate.ui.dialogs.error_dialog import ErrorDialog

        # Pick a sensible top-level parent so the popup centers on the window.
        ErrorDialog(msg, parent=self.window()).exec()

    # ── Border / dirty ────────────────────────────────────────────────────────

    def _set_border(self, state: str) -> None:
        self.setProperty("border_state", state)
        self.style().unpolish(self)
        self.style().polish(self)

    def _update_border(self) -> None:
        if self._annotations is None:
            self._set_border("unannotated")
        elif self._dirty:
            self._set_border("unsaved")
        elif self._annotations.is_annotated():
            self._set_border("annotated")
        else:
            self._set_border("unannotated")

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._set_border("unsaved")
        if self._annotations:
            self.annotations_changed.emit(self._annotations)

    def _validate_annotations(self) -> list[int]:
        if not self._annotations:
            return []
        violating: list[int] = []
        for i, inst in enumerate(self._annotations.instances):
            if not inst.has_bbox():
                continue
            x1, y1, x2, y2 = inst.bbox.to_xyxy(self._img_w, self._img_h)
            violated = False

            if inst.has_keypoints():
                for kp in inst.keypoints:
                    if kp is None or (kp.x == 0 and kp.y == 0 and kp.visibility == 0):
                        continue
                    px = kp.x * self._img_w
                    py = kp.y * self._img_h
                    if not (x1 <= px <= x2 and y1 <= py <= y2):
                        violated = True
                        break

            if not violated and inst.has_mask():
                for mx, my in inst.mask.points:
                    px = mx * self._img_w
                    py = my * self._img_h
                    if not (x1 <= px <= x2 and y1 <= py <= y2):
                        violated = True
                        break

            if violated:
                violating.append(i)
        return violating

    def _mark_violations(self, violating_indices: list[int]) -> None:
        indices_set = set(violating_indices)
        for j, item in enumerate(self._bbox_items):
            item.set_violated(self._bbox_inst_map[j] in indices_set)

    def _clear_violations(self) -> None:
        """Wipe the violation state — clears the red bbox highlights and
        resets the draw-mode label to its normal indicator."""
        self._violation_active = False
        for item in self._bbox_items:
            item.set_violated(False)
        set_state(self._draw_mode_label, "state", "")
        if self._active_draw_mode == "kpts":
            self._update_kpt_mode_label()
        elif self._active_draw_mode:
            self._set_banner(f"[ {self._active_draw_mode.upper()} MODE ]")
        else:
            self._draw_mode_label.hide()

    def _show_persistent_warning(self, msg: str) -> None:
        """Flag a violation that persists until corrected — the offending
        bboxes glow red and the Professor explains the issue in a popup."""
        from profannotate.ui.dialogs.error_dialog import ErrorDialog

        self._violation_active = True
        ErrorDialog(msg, parent=self.window()).exec()

    def save(self, validate: bool = True) -> bool:
        """Write the annotations to their label file (Ctrl+S). With
        `validate`, instances with points outside their bbox are shown and
        nothing is written. Returns True when the label was written."""
        if self._annotations is None:
            return False

        if validate:
            violations = self.find_violations()
            if violations:
                self.show_violations(violations)
                return False

        self._clear_violations()
        if not self.confirm_overwrite():
            return False
        from profannotate.core.annotation.writer import write_label_file

        if not write_label_file(self._annotations, self._num_keypoints):
            from profannotate.ui.dialogs.error_dialog import ErrorDialog

            ErrorDialog(
                "I could not commit this label to disk, Annotator.\n\n"
                "The dataset appears to be read-only. Move it to a writable "
                "location and try again — your work remains here, unsaved, until then.",
                parent=self.window(),
            ).exec()
            return False

        self._dirty = False
        self._undo.clear()
        self._update_border()
        self.prefetcher.forget_label(self._annotations.image_path)
        self._label_stat = label_key(self._annotations.label_path, 0)[1:]
        self.save_requested.emit(self._annotations)
        return True

    # ── Drawing callbacks ─────────────────────────────────────────────────────

    def _on_bbox_drawn(self, bbox: BBox, class_id: int) -> None:
        if self._annotations is None:
            return
        self._undo.push(self._annotations)
        self._annotations.add_instance(Annotation(class_id=class_id, bbox=bbox))
        new_idx = len(self._annotations.instances) - 1
        self._rebuild_overlays()
        self._select_instance(new_idx)
        self.instance_selected.emit(self._annotations, new_idx)
        self._mark_dirty()

    def _on_keypoint_placed(self, kpt_idx: int, kp: Keypoint) -> None:
        if self._annotations is None or self._selected_instance is None:
            return
        inst = self._annotations.instances[self._selected_instance]
        if inst.keypoints is None:
            inst.keypoints = [None] * self._num_keypoints
        # Pad up if the instance came from a file with fewer kpts than the dataset default.
        while len(inst.keypoints) <= kpt_idx:
            inst.keypoints.append(None)
        self._undo.push(self._annotations)
        inst.keypoints[kpt_idx] = kp
        self._rebuild_overlays()
        self._select_instance(self._selected_instance)
        self.instance_selected.emit(self._annotations, self._selected_instance)
        self._mark_dirty()
        self._update_kpt_mode_label()

    def _on_seg_closed(self, mask: SegmentationMask, class_id: int) -> None:
        if self._annotations is None or self._selected_instance is None:
            return
        inst = self._annotations.instances[self._selected_instance]
        self._undo.push(self._annotations)
        inst.mask = mask
        self._rebuild_overlays()
        self._select_instance(self._selected_instance)
        self.instance_selected.emit(self._annotations, self._selected_instance)
        self._mark_dirty()
        self._create_seg_preview()

    # ── Draw mode ─────────────────────────────────────────────────────────────

    def _activate_draw_mode(self, mode: str) -> None:
        if mode == "kpts" and (self._num_keypoints <= 0 or self._kpt_tool is None):
            self._show_warning("This dataset has no keypoints, Annotator — nothing to place here.")
            return
        if mode in ("kpts", "seg"):
            if (
                self._selected_instance is None
                or self._annotations is None
                or not self._annotations.instances[self._selected_instance].has_bbox()
            ):
                self._show_warning("A bounding box must be drawn and selected first, Annotator.")
                return

        self._deactivate_all_tools()
        self._active_draw_mode = mode
        set_state(self._draw_mode_label, "state", "")
        self._draw_mode_label.show()

        if mode == "bbox" and self._bbox_tool:
            self._bbox_tool.activate()
            self._set_banner("[ BBOX MODE ]")
        elif mode == "kpts" and self._kpt_tool:
            self._kpt_tool.activate()
            self._update_kpt_mode_label()
        elif mode == "seg" and self._seg_tool:
            self._seg_tool.activate()
            self._set_banner("[ SEG MODE ]")
            self._create_seg_preview()
        self.draw_mode_changed.emit(self._active_draw_mode or "")

    def _deactivate_all_tools(self) -> None:
        if self._bbox_tool:
            self._bbox_tool.deactivate()
        if self._kpt_tool:
            self._kpt_tool.deactivate()
        if self._seg_tool:
            self._seg_tool.deactivate()
        self._remove_seg_preview()
        self._active_draw_mode = None
        set_state(self._draw_mode_label, "state", "")
        self._draw_mode_label.hide()
        self._view.viewport().unsetCursor()
        self.draw_mode_changed.emit("")

    def _toggle_draw_mode(self, mode: str) -> None:
        if self._active_draw_mode == mode:
            self._deactivate_all_tools()
        else:
            self._activate_draw_mode(mode)

    # ── Selection ─────────────────────────────────────────────────────────────

    def _select_instance(self, inst_idx: int) -> None:
        for item in self._kpt_items:
            item.select_keypoint(None)
        for item in self._seg_items:
            item.select_point(None)
        for j, item in enumerate(self._bbox_items):
            item.set_selected(self._bbox_inst_map[j] == inst_idx)
        self._selected_instance = inst_idx
        self._apply_selection_visibility()

    def _deselect(self) -> None:
        self._selected_instance = None
        self._selected_kpt_idx = None
        self._selected_pt_idx = None
        self._dragging = False
        self._drag_type = None
        for item in self._bbox_items:
            item.set_selected(False)
        for item in self._kpt_items:
            item.select_keypoint(None)
        for item in self._seg_items:
            item.select_point(None)
        self._apply_selection_visibility()
        self.instance_deselected.emit()

    # ── Bbox-bounds check ─────────────────────────────────────────────────────

    def _point_inside_selected_bbox(self, scene_pos: QPointF) -> bool:
        if self._selected_instance is None or self._annotations is None:
            return True
        inst = self._annotations.instances[self._selected_instance]
        if not inst.has_bbox():
            return True
        x1, y1, x2, y2 = inst.bbox.to_xyxy(self._img_w, self._img_h)
        eps = 1.0
        return (x1 - eps) <= scene_pos.x() <= (x2 + eps) and (y1 - eps) <= scene_pos.y() <= (
            y2 + eps
        )

    # ── Undo ──────────────────────────────────────────────────────────────────

    def undo(self) -> bool:
        """Step back one edit (Ctrl+Z); the undone state can be redone."""
        if self._annotations is None:
            return False
        state = self._undo.undo(self._annotations)
        if state is not None:
            self._restore_state(state)
        elif self._active_draw_mode == "seg":
            self._create_seg_preview()
        return state is not None

    def redo(self) -> bool:
        """Re-apply the last undone edit (Ctrl+Shift+Z)."""
        if self._annotations is None:
            return False
        state = self._undo.redo(self._annotations)
        if state is not None:
            self._restore_state(state)
        return state is not None

    def _restore_state(self, state: ImageAnnotations) -> None:
        self._annotations = state
        self._selected_instance = None
        self._selected_kpt_idx = None
        self._selected_pt_idx = None
        self._dragging = False
        self._drag_type = None
        self._drag_undo_pushed = False
        self._bbox_drag_handle = HANDLE_NONE
        self._bbox_drag_orig = None
        self._bbox_kpts_orig = None
        self._bbox_seg_orig = None
        self._bbox_drag_scene_orig = None
        self._violation_active = False

        self._rebuild_overlays()
        self._mark_dirty()
        self.instance_deselected.emit()

        if self._active_draw_mode == "kpts" and self._kpt_tool and self._annotations.instances:
            inst = self._annotations.instances[0]
            if inst.keypoints:
                next_idx = next(
                    (
                        i
                        for i, kp in enumerate(inst.keypoints)
                        if kp is None or (kp.x == 0 and kp.y == 0)
                    ),
                    0,
                )
                self._kpt_tool._current_idx = next_idx
                self._update_kpt_mode_label()

        if self._active_draw_mode == "seg":
            self._create_seg_preview()

    # ── Event handling ────────────────────────────────────────────────────────

    def eventFilter(self, obj, event) -> bool:
        is_viewport = obj is self._view.viewport()
        is_view = obj is self._view
        if is_viewport or is_view:
            t = event.type()
            if t == QEvent.Type.Resize and is_viewport:
                self._position_overlays()
            if t == QEvent.Type.Wheel and is_viewport:
                self._handle_wheel(event)
                return True
            if t == QEvent.Type.KeyPress:
                if self._handle_key(event):
                    return True
            if is_viewport:
                if t == QEvent.Type.MouseButtonDblClick:
                    if self._handle_double_click(event):
                        return True
                if t == QEvent.Type.MouseButtonPress:
                    self._handle_mouse_press(event)
                if t == QEvent.Type.MouseMove:
                    self._handle_mouse_move(event)
                if t == QEvent.Type.MouseButtonRelease:
                    self._handle_mouse_release(event)
        return super().eventFilter(obj, event)

    def _handle_wheel(self, event) -> None:
        delta = event.angleDelta().y()
        factor = CANVAS_SCROLL_SENSITIVITY if delta > 0 else 1.0 / CANVAS_SCROLL_SENSITIVITY
        nz = self._zoom * factor
        if CANVAS_ZOOM_MIN <= nz <= CANVAS_ZOOM_MAX:
            self._zoom = nz
            self._view.scale(factor, factor)

    def _handle_key(self, event: QKeyEvent) -> bool:
        """Canvas keys come from the shortcut registry (config/shortcuts.py)."""
        actions = SC.canvas_actions(event)
        if not actions:
            return False
        # A selected point takes the arrow keys before navigation does.
        if "edit.nudge" in actions and (
            self._selected_kpt_idx is not None or self._selected_pt_idx is not None
        ):
            return self._nudge(event.key())
        for action in actions:
            if action != "edit.nudge" and self._run_key_action(action):
                return True
        return False

    def _run_key_action(self, action: str) -> bool:  # noqa: C901
        if action == "annotate.auto":
            self.auto_annotate_triggered.emit()
        elif action == "edit.undo":
            if self._active_draw_mode == "seg" and self._seg_tool and self._seg_tool.point_count > 0:
                self._seg_tool.undo_last_point()
                self._update_seg_preview()
            else:
                self.undo_requested.emit()
        elif action == "edit.redo":
            self.redo_requested.emit()
        elif action == "diff.accept":
            if self._diff_item is None:
                return False
            self.accept_diff()
        elif action == "edit.escape":
            if self._diff_item is not None:
                self.reject_diff()
            elif self._active_draw_mode:
                self._deactivate_all_tools()
            else:
                self._deselect()
            self._view.setFocus()
        elif action == "draw.bbox":
            self._toggle_draw_mode("bbox")
        elif action == "draw.kpts":
            self._toggle_draw_mode("kpts")
        elif action == "draw.seg":
            self._toggle_draw_mode("seg")
        elif action == "nav.next":
            self.navigate_next.emit()
        elif action == "nav.prev":
            self.navigate_prev.emit()
        elif action == "collab.next_todo":
            self.next_todo_requested.emit()
        elif action == "edit.delete":
            return self._delete_selected()
        else:
            return False
        return True

    def _handle_double_click(self, event: QMouseEvent) -> bool:
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        if self._active_draw_mode == "seg" and self._seg_tool:
            scene_pos = _to_scene(self._view, event)
            if self._seg_tool.double_click(scene_pos):
                self._remove_seg_preview()
                return True
        return False

    def _handle_mouse_press(self, event: QMouseEvent) -> None:
        # Right-click in kpt mode skips the current keypoint
        if event.button() == Qt.MouseButton.RightButton:
            if self._active_draw_mode == "kpts" and self._kpt_tool:
                self._kpt_tool.skip()
                self._update_kpt_mode_label()
            return

        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_origin = event.position()
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        scene_pos = _to_scene(self._view, event)

        if self._active_draw_mode == "bbox" and self._bbox_tool:
            self._bbox_tool.mouse_press(scene_pos)
        elif self._active_draw_mode == "kpts" and self._kpt_tool:
            if not self._point_inside_selected_bbox(scene_pos):
                self._show_warning("Keypoints must lie within the bounding box, Annotator.")
                return
            self._kpt_tool.mouse_press(scene_pos)
        elif self._active_draw_mode == "seg" and self._seg_tool:
            if not self._point_inside_selected_bbox(scene_pos):
                self._show_warning(
                    "Segmentation points must lie within the bounding box, Annotator."
                )
                return
            self._seg_tool.mouse_press(scene_pos)
            self._update_seg_preview()
        else:
            self._try_select_and_start_drag(scene_pos)

    def _handle_mouse_move(self, event: QMouseEvent) -> None:
        if self._panning and self._pan_origin is not None:
            delta = event.position() - self._pan_origin
            self._pan_origin = event.position()
            self._view.horizontalScrollBar().setValue(
                self._view.horizontalScrollBar().value() - int(delta.x())
            )
            self._view.verticalScrollBar().setValue(
                self._view.verticalScrollBar().value() - int(delta.y())
            )
            return

        scene_pos = _to_scene(self._view, event)

        if self._active_draw_mode == "bbox" and self._bbox_tool:
            self._bbox_tool.mouse_move(scene_pos)
            return
        if self._active_draw_mode == "kpts" and self._kpt_tool:
            self._kpt_tool.set_zoom(self._zoom)
            self._kpt_tool.mouse_move(scene_pos)
            return
        if self._active_draw_mode == "seg" and self._seg_tool:
            self._seg_tool.mouse_move(scene_pos)
            return

        if self._dragging and self._annotations:
            self._drag_move(scene_pos)

    def _handle_mouse_release(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = False
            self._pan_origin = None
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return

        scene_pos = _to_scene(self._view, event)

        if self._active_draw_mode == "bbox" and self._bbox_tool:
            self._bbox_tool.mouse_release(scene_pos)
        elif self._active_draw_mode == "kpts" and self._kpt_tool:
            self._kpt_tool.mouse_release(scene_pos)
        elif self._active_draw_mode == "seg" and self._seg_tool:
            self._seg_tool.mouse_release(scene_pos)
        elif self._dragging:
            self._dragging = False
            self._drag_type = None
            self._drag_undo_pushed = False
            self._bbox_drag_handle = HANDLE_NONE
            if self._annotations:
                self._mark_dirty()
                if self._selected_instance is not None:
                    self.instance_selected.emit(self._annotations, self._selected_instance)

    # ── Select + drag ─────────────────────────────────────────────────────────

    def _try_select_and_start_drag(self, scene_pos: QPointF) -> None:
        if self._annotations is None:
            return

        for j, item in enumerate(self._kpt_items):
            if not item.isVisible():
                continue
            kpt_idx = item.hit_test_keypoint(scene_pos, self._zoom)
            if kpt_idx is not None:
                inst_idx = self._kpt_inst_map[j]
                self._select_instance(inst_idx)
                self._selected_kpt_idx = kpt_idx
                self._selected_pt_idx = None
                item.select_keypoint(kpt_idx)
                self._dragging = True
                self._drag_type = "kpt"
                self._drag_undo_pushed = False
                self.instance_selected.emit(self._annotations, inst_idx)
                return

        for j, item in enumerate(self._seg_items):
            if not item.isVisible():
                continue
            pt_idx = item.hit_test_point(scene_pos, self._zoom)
            if pt_idx is not None:
                inst_idx = self._seg_inst_map[j]
                self._select_instance(inst_idx)
                self._selected_pt_idx = pt_idx
                self._selected_kpt_idx = None
                item.select_point(pt_idx)
                self._dragging = True
                self._drag_type = "seg"
                self._drag_undo_pushed = False
                self.instance_selected.emit(self._annotations, inst_idx)
                return

        if self._selected_instance is not None:
            for j, item in enumerate(self._bbox_items):
                if self._bbox_inst_map[j] == self._selected_instance:
                    handle = item.hit_test_handle(scene_pos)
                    if handle not in (HANDLE_NONE, HANDLE_MOVE):
                        self._start_bbox_drag(handle, scene_pos)
                        return
                    break

        if self._selected_instance is not None:
            for j, item in enumerate(self._bbox_items):
                if self._bbox_inst_map[j] == self._selected_instance:
                    if item.hit_test_handle(scene_pos) == HANDLE_MOVE:
                        self._start_bbox_drag(HANDLE_MOVE, scene_pos)
                        return
                    break

        for j, item in enumerate(self._bbox_items):
            if not item.isVisible():
                continue
            if item._rect.contains(scene_pos):
                inst_idx = self._bbox_inst_map[j]
                self._select_instance(inst_idx)
                self._selected_kpt_idx = None
                self._selected_pt_idx = None
                self.instance_selected.emit(self._annotations, inst_idx)
                return

        self._deselect()

    def _start_bbox_drag(self, handle: int, scene_pos: QPointF) -> None:
        if self._annotations is None or self._selected_instance is None:
            return
        inst = self._annotations.instances[self._selected_instance]
        self._drag_type = "bbox"
        self._bbox_drag_handle = handle
        self._bbox_drag_orig = copy.deepcopy(inst.bbox)
        self._bbox_kpts_orig = copy.deepcopy(inst.keypoints) if inst.keypoints else None
        self._bbox_seg_orig = copy.deepcopy(inst.mask) if inst.mask else None
        self._bbox_drag_scene_orig = scene_pos
        self._dragging = True
        self._drag_undo_pushed = False

    def _drag_move(self, scene_pos: QPointF) -> None:
        if self._annotations is None or self._selected_instance is None:
            return
        inst = self._annotations.instances[self._selected_instance]

        if self._drag_type == "kpt" and self._selected_kpt_idx is not None:
            if not (inst.keypoints and self._selected_kpt_idx < len(inst.keypoints)):
                return
            if not self._drag_undo_pushed:
                self._undo.push(self._annotations)
                self._drag_undo_pushed = True
            kp = inst.keypoints[self._selected_kpt_idx]
            vis = kp.visibility if kp is not None else 2
            clamped = self._clamp_to_instance_bbox(scene_pos, self._selected_instance)
            inst.keypoints[self._selected_kpt_idx] = Keypoint.from_pixel(
                clamped.x(), clamped.y(), self._img_w, self._img_h, vis
            )
            self._refresh_instance_overlays(self._selected_instance)

        elif self._drag_type == "seg" and self._selected_pt_idx is not None:
            if not (inst.mask and self._selected_pt_idx < len(inst.mask.points)):
                return
            if not self._drag_undo_pushed:
                self._undo.push(self._annotations)
                self._drag_undo_pushed = True
            clamped = self._clamp_to_instance_bbox(scene_pos, self._selected_instance)
            nx = max(0.0, min(1.0, clamped.x() / self._img_w))
            ny = max(0.0, min(1.0, clamped.y() / self._img_h))
            inst.mask.update_point(self._selected_pt_idx, nx, ny)
            self._refresh_instance_overlays(self._selected_instance)

        elif self._drag_type == "bbox" and self._bbox_drag_orig is not None:
            if not self._drag_undo_pushed:
                self._undo.push(self._annotations)
                self._drag_undo_pushed = True
            self._drag_move_bbox(scene_pos, inst)

    def _clamp_to_instance_bbox(self, scene_pos: QPointF, inst_idx: int) -> QPointF:
        if self._annotations is None:
            return scene_pos
        inst = self._annotations.instances[inst_idx]
        if not inst.has_bbox():
            return scene_pos
        x1, y1, x2, y2 = inst.bbox.to_xyxy(self._img_w, self._img_h)
        return QPointF(
            max(x1, min(x2, scene_pos.x())),
            max(y1, min(y2, scene_pos.y())),
        )

    def _drag_move_bbox(self, scene_pos: QPointF, inst: Annotation) -> None:
        orig = self._bbox_drag_orig
        ox1, oy1, ox2, oy2 = orig.to_xyxy(self._img_w, self._img_h)
        tdx = scene_pos.x() - self._bbox_drag_scene_orig.x()
        tdy = scene_pos.y() - self._bbox_drag_scene_orig.y()
        nx1, ny1, nx2, ny2 = ox1, oy1, ox2, oy2
        h = self._bbox_drag_handle
        W, H = float(self._img_w), float(self._img_h)

        if h == HANDLE_MOVE:
            nx1 = ox1 + tdx
            ny1 = oy1 + tdy
            nx2 = ox2 + tdx
            ny2 = oy2 + tdy
            if nx1 < 0:
                shift = -nx1
                nx1 += shift
                nx2 += shift
            if ny1 < 0:
                shift = -ny1
                ny1 += shift
                ny2 += shift
            if nx2 > W:
                shift = nx2 - W
                nx1 -= shift
                nx2 -= shift
            if ny2 > H:
                shift = ny2 - H
                ny1 -= shift
                ny2 -= shift
        else:
            min_size = 4.0
            if h in (HANDLE_TL, HANDLE_ML, HANDLE_BL):
                nx1 = min(ox2 - min_size, ox1 + tdx)
            if h in (HANDLE_TR, HANDLE_MR, HANDLE_BR):
                nx2 = max(ox1 + min_size, ox2 + tdx)
            if h in (HANDLE_TL, HANDLE_TC, HANDLE_TR):
                ny1 = min(oy2 - min_size, oy1 + tdy)
            if h in (HANDLE_BL, HANDLE_BC, HANDLE_BR):
                ny2 = max(oy1 + min_size, oy2 + tdy)
            nx1 = max(0.0, nx1)
            ny1 = max(0.0, ny1)
            nx2 = min(W, nx2)
            ny2 = min(H, ny2)

        inst.bbox = BBox.from_xyxy(nx1, ny1, nx2, ny2, self._img_w, self._img_h)
        self._refresh_instance_overlays(self._selected_instance)

    # ── Nudge / delete ────────────────────────────────────────────────────────

    def _nudge(self, key: int) -> bool:
        if self._annotations is None or self._selected_instance is None:
            return False
        inst = self._annotations.instances[self._selected_instance]

        if self._selected_kpt_idx is not None:
            if not (inst.keypoints and self._selected_kpt_idx < len(inst.keypoints)):
                return False
            kp = inst.keypoints[self._selected_kpt_idx]
            if kp is None:
                return False
            dx = dy = 0
            n = ARROW_KEY_NUDGE_PX
            if key == Qt.Key.Key_Up:
                dy = -n
            if key == Qt.Key.Key_Down:
                dy = n
            if key == Qt.Key.Key_Left:
                dx = -n
            if key == Qt.Key.Key_Right:
                dx = n
            self._undo.push(self._annotations)
            clamped = self._clamp_to_instance_bbox(
                QPointF(kp.x * self._img_w + dx, kp.y * self._img_h + dy),
                self._selected_instance,
            )
            inst.keypoints[self._selected_kpt_idx] = Keypoint.from_pixel(
                clamped.x(), clamped.y(), self._img_w, self._img_h, kp.visibility
            )
            self._refresh_instance_overlays(self._selected_instance)
            self._mark_dirty()
            return True

        if self._selected_pt_idx is not None:
            if not (inst.mask and self._selected_pt_idx < len(inst.mask.points)):
                return False
            x, y = inst.mask.points[self._selected_pt_idx]
            dx = dy = 0.0
            n = ARROW_KEY_NUDGE_PX / self._img_w
            if key == Qt.Key.Key_Up:
                dy = -n
            if key == Qt.Key.Key_Down:
                dy = n
            if key == Qt.Key.Key_Left:
                dx = -n
            if key == Qt.Key.Key_Right:
                dx = n
            self._undo.push(self._annotations)
            clamped = self._clamp_to_instance_bbox(
                QPointF((x + dx) * self._img_w, (y + dy) * self._img_h),
                self._selected_instance,
            )
            inst.mask.update_point(
                self._selected_pt_idx,
                max(0.0, min(1.0, clamped.x() / self._img_w)),
                max(0.0, min(1.0, clamped.y() / self._img_h)),
            )
            self._refresh_instance_overlays(self._selected_instance)
            self._mark_dirty()
            return True

        return False

    def _delete_selected(self) -> bool:
        if self._annotations is None or self._selected_instance is None:
            return False
        inst = self._annotations.instances[self._selected_instance]

        if self._selected_kpt_idx is not None:
            if inst.keypoints and self._selected_kpt_idx < len(inst.keypoints):
                self._undo.push(self._annotations)
                inst.keypoints[self._selected_kpt_idx] = Keypoint(0, 0, 0)
                self._refresh_instance_overlays(self._selected_instance)
                self._selected_kpt_idx = None
                self._mark_dirty()
                return True

        if self._selected_pt_idx is not None:
            if inst.mask:
                self._undo.push(self._annotations)
                inst.mask.remove_point(self._selected_pt_idx)
                self._refresh_instance_overlays(self._selected_instance)
                self._selected_pt_idx = None
                self._mark_dirty()
                return True

        from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog

        parts = []
        if inst.has_bbox():
            parts.append("bounding box")
        if inst.has_keypoints():
            parts.append("keypoints")
        if inst.has_mask():
            parts.append("segmentation mask")
        body = (
            "Annotator, you are about to permanently remove this annotation instance, "
            "which contains:\n• "
            + "\n• ".join(parts)
            + "\n\nThis action will be added to the undo stack, but proceed with care."
        )
        dlg = ConfirmDialog(
            "Remove Annotation Instance?",
            body,
            "> Yes, remove it",
            "No, keep it",
            parent=self.window(),  # parentless, it opened as its own tile in Hyprland
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return False
        self._undo.push(self._annotations)
        self._annotations.remove_instance(self._selected_instance)
        self._deselect()
        self._rebuild_overlays()
        self._mark_dirty()
        return True

"""
profannotate/ui/overlays/keypoint_overlay.py
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QGraphicsItem, QStyleOptionGraphicsItem, QWidget

from profannotate.config.constants import KEYPOINT_SNAP_RADIUS_PX
from profannotate.config.skeleton import connections_for, get_active_schema
from profannotate.core.annotation.models import Keypoint
from profannotate.utils.color import keypoint_color, skeleton_color, token_color

_KPT_RADIUS = 3.0
_SELECTED_RADIUS = 4.5


def _kpt_visible(kp) -> bool:
    return kp is not None and not (kp.x == 0 and kp.y == 0)


class KeypointOverlay(QGraphicsItem):
    def __init__(
        self,
        keypoints: list[Keypoint],
        img_w: int,
        img_h: int,
        instance_idx: int = 0,
        active_kpt_names: list[str] | None = None,
    ) -> None:
        super().__init__()
        self._keypoints = keypoints
        self._img_w = img_w
        self._img_h = img_h
        self._idx = instance_idx
        self._selected_kpt: int | None = None
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setAcceptHoverEvents(True)

        schema = get_active_schema()
        if active_kpt_names:
            self._kpt_names = active_kpt_names
            self._connections: list[tuple[int, int]] = connections_for(active_kpt_names)
        else:
            self._kpt_names = [schema.keypoint_names.get(i, str(i)) for i in range(len(keypoints))]
            self._connections = list(schema.connections)

    def boundingRect(self) -> QRectF:
        # Full image rect, not a tight box around the keypoints. The vertex dots
        # and labels are painted in DEVICE space (resetTransform), but Qt derives
        # the repaint/expose region from boundingRect in SCENE space. A tight box
        # maps to only a few device px when the view is fit-scaled < 1, so a
        # partial update() (e.g. select_keypoint) invalidates too small a region
        # and the device-space dot is clipped away until a full repaint. Covering
        # the whole image guarantees the marks are always inside the exposed
        # region. DiffOverlay does the same for the identical paint pattern.
        return QRectF(0, 0, self._img_w, self._img_h)

    def paint(
        self, painter: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None
    ) -> None:
        base_sk = skeleton_color(220)
        base_kp = keypoint_color()
        transform = painter.worldTransform()
        iw = self._img_w
        ih = self._img_h
        kpts = self._keypoints
        n_kp = len(kpts)
        selected = self._selected_kpt

        # Skeleton lines — only two alpha variants exist, so precompute both
        # pens once instead of a QColor per segment (~65 allocs/paint at 133
        # kpts). Cosmetic pens; the painter just switches between them.
        sk_full = QColor(base_sk)
        sk_full.setAlpha(220)
        sk_dim = QColor(base_sk)
        sk_dim.setAlpha(130)
        pen_full = QPen(sk_full, 1.2)
        pen_full.setCosmetic(True)
        pen_dim = QPen(sk_dim, 1.2)
        pen_dim.setCosmetic(True)
        for a, b in self._connections:
            if a >= n_kp or b >= n_kp:
                continue
            ka, kb = kpts[a], kpts[b]
            if not (_kpt_visible(ka) and _kpt_visible(kb)):
                continue
            painter.setPen(pen_full if (ka.visibility == 2 and kb.visibility == 2) else pen_dim)
            painter.drawLine(
                QPointF(ka.x * iw, ka.y * ih),
                QPointF(kb.x * iw, kb.y * ih),
            )

        # Keypoint dots — share the outline pen + label pen + label font.
        outline_pen = QPen(QColor(0, 0, 0, 180), 0.8)
        outline_pen.setCosmetic(True)
        label_pen = QPen(token_color("label_text"))
        label_pen.setCosmetic(True)
        label_font: QFont | None = None  # built lazily only if a dot is selected

        # Two brush variants (visible / uncertain) instead of a QColor+QBrush
        # per keypoint.
        kp_dim = QColor(base_kp)
        kp_dim.setAlpha(180)
        brush_full = QBrush(base_kp)
        brush_dim = QBrush(kp_dim)

        for i, kp in enumerate(kpts):
            if not _kpt_visible(kp):
                continue
            px, py = kp.x * iw, kp.y * ih
            screen = transform.map(QPointF(px, py))
            r = _SELECTED_RADIUS if i == selected else _KPT_RADIUS

            painter.save()
            painter.resetTransform()
            painter.setPen(outline_pen)
            painter.setBrush(brush_dim if kp.visibility == 1 else brush_full)
            painter.drawEllipse(screen, r, r)

            if i == selected:
                name = self._kpt_names[i] if i < len(self._kpt_names) else str(i)
                if label_font is None:
                    label_font = QFont()
                    label_font.setPointSizeF(8.5)
                painter.setFont(label_font)
                painter.setPen(label_pen)
                painter.drawText(screen + QPointF(r + 3, 4), f"{i:02d} {name}")
            painter.restore()

    def update_keypoints(self, keypoints: list[Keypoint]) -> None:
        self._keypoints = keypoints
        self.update()

    def select_keypoint(self, idx: int | None) -> None:
        self._selected_kpt = idx
        self.update()

    def hit_test_keypoint(self, scene_pos: QPointF, zoom: float = 1.0) -> int | None:
        radius = KEYPOINT_SNAP_RADIUS_PX / max(0.01, zoom)
        for i, kp in enumerate(self._keypoints):
            if not _kpt_visible(kp):
                continue
            dx = scene_pos.x() - kp.x * self._img_w
            dy = scene_pos.y() - kp.y * self._img_h
            if (dx * dx + dy * dy) ** 0.5 <= radius:
                return i
        return None

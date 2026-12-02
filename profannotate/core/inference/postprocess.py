"""
profannotate/core/inference/postprocess.py
Model output -> Annotation objects (normalised to the original image).

The head is `combined` [1, 4 + nc + nm + 3K, anchors] (box, class scores,
mask coefficients, keypoints) plus `proto` [1, nm, mh, mw] (mask prototypes);
docs/MODEL_CONTRACT.md has the full contract.

Steps: confidence filter, NMS (cv2.dnn.NMSBoxes), then for the kept boxes
only: keypoints (vectorised), masks (one matrix product for all of them,
contours on the box's own region of the image). The results match the
previous per-detection implementation (tests/inference/postprocess_reference
.py) value for value; tests/inference/test_postprocess.py checks it.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import cv2
import numpy as np

from profannotate.config.constants import (
    KEYPOINT_VIS_THRESHOLD,
    MODEL_CONF_THRESHOLD,
    MODEL_IOU_THRESHOLD,
)
from profannotate.core.annotation.models import Annotation, BBox, Keypoint, SegmentationMask

logger = logging.getLogger(__name__)

_NC = 1
_NM = 32


def postprocess(
    engine_output: dict[str, Any],
    orig_w: int,
    orig_h: int,
    conf_threshold: float = MODEL_CONF_THRESHOLD,
    iou_threshold: float = MODEL_IOU_THRESHOLD,
    *,
    with_masks: bool = True,
) -> list[Annotation]:
    """Annotations for one image. `with_masks=False` skips the mask decode
    (the most expensive step) when segmentation was not asked for."""
    raw = engine_output["raw"]
    input_shape = engine_output["input_shape"]
    input_h, input_w = input_shape[2], input_shape[3]
    # Head layout from model metadata (engine.run supplies these); the module
    # constants are only the bundled-model fallback.
    nc = engine_output.get("nc", _NC)
    nm = engine_output.get("nm", _NM)

    scale = min(input_w / orig_w, input_h / orig_h)
    pad_x = (input_w - orig_w * scale) / 2
    pad_y = (input_h - orig_h * scale) / 2

    combined_raw = next((o for o in raw if o.ndim == 3), None)
    proto_raw = next((o for o in raw if o.ndim == 4 and o.shape[1] == nm), None)
    if combined_raw is None:
        logger.warning("postprocess: no rank-3 combined output found")
        return []

    # Channels-first [C, anchors] as the model emits it: the score rows are
    # contiguous, and only the candidates above the threshold are gathered.
    head = combined_raw[0]
    k = engine_output.get("kpts")  # from the model contract, when known
    width = 4 + nc + nm + 3 * k if k else None
    if width is not None and head.shape[0] == width:
        pass
    elif (width is not None and head.shape[1] == width) or head.shape[0] >= head.shape[1]:
        head = head.T  # [anchors, C] layout (or more channels than anchors)
    # Columns 4..4+nc are per-class scores; max over them so nc>1 models
    # keep detections of every class.
    scores = head[4 : 4 + nc].max(axis=0)
    candidates = np.flatnonzero(scores >= conf_threshold)
    if candidates.size == 0:
        return []
    predictions = head[:, candidates].T  # (N, C)
    scores = scores[candidates]

    boxes_xyxy = _cxcywh_to_xyxy(predictions[:, :4])
    keep = _nms(boxes_xyxy, scores, iou_threshold)
    predictions = np.ascontiguousarray(predictions[keep])
    boxes_xyxy = boxes_xyxy[keep]
    n = len(predictions)

    kpt_offset = 4 + nc + nm
    # Derive the keypoint count from the model output width so the same code
    # handles any schema (19, 133, …): width = 4 + nc + nm + 3*K.
    num_keypoints = max(0, (predictions.shape[1] - kpt_offset) // 3)

    sx = scale * orig_w
    sy = scale * orig_h
    # Same float32 arithmetic, in the same order, as the per-detection code.
    box = predictions[:, :4]
    bcx = _unit((box[:, 0] - pad_x) / sx)
    bcy = _unit((box[:, 1] - pad_y) / sy)
    bw = _unit(box[:, 2] / sx)
    bh = _unit(box[:, 3] / sy)

    if num_keypoints:
        kpts = predictions[:, kpt_offset : kpt_offset + 3 * num_keypoints].reshape(
            n, num_keypoints, 3
        )
        kxs = _unit((kpts[:, :, 0] - pad_x) / sx).tolist()
        kys = _unit((kpts[:, :, 1] - pad_y) / sy).tolist()
        # The channel is a confidence in [0, 1]; bucket it into a YOLO
        # visibility flag (2 visible / 1 uncertain / 0 absent). Compared in
        # float64, as the scalar code did.
        conf = kpts[:, :, 2].astype(np.float64)
        vis = np.where(conf >= KEYPOINT_VIS_THRESHOLD, 2, np.where(conf > 0.0, 1, 0)).tolist()

    if with_masks:
        masks = _decode_masks(
            predictions, boxes_xyxy, proto_raw, nc, input_w, input_h, pad_x, pad_y, orig_w, orig_h
        )
    else:
        masks = [None] * n

    class_ids = np.argmax(predictions[:, 4 : 4 + nc], axis=1).tolist() if nc > 1 else [0] * n
    bcx, bcy, bw, bh = bcx.tolist(), bcy.tolist(), bw.tolist(), bh.tolist()
    annotations: list[Annotation] = []
    for i in range(n):
        keypoints = (
            [Keypoint(x, y, v) for x, y, v in zip(kxs[i], kys[i], vis[i])] if num_keypoints else []
        )
        annotations.append(
            Annotation(
                class_id=int(class_ids[i]),
                bbox=BBox(cx=bcx[i], cy=bcy[i], w=bw[i], h=bh[i]),
                keypoints=keypoints,
                mask=masks[i],
            )
        )
    return annotations


def _unit(values: np.ndarray) -> np.ndarray:
    """Clamp to [0, 1]; `+ 0.0` turns a -0.0 into 0.0 as max(0.0, …) did."""
    return np.clip(values, 0.0, 1.0) + 0.0


def _decode_masks(
    predictions, boxes_xyxy, proto_raw, nc, input_w, input_h, pad_x, pad_y, orig_w, orig_h
) -> list:
    n = len(predictions)
    if proto_raw is None or n == 0:
        return [None] * n
    proto = proto_raw[0]  # (NM, mH, mW)
    nm, mh, mw = proto.shape
    flat_proto = proto.reshape(nm, -1)
    coeffs = predictions[:, 4 + nc : 4 + nc + nm].astype(np.float32)

    # Letterbox padding to remove, and the unpadded size, as before.
    top = int(round(pad_y - 0.1))
    left = int(round(pad_x - 0.1))
    h_unpad = input_h - 2 * top
    w_unpad = input_w - 2 * left
    if h_unpad <= 0 or w_unpad <= 0:
        # An extreme aspect ratio leaves no image rows/columns at 640: the
        # old code crashed in cv2.resize here.
        return [None] * n
    # Output pixels per unpadded input pixel: sizes the search margin.
    margin_x = int(math.ceil(orig_w / max(1, w_unpad))) + 2
    margin_y = int(math.ceil(orig_h / max(1, h_unpad))) + 2

    out: list = []
    for i in range(n):
        # A row-by-matrix product per detection: bit-identical to the old
        # code (a single matrix product may round differently).
        mask_flat = coeffs[i] @ flat_proto
        mask_map = (1.0 / (1.0 + np.exp(-mask_flat))).reshape(mh, mw).astype(np.float32)
        mask_input = cv2.resize(mask_map, (input_w, input_h), interpolation=cv2.INTER_LINEAR)

        # Keep only the box (in input-image space): zero the rest in place.
        bx1, by1, bx2, by2 = boxes_xyxy[i]
        x1c, y1c = int(max(0, bx1)), int(max(0, by1))
        x2c, y2c = int(min(input_w, bx2)), int(min(input_h, by2))
        mask_input[:y1c] = 0
        mask_input[max(y1c, y2c) :] = 0
        mask_input[:, :x1c] = 0
        mask_input[:, max(x1c, x2c) :] = 0
        if x2c <= x1c or y2c <= y1c:
            out.append(None)
            continue

        crop = mask_input[top : top + h_unpad, left : left + w_unpad]
        mask_orig = cv2.resize(crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Only the box's neighbourhood can be non-zero: threshold and trace
        # contours there (findContours pads with zeros itself, so a region
        # holding every non-zero pixel gives the same contours).
        rx1 = max(0, int((x1c - left) * orig_w / max(1, w_unpad)) - margin_x)
        ry1 = max(0, int((y1c - top) * orig_h / max(1, h_unpad)) - margin_y)
        rx2 = min(orig_w, int(math.ceil((x2c - left) * orig_w / max(1, w_unpad))) + margin_x)
        ry2 = min(orig_h, int(math.ceil((y2c - top) * orig_h / max(1, h_unpad))) + margin_y)
        if rx2 <= rx1 or ry2 <= ry1:
            out.append(None)
            continue
        binary = cv2.compare(mask_orig[ry1:ry2, rx1:rx2], 0.5, cv2.CMP_GT)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS, offset=(rx1, ry1)
        )
        out.append(_polygon(contours, orig_w, orig_h))
    return out


def _polygon(contours, orig_w: int, orig_h: int) -> SegmentationMask | None:
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    # Small epsilon = many polygon points, preserving body shape
    epsilon = 0.001 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)
    if len(approx) < 3:
        return None
    pts = approx.reshape(-1, 2).tolist()
    return SegmentationMask(points=[(float(x) / orig_w, float(y) / orig_h) for x, y in pts])


def _cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy NMS: indices of the kept boxes, best score first. A box is
    dropped when its IoU with a kept, better-scoring box is above
    `iou_threshold`. Equal scores keep the lower index first."""
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)
    xywh = np.empty((len(boxes), 4), dtype=np.float64)
    xywh[:, :2] = boxes[:, :2]
    xywh[:, 2:] = boxes[:, 2:] - boxes[:, :2]
    # NMSBoxes drops scores <= its (non-negative) threshold; shifting every
    # score up by 1 keeps their order and keeps them all, as the confidence
    # filter already ran.
    keep = cv2.dnn.NMSBoxes(xywh, scores.astype(np.float64) + 1.0, 0.0, float(iou_threshold))
    return np.asarray(keep, dtype=np.int64).reshape(-1)

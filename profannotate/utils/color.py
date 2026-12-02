"""
profannotate/utils/color.py
Class-to-color mapping and annotation color helpers.
Generates distinct colors per class id deterministically.
"""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtGui import QColor

from profannotate.config.constants import (
    DIFF_NEW_ALPHA,
    DIFF_OLD_ALPHA,
    SEGMENTATION_FILL_ALPHA,
)
from profannotate.ui.theme import tokens

# NOTE: every helper below is lru_cached, so the returned QColor instances
# are SHARED. Never mutate one in place — copy first (QColor(c)) or pass it
# to QPen/QBrush, which copy internally. All current call sites do.

# Deterministic palette — cycles for class_id > len
_CLASS_PALETTE = tokens.INSTANCE_PALETTE


@lru_cache(maxsize=128)
def token_color(name: str, alpha: int = 255) -> QColor:
    """Colour token `name` as a (shared, cached) QColor with `alpha`."""
    c = QColor(tokens.color(name))
    c.setAlpha(alpha)
    return c


_token = token_color


@lru_cache(maxsize=64)
def class_color(class_id: int, alpha: int = 255) -> QColor:
    hex_color = _CLASS_PALETTE[class_id % len(_CLASS_PALETTE)]
    c = QColor(hex_color)
    c.setAlpha(alpha)
    return c


@lru_cache(maxsize=64)
def bbox_color(alpha: int = 255) -> QColor:
    return _token("bbox", alpha)


@lru_cache(maxsize=64)
def keypoint_color(alpha: int = 255) -> QColor:
    return _token("keypoint", alpha)


@lru_cache(maxsize=64)
def skeleton_color(alpha: int = 255) -> QColor:
    return _token("skeleton", alpha)


@lru_cache(maxsize=64)
def segmentation_color(alpha: int = 255) -> QColor:
    return _token("mask", alpha)


@lru_cache(maxsize=64)
def segmentation_fill_color() -> QColor:
    return _token("mask", SEGMENTATION_FILL_ALPHA)


@lru_cache(maxsize=64)
def diff_old_color() -> QColor:
    return _token("diff_old", DIFF_OLD_ALPHA)


@lru_cache(maxsize=64)
def diff_new_color() -> QColor:
    return _token("diff_new", DIFF_NEW_ALPHA)

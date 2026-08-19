"""Detection-side utilities: box geometry, duplicate handling, and (later) the detector.

Phase 6 implements the geometry layer shared by proposals and evaluation:

    detection.bbox              (M, 4) half-open boxes, VOC conversion
    detection.duplicate_removal exact-duplicate proposal removal

``detection/detector.py`` (Phase 9) is not implemented yet.
"""

from __future__ import annotations

from detection.bbox import (
    BOX_DTYPE,
    bboxes_from_boxes,
    box_area,
    box_height,
    box_union,
    box_width,
    boxes_from_bboxes,
    filter_boxes_by_min_size,
    from_voc,
    to_voc,
    validate_boxes,
)
from detection.duplicate_removal import remove_duplicate_boxes, unique_box_indices

__all__ = [
    "BOX_DTYPE",
    "bboxes_from_boxes",
    "box_area",
    "box_height",
    "box_union",
    "box_width",
    "boxes_from_bboxes",
    "filter_boxes_by_min_size",
    "from_voc",
    "remove_duplicate_boxes",
    "to_voc",
    "unique_box_indices",
    "validate_boxes",
]

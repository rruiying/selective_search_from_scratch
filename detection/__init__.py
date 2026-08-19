"""Detection-side utilities: box geometry, duplicate handling, and (later) the detector.

Phase 6 implements the geometry layer shared by proposals and evaluation:

    detection.bbox              (M, 4) half-open boxes, VOC conversion
    detection.duplicate_removal exact-duplicate proposal removal

    detection.detector          class-specific detections + per-class
                                near-duplicate suppression (Phase 11)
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
from detection.detector import Detection, DetectionSet, detect, detect_class
from detection.duplicate_removal import (
    DETECTION_OVERLAP_THRESHOLD,
    remove_duplicate_boxes,
    suppress_duplicate_detections,
    unique_box_indices,
)

__all__ = [
    "BOX_DTYPE",
    "DETECTION_OVERLAP_THRESHOLD",
    "Detection",
    "DetectionSet",
    "bboxes_from_boxes",
    "box_area",
    "box_height",
    "box_union",
    "box_width",
    "boxes_from_bboxes",
    "detect",
    "detect_class",
    "filter_boxes_by_min_size",
    "from_voc",
    "remove_duplicate_boxes",
    "suppress_duplicate_detections",
    "to_voc",
    "unique_box_indices",
    "validate_boxes",
]

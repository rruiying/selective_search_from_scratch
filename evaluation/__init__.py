"""Evaluation utilities.

Implemented so far:

    evaluation.iou   PASCAL overlap (intersection over union) on internal
                     [x1, y1, x2, y2) boxes

Not implemented yet: proposal_recall, voc_ap, detection_eval, timing.
"""

from __future__ import annotations

from evaluation.iou import best_overlap, iou, iou_matrix

__all__ = ["best_overlap", "iou", "iou_matrix"]

"""Evaluation: overlap, proposal recall, VOC AP/mAP, and stage timing."""

from __future__ import annotations

from evaluation.detection_eval import (
    DetectionEvaluation,
    ImageDetections,
    ImageGroundTruth,
    evaluate_class,
    evaluate_detections,
)
from evaluation.iou import best_overlap, iou, iou_matrix
from evaluation.proposal_recall import (
    ProposalRecallResult,
    best_overlaps,
    recall_at_threshold,
    recall_vs_proposal_count,
    recall_vs_threshold,
)
from evaluation.timing import StageTimer, environment_summary
from evaluation.voc_ap import AP_MODES, VOC_IOU_THRESHOLD, average_precision

__all__ = [
    "AP_MODES",
    "DetectionEvaluation",
    "ImageDetections",
    "ImageGroundTruth",
    "ProposalRecallResult",
    "StageTimer",
    "VOC_IOU_THRESHOLD",
    "average_precision",
    "best_overlap",
    "best_overlaps",
    "environment_summary",
    "evaluate_class",
    "evaluate_detections",
    "iou",
    "iou_matrix",
    "recall_at_threshold",
    "recall_vs_proposal_count",
    "recall_vs_threshold",
]

"""VOC detection evaluation: matching detections to ground truth, AP and mAP.

Protocol
--------
PASCAL VOC 2007 devkit, Section 4.4 -- implemented literally:

* a detection is a true positive when its IoU with a ground-truth box of the same
  class in the same image is at least :data:`evaluation.voc_ap.VOC_IOU_THRESHOLD`
  (see the note there about ``>=`` versus ``>``);
* **each ground-truth object may be matched at most once**: "Multiple detections
  of the same object in an image are considered false detections e.g. 5
  detections of a single object is counted as 1 correct detection and 4 false
  detections";
* **difficult objects are ignored**: a detection matching a difficult object is
  neither a true nor a false positive -- it is dropped from the ranked list
  entirely -- and difficult objects do not count towards recall;
* detections are processed in **descending score order**, so the highest-scoring
  detection claims a ground-truth object first.

IMPLEMENTATION NOTE (greedy matching):
    The devkit assigns each detection to the ground-truth box with the largest
    overlap and marks it used; that is greedy, order-dependent and exactly what
    is reproduced here.  A globally optimal assignment would give different (and
    non-comparable) numbers.

IMPLEMENTATION NOTE (tie-breaking):
    Equal scores are ordered by ``(image_id, detection index)`` so a run is
    reproducible.  The devkit leaves this to MATLAB's sort; ties are vanishingly
    rare with real-valued SVM margins and cannot change AP by more than the tied
    block's own contribution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from datasets.splits import VOC_CLASSES
from evaluation.iou import iou
from evaluation.voc_ap import VOC_IOU_THRESHOLD, average_precision, precision_recall_curve

__all__ = [
    "ImageDetections",
    "ImageGroundTruth",
    "ClassResult",
    "DetectionEvaluation",
    "evaluate_class",
    "evaluate_detections",
]


@dataclass(frozen=True)
class ImageDetections:
    """One image's detections for one class.

    Attributes
    ----------
    image_id : str
    boxes : numpy.ndarray
        Shape ``(N, 4)``, internal convention.
    scores : numpy.ndarray
        Shape ``(N,)`` classifier margins; higher is better.
    """

    image_id: str
    boxes: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class ImageGroundTruth:
    """One image's ground truth for one class.

    Attributes
    ----------
    image_id : str
    boxes : numpy.ndarray
        Shape ``(M, 4)``.
    difficult : numpy.ndarray
        Shape ``(M,)`` bool -- ignored objects, per the devkit.
    """

    image_id: str
    boxes: np.ndarray
    difficult: np.ndarray


@dataclass
class ClassResult:
    """Evaluation outcome for one class.

    Attributes
    ----------
    class_name : str
    average_precision : float
    num_positives : int
        Non-difficult ground-truth objects -- the recall denominator.
    num_detections : int
        Detections that were scored (difficult-matched ones excluded).
    precision, recall : numpy.ndarray
        The curve the AP was computed from.
    """

    class_name: str
    average_precision: float
    num_positives: int
    num_detections: int
    precision: np.ndarray = field(default_factory=lambda: np.zeros(0))
    recall: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def to_dict(self) -> dict[str, float | int | str]:
        """JSON-friendly summary (without the full curve)."""
        return {
            "class": self.class_name,
            "ap": float(self.average_precision),
            "num_positives": int(self.num_positives),
            "num_detections": int(self.num_detections),
        }


@dataclass
class DetectionEvaluation:
    """Per-class APs and their mean.

    Attributes
    ----------
    per_class : dict[str, ClassResult]
    mode : str
        ``"voc2007"`` (11-point) or ``"area"``.
    iou_threshold : float
    """

    per_class: dict[str, ClassResult]
    mode: str = "voc2007"
    iou_threshold: float = VOC_IOU_THRESHOLD

    @property
    def mean_average_precision(self) -> float:
        """mAP: the unweighted mean of the per-class APs.

        VOC reports one AP per class and their mean over the 20 classes; classes
        are **not** weighted by their number of objects.
        """
        if not self.per_class:
            return 0.0
        return float(np.mean([result.average_precision for result in self.per_class.values()]))

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly summary, suitable for ``outputs/metrics/``."""
        return {
            "metric": f"VOC AP ({self.mode}), IoU >= {self.iou_threshold}",
            "mode": self.mode,
            "iou_threshold": self.iou_threshold,
            "mAP": self.mean_average_precision,
            "per_class": {name: result.to_dict() for name, result in self.per_class.items()},
        }

    def describe(self) -> str:
        """A per-class table plus the mAP."""
        lines = [f"{'class':>14} {'AP':>8} {'#GT':>6} {'#det':>7}"]
        for name, result in self.per_class.items():
            lines.append(
                f"{name:>14} {result.average_precision:8.4f} "
                f"{result.num_positives:6d} {result.num_detections:7d}"
            )
        lines.append(f"{'mAP':>14} {self.mean_average_precision:8.4f}")
        return "\n".join(lines)


def evaluate_class(
    detections: Sequence[ImageDetections],
    ground_truth: Sequence[ImageGroundTruth],
    class_name: str,
    *,
    iou_threshold: float = VOC_IOU_THRESHOLD,
    mode: str = "voc2007",
) -> ClassResult:
    """Evaluate one class over a set of images.

    Reference
    ---------
    VOC 2007 devkit, Section 4.4 (quoted in the module docstring).

    Parameters
    ----------
    detections : sequence of ImageDetections
        One entry per image that has detections of this class.
    ground_truth : sequence of ImageGroundTruth
        One entry per **evaluated image**, including images with no object of
        this class -- detections there are false positives and must be counted.
    class_name : str
    iou_threshold : float
    mode : str
        AP definition; see :mod:`evaluation.voc_ap`.

    Returns
    -------
    ClassResult

    Complexity
    ----------
    ``O(D log D)`` to sort the ``D`` detections plus ``O(D * M_image)`` overlap
    tests against the ground truth of their own image.
    """
    truth_by_image = {item.image_id: item for item in ground_truth}
    matched: dict[str, np.ndarray] = {
        item.image_id: np.zeros(np.asarray(item.boxes).shape[0], dtype=bool)
        for item in ground_truth
    }
    num_positives = int(
        sum(int(np.count_nonzero(~np.asarray(item.difficult, dtype=bool))) for item in ground_truth)
    )

    flat: list[tuple[float, str, int, np.ndarray]] = []
    for item in detections:
        boxes = np.asarray(item.boxes)
        scores = np.asarray(item.scores, dtype=np.float64).reshape(-1)
        if boxes.shape[0] != scores.shape[0]:
            raise ValueError(
                f"{item.image_id}: {boxes.shape[0]} boxes but {scores.shape[0]} scores"
            )
        for index in range(boxes.shape[0]):
            flat.append((float(scores[index]), item.image_id, index, boxes[index]))

    # Descending score; ties broken deterministically by (image_id, index).
    flat.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))

    true_positives: list[int] = []
    false_positives: list[int] = []
    for _, image_id, _, box in flat:
        truth = truth_by_image.get(image_id)
        if truth is None or np.asarray(truth.boxes).shape[0] == 0:
            true_positives.append(0)
            false_positives.append(1)
            continue

        overlaps = iou(box, np.asarray(truth.boxes))
        best = int(np.argmax(overlaps))
        best_overlap = float(overlaps[best])
        difficult = np.asarray(truth.difficult, dtype=bool)

        if best_overlap < iou_threshold:
            true_positives.append(0)
            false_positives.append(1)
        elif difficult[best]:
            # Ignored entirely: neither TP nor FP, and it is dropped from the
            # ranked list rather than counted as a mistake.
            continue
        elif not matched[image_id][best]:
            matched[image_id][best] = True
            true_positives.append(1)
            false_positives.append(0)
        else:
            # The object is already claimed by a higher-scoring detection.
            true_positives.append(0)
            false_positives.append(1)

    precision, recall = precision_recall_curve(
        np.asarray(true_positives, dtype=np.float64),
        np.asarray(false_positives, dtype=np.float64),
        num_positives,
    )
    return ClassResult(
        class_name=class_name,
        average_precision=average_precision(precision, recall, mode=mode),
        num_positives=num_positives,
        num_detections=len(true_positives),
        precision=precision,
        recall=recall,
    )


def evaluate_detections(
    detections_per_class: Mapping[str, Sequence[ImageDetections]],
    ground_truth_per_class: Mapping[str, Sequence[ImageGroundTruth]],
    *,
    class_names: Sequence[str] = VOC_CLASSES,
    iou_threshold: float = VOC_IOU_THRESHOLD,
    mode: str = "voc2007",
) -> DetectionEvaluation:
    """Evaluate every class and return the per-class APs and their mean.

    Parameters
    ----------
    detections_per_class : mapping
        Class name -> per-image detections.  A class with no detections still
        gets an AP (of 0), so mAP stays comparable.
    ground_truth_per_class : mapping
        Class name -> per-image ground truth.
    class_names : sequence of str
        Classes to evaluate; defaults to all 20 VOC classes.
    iou_threshold, mode
        See :func:`evaluate_class`.

    Returns
    -------
    DetectionEvaluation
    """
    results: dict[str, ClassResult] = {}
    for class_name in class_names:
        results[class_name] = evaluate_class(
            detections_per_class.get(class_name, []),
            ground_truth_per_class.get(class_name, []),
            class_name,
            iou_threshold=iou_threshold,
            mode=mode,
        )
    return DetectionEvaluation(per_class=results, mode=mode, iou_threshold=iou_threshold)

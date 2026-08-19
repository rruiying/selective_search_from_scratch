"""PASCAL VOC average precision.

Sources
-------
* **VOC 2007 development kit documentation**, Section 4.4 (Detection Task,
  Evaluation):

      "Detections are considered true or false positives based on the area of
       overlap with ground truth bounding boxes.  To be considered a correct
       detection, the area of overlap ao between the predicted bounding box Bp
       and ground truth bounding box Bgt must exceed 50% by the formula:
       ao = area(Bp n Bgt) / area(Bp u Bgt).  [...] Multiple detections of the
       same object in an image are considered false detections e.g. 5 detections
       of a single object is counted as 1 correct detection and 4 false
       detections [...] Objects marked as 'difficult' are currently ignored by
       the evaluation."

* **M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman, "The
  PASCAL Visual Object Classes (VOC) Challenge", IJCV 88(2):303-338, 2010**,
  Section 4.2, for the AP itself:

      "The AP summarises the shape of the precision/recall curve, and is defined
       as the mean precision at a set of eleven equally spaced recall levels
       [0, 0.1, ..., 1]:  AP = (1/11) sum_{r in {0,0.1,...,1}} p_interp(r).
       The precision at each recall level r is interpolated by taking the maximum
       precision measured for a method for which the corresponding recall exceeds
       r:  p_interp(r) = max_{r~ : r~ >= r} p(r~)."

Two AP definitions, never mixed
-------------------------------
``"voc2007"``  the 11-point interpolated AP quoted above -- the metric the
               Selective Search papers report on VOC 2007.
``"area"``     the later all-points interpolated AP (area under the interpolated
               precision/recall curve), used by VOC 2010 onwards.

They are different numbers for the same detections and are selected explicitly;
there is no default that quietly changes meaning.

IMPLEMENTATION NOTE (>= 0.5 versus > 0.5):
    The devkit *text* says the overlap "must exceed 50%", while the devkit *code*
    (``VOCevaldet.m``) tests ``ovmax >= VOCopts.minoverlap`` with
    ``minoverlap = 0.5``.  Every published VOC number comes from the code, so
    ``>=`` is what is implemented; the threshold is a parameter and the
    discrepancy is recorded here rather than hidden.
"""

from __future__ import annotations

import numpy as np

__all__ = ["AP_MODES", "VOC_IOU_THRESHOLD", "average_precision", "precision_recall_curve"]

#: Supported AP definitions; see the module docstring.
AP_MODES: tuple[str, ...] = ("voc2007", "area")

#: Devkit Section 4.4 / ``VOCevaldet.m``'s ``minoverlap``.
VOC_IOU_THRESHOLD = 0.5


def precision_recall_curve(
    true_positives: np.ndarray, false_positives: np.ndarray, num_positives: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative precision/recall from score-sorted detection outcomes.

    Parameters
    ----------
    true_positives, false_positives : numpy.ndarray
        Shape ``(N,)``, 0/1 indicators in **descending score order**; each
        detection is exactly one of the two.
    num_positives : int
        Number of ground-truth objects that count towards recall -- difficult
        objects excluded, per the devkit.

    Returns
    -------
    precision, recall : numpy.ndarray
        Shape ``(N,)`` each.  ``recall`` is ``0`` throughout when
        ``num_positives == 0``.
    """
    cumulative_tp = np.cumsum(np.asarray(true_positives, dtype=np.float64))
    cumulative_fp = np.cumsum(np.asarray(false_positives, dtype=np.float64))
    denominator = cumulative_tp + cumulative_fp
    precision = np.divide(
        cumulative_tp, denominator, out=np.zeros_like(cumulative_tp), where=denominator > 0
    )
    recall = (
        cumulative_tp / float(num_positives)
        if num_positives > 0
        else np.zeros_like(cumulative_tp)
    )
    return precision, recall


def average_precision(
    precision: np.ndarray, recall: np.ndarray, mode: str = "voc2007"
) -> float:
    """Average precision from a precision/recall curve.

    Mathematical definition
    -----------------------
    ``"voc2007"`` (Everingham et al. 2010, Section 4.2)::

        AP = (1/11) * sum_{r in {0, 0.1, ..., 1.0}} p_interp(r)
        p_interp(r) = max_{r~ >= r} p(r~)          (0 if no such r~ exists)

    ``"area"`` (VOC 2010 onwards): the area under the same interpolated curve,
    ``sum_k (r_k - r_{k-1}) * p_interp(r_k)``.

    Parameters
    ----------
    precision, recall : numpy.ndarray
        Shape ``(N,)``, as returned by :func:`precision_recall_curve`.
    mode : str
        One of :data:`AP_MODES`.

    Returns
    -------
    float
        In ``[0, 1]``.  ``0.0`` when there are no detections.

    Complexity
    ----------
    ``O(N)`` for ``"area"``; ``O(11 N)`` for ``"voc2007"`` -- both negligible
    next to the detection pass.
    """
    if mode not in AP_MODES:
        raise ValueError(f"mode must be one of {AP_MODES}, got {mode!r}")
    precision_array = np.asarray(precision, dtype=np.float64).reshape(-1)
    recall_array = np.asarray(recall, dtype=np.float64).reshape(-1)
    if precision_array.shape != recall_array.shape:
        raise ValueError(
            f"precision {precision_array.shape} and recall {recall_array.shape} disagree"
        )
    if precision_array.size == 0:
        return 0.0

    if mode == "voc2007":
        total = 0.0
        for level in np.arange(0.0, 1.01, 0.1):
            reachable = precision_array[recall_array >= level]
            total += float(reachable.max()) if reachable.size else 0.0
        return total / 11.0

    # All-points interpolation: make precision monotonically non-increasing from
    # the right, then integrate over recall.
    padded_recall = np.concatenate([[0.0], recall_array, [1.0]])
    padded_precision = np.concatenate([[0.0], precision_array, [0.0]])
    for index in range(padded_precision.size - 2, -1, -1):
        padded_precision[index] = max(padded_precision[index], padded_precision[index + 1])
    changes = np.flatnonzero(padded_recall[1:] != padded_recall[:-1])
    return float(
        np.sum((padded_recall[changes + 1] - padded_recall[changes]) * padded_precision[changes + 1])
    )

"""Intersection-over-union between boxes -- the "Pascal overlap" used throughout.

Reference
---------
Both Selective Search papers measure box agreement with the PASCAL criterion,
and the released code spells it out in ``Dependencies/PascalOverlap.m``::

    unionSize = testBoxSize + targetBoxSize - intersectionSize;
    scores(overlapI) = intersectionSize ./ unionSize;

i.e. plain intersection over union.

Mathematical definition
-----------------------
For boxes ``a`` and ``b``::

    inter = max(0, min(x2a, x2b) - max(x1a, x1b))
          * max(0, min(y2a, y2b) - max(y1a, y1b))
    iou   = inter / (area(a) + area(b) - inter)

Coordinate convention
---------------------
The project's internal ``[x1, y1, x2, y2)`` half-open boxes (see
:mod:`detection.bbox`), so widths are ``x2 - x1`` with no ``+1``.  VOC's 1-based
inclusive annotations are converted at the dataset boundary with
:func:`detection.bbox.from_voc`; **overlap is never computed on VOC-convention
boxes**, or every box would appear one pixel wider than it is.

IMPLEMENTATION NOTE:
    The reference's ``BoxSize.m`` uses inclusive boxes and therefore needs
    ``rowEnd - rowBegin + 1``.  The IoU *ratio* is nearly the same either way but
    not identical for small boxes, so the convention is stated rather than left
    implicit.
"""

from __future__ import annotations

import numpy as np

from detection.bbox import validate_boxes

__all__ = ["iou", "iou_matrix", "best_overlap"]


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """All pairwise IoUs between two sets of boxes.

    Parameters
    ----------
    boxes_a : numpy.ndarray
        Shape ``(N, 4)``, internal ``[x1, y1, x2, y2)`` convention.
    boxes_b : numpy.ndarray
        Shape ``(M, 4)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(N, M)``, float64, values in ``[0, 1]``.  Disjoint boxes give
        exactly 0; identical boxes give exactly 1.

    Complexity
    ----------
    ``O(N * M)`` time and memory -- the boxes themselves are only four numbers
    each, so there is no ``D`` factor here.
    """
    first = validate_boxes(boxes_a, name="boxes_a").astype(np.float64)
    second = validate_boxes(boxes_b, name="boxes_b").astype(np.float64)
    if first.shape[0] == 0 or second.shape[0] == 0:
        return np.zeros((first.shape[0], second.shape[0]), dtype=np.float64)

    left = np.maximum(first[:, None, 0], second[None, :, 0])
    top = np.maximum(first[:, None, 1], second[None, :, 1])
    right = np.minimum(first[:, None, 2], second[None, :, 2])
    bottom = np.minimum(first[:, None, 3], second[None, :, 3])

    intersection = np.clip(right - left, 0.0, None) * np.clip(bottom - top, 0.0, None)
    area_a = ((first[:, 2] - first[:, 0]) * (first[:, 3] - first[:, 1]))[:, None]
    area_b = ((second[:, 2] - second[:, 0]) * (second[:, 3] - second[:, 1]))[None, :]
    union = area_a + area_b - intersection
    return np.where(union > 0.0, intersection / np.where(union == 0.0, 1.0, union), 0.0)


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU between one box and many.

    Parameters
    ----------
    box : numpy.ndarray
        Shape ``(4,)`` or ``(1, 4)``.
    boxes : numpy.ndarray
        Shape ``(M, 4)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(M,)``, float64.
    """
    single = np.asarray(box).reshape(1, 4)
    return iou_matrix(single, boxes)[0]


def best_overlap(boxes: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each box, its largest IoU with any target and which target that was.

    Parameters
    ----------
    boxes : numpy.ndarray
        Shape ``(N, 4)``.
    targets : numpy.ndarray
        Shape ``(M, 4)``.  ``M = 0`` is allowed.

    Returns
    -------
    overlaps : numpy.ndarray
        Shape ``(N,)``, float64; 0 when there are no targets.
    indices : numpy.ndarray
        Shape ``(N,)``, int64; the arg-max target index, ``-1`` when there are no
        targets.
    """
    matrix = iou_matrix(boxes, targets)
    if matrix.shape[1] == 0:
        return (
            np.zeros(matrix.shape[0], dtype=np.float64),
            np.full(matrix.shape[0], -1, dtype=np.int64),
        )
    indices = np.argmax(matrix, axis=1)
    return matrix[np.arange(matrix.shape[0]), indices], indices.astype(np.int64)

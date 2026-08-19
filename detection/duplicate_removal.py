"""Duplicate proposal removal -- exact box equality, not non-maximum suppression.

Reference
---------
J. R. R. Uijlings et al., "Selective Search for Object Recognition", IJCV 2013,
Section 3.3: "When we use locations in terms of bounding boxes, we first rank all
the locations as detailed above.  Only afterwards we filter out lower ranked
duplicates.  This ensures that duplicate boxes have a better chance of obtaining
a high rank.  This is desirable because if multiple grouping strategies suggest
the same box location, it is likely to come from a visually coherent part of the
image."

The released implementation defines "duplicate" precisely -- it is exact
row equality, not an overlap criterion.  ``Dependencies/BoxRemoveDuplicates.m``
in full::

    % Removes duplicate boxes. Leaves the boxes in the same order
    % Keeps the first box of each kind.
    [dummy uniqueIdx] = unique(boxesIn, 'rows', 'first');
    uniqueIdx = sort(uniqueIdx);
    boxesOut = boxesIn(uniqueIdx,:);

and ``demoPascal2007.m`` calls it *after* the pseudo-random ranking, so "keeps
the first box of each kind" means "keeps the highest-ranked copy".

IMPLEMENTATION NOTE (this is not NMS):
    No IoU threshold and no score comparison is involved: two proposals are
    duplicates only if all four coordinates match exactly.  Overlapping-but-
    distinct windows are all kept, because at this stage there is no classifier
    score with which to suppress them -- Selective Search is a *recall* device.
    Score-based non-maximum suppression belongs to the detector (Phase 9), where
    IJCV 2013, Section 4 describes removing windows that "have more than 30%
    overlap with a higher scoring window"; that is a different operation on
    different inputs and lives elsewhere.
"""

from __future__ import annotations

import numpy as np

from detection.bbox import validate_boxes

__all__ = ["unique_box_indices", "remove_duplicate_boxes"]


def unique_box_indices(boxes: np.ndarray) -> np.ndarray:
    """Indices of the first occurrence of each distinct box, in input order.

    Parameters
    ----------
    boxes : numpy.ndarray
        Shape ``(M, 4)``, already in the order that defines "first" -- for
        Selective Search that is the ranked order, so the survivor of a duplicate
        group is its highest-ranked member.

    Returns
    -------
    numpy.ndarray
        Shape ``(K,)``, dtype int64, strictly increasing: the kept indices.
        ``K <= M``.

    Complexity
    ----------
    ``O(M)`` expected: each row is hashed once as a 4-tuple, rather than the
    ``O(M^2)`` pairwise comparison that an overlap-based rule would need.  The
    reference sorts instead (``unique(..., 'rows')``, ``O(M log M)``); the result
    is identical because "first occurrence" is defined by input order in both.

    Notes
    -----
    Equality is exact and integer, so there is no tolerance question: the boxes
    come from :meth:`selective_search.region.BBox.as_array` and are int32.
    """
    array = validate_boxes(boxes)
    seen: set[tuple[int, int, int, int]] = set()
    kept: list[int] = []
    for index, row in enumerate(array.tolist()):
        key = (row[0], row[1], row[2], row[3])
        if key not in seen:
            seen.add(key)
            kept.append(index)
    return np.asarray(kept, dtype=np.int64)


def remove_duplicate_boxes(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop repeated boxes, keeping the first occurrence of each.

    Mirrors ``BoxRemoveDuplicates.m``: order is preserved and the first copy
    survives.

    Parameters
    ----------
    boxes : numpy.ndarray
        Shape ``(M, 4)``.

    Returns
    -------
    unique_boxes : numpy.ndarray
        Shape ``(K, 4)``, dtype int32, in the original relative order.
    kept_indices : numpy.ndarray
        Shape ``(K,)``, dtype int64; ``boxes[kept_indices] == unique_boxes``, so
        any parallel metadata (scores, region ids, strategy ids) can be filtered
        with the same indices.
    """
    array = validate_boxes(boxes)
    kept_indices = unique_box_indices(array)
    return array[kept_indices], kept_indices

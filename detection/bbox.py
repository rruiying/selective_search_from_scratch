"""Array-level bounding-box geometry, and the conversion to VOC's convention.

Coordinate convention
---------------------
Internally this project uses **one** convention everywhere::

    [x1, y1, x2, y2)   zero-based, x1/y1 inclusive, x2/y2 exclusive
                       x = column, y = row

    width  = x2 - x1
    height = y2 - y1
    area   = width * height

A single pixel at ``x = 4, y = 7`` is ``[4, 7, 5, 8)``.  This module is the
array-level counterpart of :class:`selective_search.region.BBox`: the same
convention, but on ``(M, 4)`` integer arrays, which is what proposal generation,
evaluation and detection all need.

Two foreign conventions exist and are converted **explicitly**, never mixed in:

* **PASCAL VOC annotations** use 1-based, fully inclusive
  ``[xmin, ymin, xmax, ymax]``, so a one-pixel box at the image origin is
  ``[1, 1, 1, 1]`` there and ``[0, 0, 1, 1)`` here.  See :func:`to_voc` /
  :func:`from_voc`.
* The Selective Search reference code (``Dependencies/BoxSize.m``) uses 1-based
  inclusive ``[rowBegin, colBegin, rowEnd, colEnd]`` -- note ``y`` before ``x``
  -- with ``numRows = rowEnd - rowBegin + 1``.  Nothing here produces that
  layout; it is documented so the ``+1`` and the axis swap are never carried
  over by accident.

Shape notes
-----------
Every function takes and returns ``(M, 4)`` integer arrays (or ``(M,)`` for
scalar per-box quantities).  ``M = 0`` is legal throughout.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - import cycle guard, see note below
    from selective_search.region import BBox

__all__ = [
    "BOX_DTYPE",
    "validate_boxes",
    "boxes_from_bboxes",
    "bboxes_from_boxes",
    "box_width",
    "box_height",
    "box_area",
    "box_union",
    "filter_boxes_by_min_size",
    "to_voc",
    "from_voc",
]

#: Boxes are integer pixel coordinates; float boxes would make the half-open
#: convention ambiguous.
BOX_DTYPE = np.int32


def validate_boxes(boxes: np.ndarray, *, name: str = "boxes") -> np.ndarray:
    """Check the ``(M, 4)`` half-open box contract and return the array as int32.

    Rules
    -----
    * shape ``(M, 4)`` (``M = 0`` allowed);
    * integer dtype -- a float array is rejected rather than rounded;
    * ``x1 < x2`` and ``y1 < y2`` (no empty or inverted boxes);
    * non-negative origins.

    Returns
    -------
    numpy.ndarray
        Shape ``(M, 4)``, dtype int32.

    Raises
    ------
    ValueError, TypeError
    """
    array = np.asarray(boxes)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"{name} must have shape (M, 4), got {array.shape}")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{name} must have an integer dtype, got {array.dtype}")
    if array.shape[0] == 0:
        return array.astype(BOX_DTYPE, copy=False)
    if np.any(array[:, 2] <= array[:, 0]) or np.any(array[:, 3] <= array[:, 1]):
        bad = int(np.flatnonzero((array[:, 2] <= array[:, 0]) | (array[:, 3] <= array[:, 1]))[0])
        raise ValueError(
            f"{name}[{bad}] = {array[bad].tolist()} is empty or inverted; the convention is "
            "[x1, y1, x2, y2) with x1 < x2 and y1 < y2"
        )
    if np.any(array[:, :2] < 0):
        raise ValueError(f"{name} contains negative origins")
    return array.astype(BOX_DTYPE, copy=False)


def boxes_from_bboxes(bboxes: Iterable["BBox"]) -> np.ndarray:
    """Stack :class:`~selective_search.region.BBox` objects into an ``(M, 4)`` array.

    This is the representation change at the end of Selective Search: per-region
    objects become one dense array of candidate windows.

    IMPLEMENTATION NOTE:
        ``BBox`` is imported lazily rather than at module level.
        ``selective_search.proposals`` imports this module and
        ``selective_search.region`` lives in the same package, so a module-level
        import makes ``import detection`` fail with a partially-initialised
        module depending on which package is imported first. Keeping the import
        inside the two functions that construct/consume ``BBox`` breaks the cycle
        without changing any behaviour.
    """
    boxes = [bbox.as_array() for bbox in bboxes]
    if not boxes:
        return np.zeros((0, 4), dtype=BOX_DTYPE)
    return np.stack(boxes).astype(BOX_DTYPE, copy=False)


def bboxes_from_boxes(boxes: np.ndarray) -> list["BBox"]:
    """Inverse of :func:`boxes_from_bboxes`."""
    from selective_search.region import BBox

    array = validate_boxes(boxes)
    return [BBox(int(x1), int(y1), int(x2), int(y2)) for x1, y1, x2, y2 in array.tolist()]


def box_width(boxes: np.ndarray) -> np.ndarray:
    """``x2 - x1`` for every box.  Shape ``(M,)``, dtype int32."""
    array = validate_boxes(boxes)
    return array[:, 2] - array[:, 0]


def box_height(boxes: np.ndarray) -> np.ndarray:
    """``y2 - y1`` for every box.  Shape ``(M,)``, dtype int32."""
    array = validate_boxes(boxes)
    return array[:, 3] - array[:, 1]


def box_area(boxes: np.ndarray) -> np.ndarray:
    """``width * height`` for every box.  Shape ``(M,)``, dtype int64.

    int64 because a full-image box on a large image overflows int32 when
    multiplied.
    """
    array = validate_boxes(boxes)
    width = (array[:, 2] - array[:, 0]).astype(np.int64)
    height = (array[:, 3] - array[:, 1]).astype(np.int64)
    return width * height


def box_union(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Element-wise tight box containing both inputs.

    Mathematical definition
    -----------------------
    ``[min(x1a, x1b), min(y1a, y1b), max(x2a, x2b), max(y2a, y2b))`` -- the array
    form of :meth:`selective_search.region.BBox.union`.  The half-open convention
    is what makes plain ``min`` / ``max`` correct here.

    Parameters
    ----------
    boxes_a, boxes_b : numpy.ndarray
        Shape ``(M, 4)`` each.

    Returns
    -------
    numpy.ndarray
        Shape ``(M, 4)``, dtype int32.
    """
    first = validate_boxes(boxes_a, name="boxes_a")
    second = validate_boxes(boxes_b, name="boxes_b")
    if first.shape != second.shape:
        raise ValueError(f"shapes disagree: {first.shape} vs {second.shape}")
    return np.stack(
        [
            np.minimum(first[:, 0], second[:, 0]),
            np.minimum(first[:, 1], second[:, 1]),
            np.maximum(first[:, 2], second[:, 2]),
            np.maximum(first[:, 3], second[:, 3]),
        ],
        axis=1,
    ).astype(BOX_DTYPE, copy=False)


def filter_boxes_by_min_size(boxes: np.ndarray, min_length: int) -> np.ndarray:
    """Indices of boxes whose width **and** height are at least ``min_length``.

    Reference
    ---------
    The reference implementation's ``Dependencies/FilterBoxesWidth.m``
    ("Boxes have to have a width and height larger than minLen"), applied in
    ``demoPascal2007.m`` with ``minBoxWidth = 20`` before duplicate removal:
    "After segmentation, filter out boxes which have a width/height smaller than
    minBoxWidth (default = 20 pixels)".

    IMPLEMENTATION NOTE:
        This step appears in the released evaluation script, not in the paper
        text, so it is reference-defined and optional here: ``min_length = 0``
        keeps everything.

    Parameters
    ----------
    boxes : numpy.ndarray
        Shape ``(M, 4)``.
    min_length : int
        Minimum width and height in pixels; ``0`` disables the filter.

    Returns
    -------
    numpy.ndarray
        Shape ``(K,)``, dtype int64: indices of the kept boxes, in input order.

    Complexity
    ----------
    ``O(M)``.
    """
    array = validate_boxes(boxes)
    if min_length <= 0:
        return np.arange(array.shape[0], dtype=np.int64)
    wide_enough = (array[:, 2] - array[:, 0]) >= min_length
    tall_enough = (array[:, 3] - array[:, 1]) >= min_length
    return np.flatnonzero(wide_enough & tall_enough).astype(np.int64, copy=False)


def to_voc(boxes: np.ndarray) -> np.ndarray:
    """Convert internal half-open boxes to PASCAL VOC's 1-based inclusive boxes.

    Mathematical definition
    -----------------------
    ::

        xmin = x1 + 1     ymin = y1 + 1
        xmax = x2         ymax = y2

    because a zero-based exclusive upper bound and a one-based inclusive one
    denote the same pixel.  A one-pixel box ``[4, 7, 5, 8)`` becomes
    ``[5, 8, 5, 8]``, whose VOC width ``xmax - xmin + 1`` is 1, as it must be.

    Parameters
    ----------
    boxes : numpy.ndarray
        Shape ``(M, 4)``, internal convention.

    Returns
    -------
    numpy.ndarray
        Shape ``(M, 4)``, dtype int32, VOC convention.
    """
    array = validate_boxes(boxes)
    converted = array.copy()
    converted[:, 0] += 1
    converted[:, 1] += 1
    return converted


def from_voc(boxes: np.ndarray) -> np.ndarray:
    """Convert PASCAL VOC 1-based inclusive boxes to the internal half-open ones.

    Exact inverse of :func:`to_voc`::

        x1 = xmin - 1     y1 = ymin - 1
        x2 = xmax         y2 = ymax

    Parameters
    ----------
    boxes : numpy.ndarray
        Shape ``(M, 4)``, VOC convention (1-based, inclusive).

    Returns
    -------
    numpy.ndarray
        Shape ``(M, 4)``, dtype int32, internal convention.

    Raises
    ------
    ValueError
        If a VOC box is degenerate (``xmax < xmin``) or has a coordinate below 1,
        which cannot happen in a well-formed annotation.
    """
    array = np.asarray(boxes)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"boxes must have shape (M, 4), got {array.shape}")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"boxes must have an integer dtype, got {array.dtype}")
    if array.shape[0] and (np.any(array[:, :2] < 1) or np.any(array[:, 2:] < array[:, :2])):
        raise ValueError(
            "VOC boxes must be 1-based with xmax >= xmin and ymax >= ymin; "
            "got at least one box violating that"
        )
    converted = array.astype(BOX_DTYPE, copy=True)
    converted[:, 0] -= 1
    converted[:, 1] -= 1
    return converted

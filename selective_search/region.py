"""Phase 2: explicit region objects built from a Phase 1 label map.

Where this sits in the pipeline
-------------------------------
This module performs the second representation change of the pipeline::

    RGB image            (H, W, 3)   dense array
      -> label map       (H, W)      dense array of integer labels   [Phase 1]
      -> Region objects  R entries   dict[int, Region]               [Phase 2, here]
       + adjacency graph sparse      dict[int, set[int]]             [Phase 2, adjacency.py]

A ``Region`` is a small metadata record, *not* an image and *not* a tensor.  The
set of regions is a keyed collection (``dict``), because the hierarchical
grouping of Phase 5 will look regions up by id, add new ids, and retire merged
ones -- none of which a positional array supports well.

Reference
---------
The region attributes kept here are the ones the Selective Search grouping
algorithm needs.  Uijlings et al., "Selective Search for Object Recognition",
IJCV 2013, Section 3.1 / Algorithm 1 groups regions using size, bounding box,
colour histogram and texture histogram; van de Sande et al., ICCV 2011,
Section 3.1 uses size and texture.  Phase 2 fills in id / size / bbox only; the
two histogram fields are declared but stay ``None`` until Phase 3.

IMPLEMENTATION NOTE:
    A region deliberately does **not** store its pixel coordinates.  The label
    map already answers "which pixels belong to region r" via
    ``label_map == r``, so a per-region pixel set would duplicate the entire
    image in Python objects: ``H*W`` ints spread over ``R`` sets costs roughly
    60-100 bytes per pixel (~20 MB for a 500x375 image) against 4 bytes per
    pixel for the ``int32`` label map, and it would have to be rebuilt on every
    merge.  Everything Selective Search needs -- size, bounding box, and later
    the incrementally mergeable histograms -- is a *summary* of the pixel set,
    so the pixel set itself is never required.  The reference implementation
    makes the same choice: ``mexFelzenSegmentIndex.cpp`` returns an index image
    plus per-blob boxes, and ``Image2HierarchicalGrouping.m`` keeps
    ``blobStruct`` = histograms + sizes + boxes, with the per-blob pixel masks
    left commented out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["BBox", "Region", "build_regions", "bbox_union", "validate_label_map"]


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box in the project's internal convention.

    Coordinate convention
    ---------------------
    ``[x1, y1, x2, y2)`` -- ``x1``/``y1`` are **inclusive**, ``x2``/``y2`` are
    **exclusive**, all zero-based, ``x`` is the column and ``y`` is the row::

        width  = x2 - x1
        height = y2 - y1
        area   = width * height

    A single pixel at ``x = 4, y = 7`` therefore has the box ``[4, 7, 5, 8)``.

    This one convention is used everywhere inside the library.  Two *other*
    conventions exist in the surrounding world and must be converted at the
    boundary, never mixed in silently:

    * PASCAL VOC annotations use 1-based inclusive ``[xmin, ymin, xmax, ymax]``.
    * The Selective Search reference code (``Dependencies/BoxSize.m``) uses
      1-based inclusive ``[rowBegin, colBegin, rowEnd, colEnd]``, i.e. y before
      x, with ``numRows = rowEnd - rowBegin + 1``.

    Attributes
    ----------
    x1, y1 : int
        Inclusive top-left corner (column, row).
    x2, y2 : int
        Exclusive bottom-right corner (column, row).
    """

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(
                "empty bounding box: expected x1 < x2 and y1 < y2 with exclusive "
                f"upper bounds, got [{self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )
        if self.x1 < 0 or self.y1 < 0:
            raise ValueError(
                f"negative bounding box origin: [{self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )

    @property
    def width(self) -> int:
        """``x2 - x1`` (``int``)."""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """``y2 - y1`` (``int``)."""
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        """``width * height`` (``int``).  This is the *box* area, not the region size."""
        return self.width * self.height

    @classmethod
    def from_pixel(cls, x: int, y: int) -> "BBox":
        """Return the box of the single pixel ``(x, y)``, i.e. ``[x, y, x+1, y+1)``."""
        return cls(x, y, x + 1, y + 1)

    def union(self, other: "BBox") -> "BBox":
        """Return the tight box containing both boxes.

        Mathematical definition
        -----------------------
        ``union(a, b) = [min(x1a, x1b), min(y1a, y1b), max(x2a, x2b), max(y2a, y2b))``

        The half-open convention is what makes this correct with plain ``min`` /
        ``max``: with inclusive upper bounds the same formula would be right only
        by accident of the ``+1`` bookkeeping.

        Phase 5 needs this when two regions merge, and Phase 4's fill similarity
        needs the area of the union box.

        Returns
        -------
        BBox
            A new box; neither input is modified.
        """
        return BBox(
            min(self.x1, other.x1),
            min(self.y1, other.y1),
            max(self.x2, other.x2),
            max(self.y2, other.y2),
        )

    def as_array(self) -> np.ndarray:
        """Return ``[x1, y1, x2, y2]`` as a ``(4,)`` int32 array.

        Phase 6 stacks these into the ``(M, 4)`` proposal matrix; the array form
        exists so that step is a plain ``np.stack`` with no re-derivation of the
        convention.
        """
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.int32)

    def as_tuple(self) -> tuple[int, int, int, int]:
        """Return ``(x1, y1, x2, y2)`` as a plain tuple (handy in tests)."""
        return (self.x1, self.y1, self.x2, self.y2)


def bbox_union(a: BBox, b: BBox) -> BBox:
    """Free-function form of :meth:`BBox.union` (see there for the definition)."""
    return a.union(b)


@dataclass
class Region:
    """One region of a segmentation, as used by Selective Search grouping.

    Attributes
    ----------
    id : int
        Region identifier.  For initial regions this is the label value in the
        label map, so ``label_map == region.id`` recovers the pixel mask.
    size : int
        Number of pixels, ``|r|``.  Always > 0.
    bbox : BBox
        Tight bounding box in the ``[x1, y1, x2, y2)`` convention above.
    color_hist : numpy.ndarray or None
        **Phase 3 field, unused here.**  Will hold the L1-normalised regional
        colour histogram (Uijlings et al., IJCV 2013, Section 3.2).  ``None``
        until Phase 3 computes it.
    texture_hist : numpy.ndarray or None
        **Phase 3 field, unused here.**  Will hold the L1-normalised regional
        texture histogram.  ``None`` until Phase 3 computes it.

    Notes
    -----
    The class is mutable (a plain ``@dataclass``) precisely because Phase 3 fills
    in the two histogram fields after construction, and Phase 5 creates merged
    regions.  Neighbours are *not* stored on the region: adjacency is a property
    of a pair of regions and lives in the separate graph built by
    :mod:`selective_search.adjacency`, which keeps it symmetric by construction.
    """

    id: int
    size: int
    bbox: BBox
    color_hist: np.ndarray | None = field(default=None)
    texture_hist: np.ndarray | None = field(default=None)

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError(f"region {self.id} has non-positive size {self.size}")
        if self.size > self.bbox.area:
            raise ValueError(
                f"region {self.id} has size {self.size} but its bounding box only "
                f"covers {self.bbox.area} pixels"
            )

    @property
    def fill_ratio(self) -> float:
        """``size / bbox.area`` in ``(0, 1]`` -- how solidly the region fills its box."""
        return self.size / self.bbox.area


def validate_label_map(label_map: np.ndarray) -> np.ndarray:
    """Check the Phase 2 input contract and return the array unchanged.

    Rules
    -----
    * exactly 2-D, ``(H, W)``;
    * integer dtype (a float label map is rejected rather than rounded);
    * non-empty (``H > 0`` and ``W > 0``);
    * no negative labels.

    Raises
    ------
    ValueError, TypeError
    """
    array = np.asarray(label_map)
    if array.ndim != 2:
        raise ValueError(f"label_map must have shape (H, W), got {array.shape}")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"label_map must have an integer dtype, got {array.dtype}")
    if array.size == 0:
        raise ValueError(f"label_map is empty: shape {array.shape}")
    if int(array.min()) < 0:
        raise ValueError(f"label_map contains negative labels (min = {int(array.min())})")
    return array


def build_regions(label_map: np.ndarray) -> dict[int, Region]:
    """Build one :class:`Region` per distinct label in ``label_map``.

    Purpose
    -------
    Turn the dense Phase 1 label map into the keyed region collection that every
    later Selective Search stage operates on.

    Parameters
    ----------
    label_map : numpy.ndarray
        Shape ``(H, W)``, integer dtype, non-negative values.  Labels do **not**
        have to be contiguous or start at zero: any set of non-negative integer
        labels is supported, and the region ids are the label values themselves
        (they are never silently remapped).

    Returns
    -------
    dict[int, Region]
        One entry per distinct label, keyed by that label value and inserted in
        increasing label order.  ``size`` is the pixel count and ``bbox`` is the
        tight ``[x1, y1, x2, y2)`` box.  ``color_hist`` / ``texture_hist`` are
        ``None`` (Phase 3).

    Shape notes
    -----------
    ``(H, W)`` dense array -> ``R`` region records.  ``sum(r.size) == H * W`` and
    every ``r.bbox`` lies inside ``[0, W) x [0, H)``.

    Complexity
    ----------
    Time ``O(H*W + L)`` where ``L = max_label + 1``, using one ``bincount`` for
    the sizes and four unbuffered ``ufunc.at`` reductions for the box extents --
    a constant number of passes over the pixels, never one pass per region.  When
    the labels are sparse (``max_label >= H*W``, e.g. ids like 10**9) the labels
    are first compacted with ``numpy.unique``, which costs ``O(H*W log H*W)`` but
    keeps memory at ``O(H*W)`` instead of ``O(max_label)``.
    Memory: ``O(H*W)`` temporaries plus ``O(R)`` output.

    IMPLEMENTATION NOTE:
        The obvious ``for label in labels: np.where(label_map == label)`` is
        ``O(R * H * W)`` -- for a real image that is 8000 full-image scans -- and
        is exactly what this function exists to avoid.
    """
    array = validate_label_map(label_map)
    height, width = array.shape
    flat = array.reshape(-1)
    max_label = int(flat.max())

    # Codes are what we reduce over: either the raw labels (when they already
    # form a small enough index space) or compacted 0..R-1 indices.
    unique_labels: np.ndarray | None
    if max_label < flat.size:
        codes = flat
        num_codes = max_label + 1
        unique_labels = None
    else:
        distinct_labels, inverse = np.unique(flat, return_inverse=True)
        codes = inverse.reshape(-1)
        num_codes = int(distinct_labels.size)
        unique_labels = distinct_labels

    sizes = np.bincount(codes, minlength=num_codes)

    # Pixel coordinates as flat arrays aligned with `codes`.
    xs = np.tile(np.arange(width, dtype=np.int64), height)
    ys = np.repeat(np.arange(height, dtype=np.int64), width)

    x_min = np.full(num_codes, width, dtype=np.int64)
    y_min = np.full(num_codes, height, dtype=np.int64)
    x_max = np.full(num_codes, -1, dtype=np.int64)
    y_max = np.full(num_codes, -1, dtype=np.int64)
    np.minimum.at(x_min, codes, xs)
    np.minimum.at(y_min, codes, ys)
    np.maximum.at(x_max, codes, xs)
    np.maximum.at(y_max, codes, ys)

    # In the raw-label path, codes may address labels that never occur.
    present = np.flatnonzero(sizes) if unique_labels is None else np.arange(num_codes)
    labels = present if unique_labels is None else unique_labels

    regions: dict[int, Region] = {}
    for label, code in zip(labels.tolist(), present.tolist()):
        regions[int(label)] = Region(
            id=int(label),
            size=int(sizes[code]),
            # +1 converts the inclusive maximum pixel index to the exclusive bound.
            bbox=BBox(
                x1=int(x_min[code]),
                y1=int(y_min[code]),
                x2=int(x_max[code]) + 1,
                y2=int(y_max[code]) + 1,
            ),
        )
    return regions

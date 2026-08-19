"""Phase 9: the spatial pyramid -- bag-of-words that remembers *where*.

The information-loss story
--------------------------
A global bag-of-words (Phase 8) says only *what* was seen::

    [word 12 appears 7 times, word 53 appears 3 times, ...]

Shuffle the descriptors across the proposal and the vector is unchanged: a face
above a jacket and a jacket above a face encode identically.  The spatial pyramid
fixes that cheaply -- subdivide the proposal, build one histogram per cell, and
concatenate::

    whole region histogram | top-left | top-right | ... | bottom-right

Coarse geometry survives, and the result is still fixed-length, because the
number of cells depends on the layout and never on ``K``.

Sources
-------
* Uijlings et al., IJCV 2013, Section 4 -- explicit and quantitative:

      "We use a visual codebook of size 4,000 and a spatial pyramid with 4 levels
       using a 1x1, 2x2, 3x3. and 4x4 division.  This gives a total feature vector
       length of 360,000."

  ``1 + 4 + 9 + 16 = 30`` cells, and ``3 descriptor types x 4,000 words x 30
  cells = 360,000`` reproduces the stated total exactly.  The 30 comes from the
  divisions the paper lists; the arithmetic is a check against the paper's own
  number, not a reverse-engineering of it.

* van de Sande et al., ICCV 2011, Section 4: "We use a visual codebook of size
  4,096 and a spatial pyramid with 4 levels", and, earlier in the same
  paragraph, "a finer spatial pyramid division [16]".

* Both papers cite S. Lazebnik, C. Schmid, J. Ponce, "Beyond bags of features:
  Spatial pyramid matching for recognizing natural scene categories", CVPR 2006
  as [16]/[18] -- but describe their own division as *finer* than it.

**This is not Lazebnik's pyramid.**  The standard scheme is 1x1 + 2x2 + 4x4 = 21
cells over three levels; Selective Search uses 1x1 + 2x2 + 3x3 + 4x4 = **30**
cells over four levels.  :data:`LAZEBNIK_PYRAMID` exists only so the difference
can be seen and ablated, and is never the default.

IMPLEMENTATION NOTE (ICCV 2011's divisions):
    ICCV 2011 states the *number* of levels (4) and that its division is finer
    than Lazebnik's, but does not list the divisions.  IJCV 2013, by the same
    authors, spells out the four-level 1x1/2x2/3x3/4x4 scheme, so
    :data:`ICCV2011_PYRAMID` uses that layout with ICCV's 4,096-word codebook.
    The layout is an inference from the later paper; only the level count and the
    codebook size are stated by ICCV itself.

Weights belong to the kernel, not to this vector
------------------------------------------------
van de Sande, Gevers & Snoek, TPAMI 2010 -- the software both papers used --
combines the cells as *separate features* inside the kernel, eq. (20)::

    k(F, F') = exp( -(1 / sum_j w_j) * sum_j (w_j / D_j) * dist(F_(j), F'_(j)) )

    "When using the spatial pyramid, additional features are extracted for
     specific parts of the image.  For example, in a 2x2 subdivision of the
     image, feature vectors are extracted for each image quarter with a weight of
     1/4 for each quarter. [...] In this setting, the feature vector for the
     entire image has a weight of 1."

So each cell is its own L1-normalised bag-of-words ("the feature vector is
normalized to sum to 1", TPAMI 2010 Section IV), and the level weights -- 1 for
the whole region, ``1/(rows*cols)`` for a subdivided level -- are applied when
the kernel is formed.  They are therefore **exposed as metadata**
(:attr:`SpatialPyramid.cell_weights`) for Phase 10 rather than multiplied into
the concatenated vector here.  Baking them in would silently change what the
kernel computes.

Data flow
---------
::

    word ids   (K,)      from Phase 8 -- assignment is NOT redone here
    positions  (K, 2)    from Phase 7, (x, y), crop-relative window centres
    crop size  (W, H)
      -> cell index per descriptor per level     (K, L)
      -> per-cell histograms                     (C, V)
      -> L1-normalise each cell
      -> flatten                                 (C * V,)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from recognition.vocabulary import ICCV2011_VOCABULARY_SIZE, IJCV2013_VOCABULARY_SIZE

__all__ = [
    "SpatialLevel",
    "SpatialPyramid",
    "IJCV2013_PYRAMID",
    "ICCV2011_PYRAMID",
    "LAZEBNIK_PYRAMID",
    "GLOBAL_LAYOUT",
    "DESCRIPTOR_FAMILY_ORDER",
    "assign_cells",
    "encode_spatial_bow",
    "concatenate_families",
    "total_feature_dimension",
]

#: Order in which descriptor families are concatenated.
#:
#: IMPLEMENTATION NOTE:
#:     Neither paper states a concatenation order -- with a kernel that sums
#:     per-feature distances the order is irrelevant to the classifier, but a
#:     stored feature matrix needs *some* fixed convention.  This is the order in
#:     which ICCV 2011, Section 4 lists them: "SIFT [18] and two recommended
#:     colour SIFTs from [26], OpponentSIFT and RGB-SIFT".
DESCRIPTOR_FAMILY_ORDER: tuple[str, ...] = ("sift", "opponentsift", "rgbsift")


@dataclass(frozen=True)
class SpatialLevel:
    """One level of the pyramid: a ``rows x columns`` regular subdivision.

    Attributes
    ----------
    rows, columns : int
        Number of cells along y and x.  ``1 x 1`` is the whole region.
    """

    rows: int
    columns: int

    def __post_init__(self) -> None:
        if self.rows < 1 or self.columns < 1:
            raise ValueError(f"level must be at least 1x1, got {self.rows}x{self.columns}")

    @property
    def num_cells(self) -> int:
        """``rows * columns``."""
        return self.rows * self.columns

    @property
    def weight(self) -> float:
        """Per-cell kernel weight ``1 / num_cells`` (TPAMI 2010: 1/4 per quarter).

        Not applied to the feature vector -- see the module docstring.
        """
        return 1.0 / self.num_cells

    def __str__(self) -> str:
        return f"{self.rows}x{self.columns}"


@dataclass(frozen=True)
class SpatialPyramid:
    """An ordered set of subdivisions, and the cell indexing they induce.

    Attributes
    ----------
    levels : tuple of SpatialLevel
        In the order the paper lists them (coarse to fine).

    Notes
    -----
    IMPLEMENTATION NOTE (flattening order):
        Cells are numbered level by level in the order of ``levels``, and within
        a level **row-major**: top-left, then left to right, then the next row
        down.  So for 1x1 + 2x2 the global cell indices are::

            0: whole region
            1: top-left      2: top-right
            3: bottom-left   4: bottom-right

        The concatenated feature is ``[cell_0 histogram, cell_1 histogram, ...]``.
        No source fixes this order, so it is a documented project convention;
        what matters is that it is deterministic and that the tests pin it.
    """

    levels: tuple[SpatialLevel, ...]

    def __post_init__(self) -> None:
        if not self.levels:
            raise ValueError("a pyramid needs at least one level")

    @property
    def num_cells(self) -> int:
        """``C``, the total number of cells over all levels."""
        return sum(level.num_cells for level in self.levels)

    @property
    def num_levels(self) -> int:
        """``L``, the number of levels."""
        return len(self.levels)

    @property
    def level_offsets(self) -> tuple[int, ...]:
        """First global cell index of each level."""
        offsets: list[int] = []
        running = 0
        for level in self.levels:
            offsets.append(running)
            running += level.num_cells
        return tuple(offsets)

    @property
    def cell_weights(self) -> np.ndarray:
        """Per-cell kernel weights, shape ``(C,)`` float64.

        TPAMI 2010: weight 1 for the whole-region feature, ``1/(rows*columns)``
        for each cell of a subdivided level, applied inside the kernel of
        eq. (20).  Provided here so Phase 10 does not have to re-derive them;
        :func:`encode_spatial_bow` deliberately does **not** apply them.
        """
        return np.concatenate(
            [np.full(level.num_cells, level.weight, dtype=np.float64) for level in self.levels]
        )

    def feature_dimension(self, vocabulary_size: int) -> int:
        """``C * V`` -- the length of one descriptor family's spatial feature."""
        if vocabulary_size <= 0:
            raise ValueError(f"vocabulary_size must be positive, got {vocabulary_size}")
        return self.num_cells * vocabulary_size

    def describe(self) -> str:
        """Human-readable summary, e.g. ``"1x1 + 2x2 + 3x3 + 4x4 = 30 cells"``."""
        divisions = " + ".join(str(level) for level in self.levels)
        return f"{divisions} = {self.num_cells} cells"


#: IJCV 2013, Section 4: "a spatial pyramid with 4 levels using a 1x1, 2x2, 3x3.
#: and 4x4 division" -> 1 + 4 + 9 + 16 = 30 cells.
IJCV2013_PYRAMID = SpatialPyramid(
    (SpatialLevel(1, 1), SpatialLevel(2, 2), SpatialLevel(3, 3), SpatialLevel(4, 4))
)

#: ICCV 2011, Section 4: "a spatial pyramid with 4 levels", divisions not listed;
#: assumed identical to IJCV 2013's (see the module's IMPLEMENTATION NOTE).
ICCV2011_PYRAMID = IJCV2013_PYRAMID

#: Lazebnik et al., CVPR 2006: 1x1 + 2x2 + 4x4 = 21 cells over three levels.
#: **Not** what Selective Search uses -- kept for contrast and ablation only.
LAZEBNIK_PYRAMID = SpatialPyramid(
    (SpatialLevel(1, 1), SpatialLevel(2, 2), SpatialLevel(4, 4))
)

#: A degenerate "pyramid" of one cell: reproduces the Phase 8 global histogram.
GLOBAL_LAYOUT = SpatialPyramid((SpatialLevel(1, 1),))


def assign_cells(
    positions: np.ndarray,
    width: int,
    height: int,
    pyramid: SpatialPyramid = IJCV2013_PYRAMID,
) -> np.ndarray:
    """Map each descriptor position to one global cell index per level.

    Boundary convention
    -------------------
    IMPLEMENTATION NOTE:
        Cell edges are **half-open**, matching the box convention used
        everywhere else in this repository: the column index is
        ``floor(x * columns / width)``, clipped into ``[0, columns)``.  A point
        lying exactly on a vertical split therefore belongs to the cell on its
        **right**, and one on a horizontal split to the cell **below**; a point
        at ``x = width`` (which crop-relative window centres never reach) is
        clamped into the last column rather than dropped.  Every descriptor lands
        in exactly one cell per level: none is lost and none is double counted,
        because the levels of this pyramid do not overlap.

    Parameters
    ----------
    positions : numpy.ndarray
        Shape ``(K, 2)`` as ``(x, y)``, crop-relative -- exactly what Phase 7
        returns.  Values are expected in ``[0, width) x [0, height)``.
    width, height : int
        Extent of the proposal crop the positions refer to.
    pyramid : SpatialPyramid

    Returns
    -------
    numpy.ndarray
        Shape ``(K, L)``, dtype int64: entry ``[i, l]`` is the *global* cell
        index (already offset by the preceding levels) of descriptor ``i`` at
        level ``l``.

    Complexity
    ----------
    ``O(K * L)``; fully vectorised, no per-descriptor Python loop.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"crop extent must be positive, got width={width} height={height}")
    array = np.asarray(positions, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"positions must be (K, 2), got shape {array.shape}")

    num_descriptors = array.shape[0]
    cells = np.empty((num_descriptors, pyramid.num_levels), dtype=np.int64)
    if num_descriptors == 0:
        return cells

    x_coordinates = array[:, 0]
    y_coordinates = array[:, 1]
    for level_index, (level, offset) in enumerate(zip(pyramid.levels, pyramid.level_offsets)):
        column = np.clip(
            np.floor(x_coordinates * level.columns / width).astype(np.int64),
            0,
            level.columns - 1,
        )
        row = np.clip(
            np.floor(y_coordinates * level.rows / height).astype(np.int64), 0, level.rows - 1
        )
        cells[:, level_index] = offset + row * level.columns + column
    return cells


def encode_spatial_bow(
    word_ids: np.ndarray,
    positions: np.ndarray,
    width: int,
    height: int,
    vocabulary_size: int,
    pyramid: SpatialPyramid = IJCV2013_PYRAMID,
    *,
    normalize: str = "l1",
) -> np.ndarray:
    """Pool visual words into per-cell histograms and concatenate them.

    Reference
    ---------
    IJCV 2013, Section 4 for the layout; TPAMI 2010, Section IV for the
    normalisation ("the feature vector is normalized to sum to 1") applied to
    each cell's feature, and eq. (20) for why the level weights are *not* applied
    here.

    Parameters
    ----------
    word_ids : numpy.ndarray
        Shape ``(K,)`` from :func:`recognition.vocabulary.assign_words`.  This
        function never re-runs SIFT or the nearest-centre assignment.
    positions : numpy.ndarray
        Shape ``(K, 2)``, ``(x, y)``, crop-relative (Phase 7).
    width, height : int
        Crop extent.
    vocabulary_size : int
        ``V``.
    pyramid : SpatialPyramid
        Defaults to the paper's 30-cell layout.
    normalize : str
        ``"l1"`` (default) normalises **each cell independently** so its
        histogram sums to 1; ``"none"`` returns raw counts.

    Returns
    -------
    numpy.ndarray
        Shape ``(C * V,)`` float32, laid out as
        ``[cell_0 histogram, cell_1 histogram, ...]``.  An empty cell contributes
        a block of zeros -- never NaN -- matching the reference's
        ``NormalizeRows.m`` ("rows that are zero in the first place [...] remain
        zero").

    Shape notes
    -----------
    ``(K,) + (K, 2) -> (C * V,)``: 120,000 for one family with the paper's
    ``C = 30`` and ``V = 4,000``.  ``K`` disappears; ``C`` and ``V`` are fixed by
    the layout and the codebook.

    Complexity
    ----------
    ``O(K * L + C * V)``: one vectorised cell lookup per level plus a single
    ``bincount`` over ``K * L`` flat indices.  Note what is *not* built -- there
    is no ``(K, C, V)`` array anywhere; that would be 30 x 4,000 floats per
    descriptor.
    """
    if normalize not in ("l1", "none"):
        raise ValueError(f"normalize must be 'l1' or 'none', got {normalize!r}")
    if vocabulary_size <= 0:
        raise ValueError(f"vocabulary_size must be positive, got {vocabulary_size}")

    ids = np.asarray(word_ids)
    if ids.ndim != 1:
        raise ValueError(f"word_ids must be 1-D, got shape {ids.shape}")
    positions_array = np.asarray(positions)
    if positions_array.shape[0] != ids.shape[0]:
        raise ValueError(
            f"{ids.shape[0]} word ids but {positions_array.shape[0]} positions; "
            "they must describe the same descriptors"
        )
    if ids.size:
        if not np.issubdtype(ids.dtype, np.integer):
            raise TypeError(f"word_ids must have an integer dtype, got {ids.dtype}")
        if int(ids.min()) < 0 or int(ids.max()) >= vocabulary_size:
            raise ValueError(
                f"word ids must lie in [0, {vocabulary_size}), got "
                f"[{int(ids.min())}, {int(ids.max())}]"
            )

    num_cells = pyramid.num_cells
    histograms = np.zeros((num_cells, vocabulary_size), dtype=np.float64)
    if ids.size:
        cells = assign_cells(positions_array, width, height, pyramid)
        # One flat index per (descriptor, level): every descriptor contributes
        # once to each level, which is what makes the levels a pyramid rather
        # than a partition.
        flat = (cells * vocabulary_size + ids.astype(np.int64)[:, np.newaxis]).reshape(-1)
        counts = np.bincount(flat, minlength=num_cells * vocabulary_size)
        histograms = counts.reshape(num_cells, vocabulary_size).astype(np.float64)

    if normalize == "l1":
        totals = histograms.sum(axis=1, keepdims=True)
        histograms = histograms / np.where(totals == 0.0, 1.0, totals)
    return histograms.reshape(-1).astype(np.float32)


def concatenate_families(
    features: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
    order: Sequence[str] = DESCRIPTOR_FAMILY_ORDER,
) -> np.ndarray:
    """Concatenate the per-family spatial features into the final representation.

    Reference
    ---------
    ICCV 2011, Section 4 extracts three descriptor families -- "SIFT [18] and two
    recommended colour SIFTs from [26], OpponentSIFT and RGB-SIFT" -- and IJCV
    2013's stated total (``360,000 = 3 x 4,000 x 30``) only works if all three
    contribute their own full spatial feature.

    Each family keeps its **own vocabulary and its own word ids**: the codebooks
    are trained separately (Phase 8) and a 128-d SIFT word means nothing in a
    384-d colour space, even though the sampling positions coincide.

    Parameters
    ----------
    features : mapping or sequence of (name, array)
        Per-family spatial features, each ``(C_f * V_f,)``.
    order : sequence of str
        Concatenation order; defaults to :data:`DESCRIPTOR_FAMILY_ORDER`.  Every
        key in ``features`` must appear in it.

    Returns
    -------
    numpy.ndarray
        Shape ``(sum_f C_f * V_f,)``, float32.

    Complexity
    ----------
    ``O(total dimension)``.
    """
    mapping = dict(features)
    unknown = set(mapping) - set(order)
    if unknown:
        raise ValueError(
            f"no concatenation position for family/families {sorted(unknown)}; "
            f"known order is {tuple(order)}"
        )
    if not mapping:
        raise ValueError("no features to concatenate")

    blocks: list[np.ndarray] = []
    for name in order:
        if name not in mapping:
            continue
        block = np.asarray(mapping[name], dtype=np.float32)
        if block.ndim != 1:
            raise ValueError(f"feature {name!r} must be 1-D, got shape {block.shape}")
        blocks.append(block)
    return np.concatenate(blocks).astype(np.float32, copy=False)


def total_feature_dimension(
    pyramid: SpatialPyramid = IJCV2013_PYRAMID,
    vocabulary_size: int = IJCV2013_VOCABULARY_SIZE,
    num_families: int = len(DESCRIPTOR_FAMILY_ORDER),
) -> int:
    """Length of the complete representation: ``families * C * V``.

    With the IJCV 2013 configuration (3 families, 4,000 words, 30 cells) this is
    360,000 -- the total that paper reports.  With the ICCV 2011 codebook size
    (4,096) and the same layout it is 368,640; note ICCV states only the level
    count, so that figure follows from the assumed layout (see the module
    docstring), not from the paper.

    Parameters
    ----------
    pyramid : SpatialPyramid
    vocabulary_size : int
    num_families : int

    Returns
    -------
    int
    """
    if num_families <= 0:
        raise ValueError(f"num_families must be positive, got {num_families}")
    return num_families * pyramid.feature_dimension(vocabulary_size)


#: Convenience: the two published configurations, as (pyramid, V, families).
PUBLISHED_CONFIGURATIONS: dict[str, tuple[SpatialPyramid, int, int]] = {
    "iccv2011": (ICCV2011_PYRAMID, ICCV2011_VOCABULARY_SIZE, 3),
    "ijcv2013": (IJCV2013_PYRAMID, IJCV2013_VOCABULARY_SIZE, 3),
}

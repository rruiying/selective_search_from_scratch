"""Phase 7: densely sampled SIFT descriptors for the recognition pipeline.

Where this sits
---------------
This is the **recognition** side of the system, after Selective Search has
produced candidate windows::

    image (H, W, 3) -> proposals (M, 4)          [Phases 1-6]
    proposal crop   -> descriptors (K_i, D)      [Phase 7, here]
    ...             -> visual words, BoW, SPM    [Phase 8+, not implemented]

``K_i`` varies with the size of the proposal: a bigger crop yields more sampling
locations.  Nothing here pads or resizes crops to obtain a fixed-size tensor --
the fixed-length representation is produced later by bag-of-words pooling.

**Not the Phase 3 texture descriptor.**  ``selective_search/texture_hist.py``
builds a 240-d *regional* histogram used to decide which regions to merge.  This
module builds 128-d *local* descriptors on a dense grid, used to recognise
objects inside a proposal.  They share the word "gradient" and nothing else.

Sources
-------
* D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints",
  IJCV 60(2):91-110, 2004, Section 6.1 -- the descriptor itself.
* K. E. A. van de Sande, J. R. R. Uijlings, T. Gevers, A. W. M. Smeulders,
  "Segmentation as Selective Search for Object Recognition", ICCV 2011,
  Section 4: "Specifically we sample descriptors at each pixel on a single
  scale.  We extract SIFT [18] and two recommended colour SIFTs from [26],
  OpponentSIFT and RGB-SIFT."
* J. R. R. Uijlings et al., IJCV 2013, Section 4 says the same with a stated
  scale: "we sample descriptors at each pixel on a single scale (sigma = 1.2)",
  and swaps OpponentSIFT for "Extended OpponentSIFT [31]".

Lowe's descriptor, quoted
-------------------------
* Layout: "the experiments in this paper use 4x4 descriptors computed from a
  16x16 sample array" and "a 4x4 array of histograms with 8 orientation bins in
  each.  Therefore, the experiments in this paper use a 4x4x8 = 128 element
  feature vector for each keypoint."
* Weighting: "A Gaussian weighting function with sigma equal to one half the
  width of the descriptor window is used to assign a weight to the magnitude of
  each sample point."
* Interpolation: "trilinear interpolation is used to distribute the value of
  each gradient sample into adjacent histogram bins.  In other words, each entry
  into a bin is multiplied by a weight of 1 - d for each dimension, where d is
  the distance of the sample from the central value of the bin as measured in
  units of the histogram bin spacing."
* Normalisation: "the vector is normalized to unit length [...] we reduce the
  influence of large gradient magnitudes by thresholding the values in the unit
  feature vector to each be no larger than 0.2, and then renormalizing to unit
  length."

IMPLEMENTATION NOTE (dense vs keypoint SIFT):
    Dense SIFT skips two stages of Lowe's pipeline on purpose.  There is no
    keypoint detector (Section 4) -- locations come from a regular grid -- and
    there is no dominant-orientation assignment (Section 5), so descriptors are
    computed *upright*: the descriptor grid is axis-aligned and gradient
    orientations are not rotated.  That is what "sample descriptors at each
    pixel" means, and it is why these descriptors are not rotation invariant.

IMPLEMENTATION NOTE (support size vs the paper's sigma):
    IJCV 2013 gives the single scale as ``sigma = 1.2``, but neither Selective
    Search paper states how that sigma maps onto a pixel support width, and the
    software that did the mapping (van de Sande's colour-descriptor package) is
    not part of this repository.  The support here is therefore expressed
    directly in pixels and defaults to Lowe's own ``16x16`` sample array; the
    ``sigma`` is recorded as metadata rather than guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "SIFT_SPATIAL_CELLS",
    "SIFT_ORIENTATION_BINS",
    "SIFT_DESCRIPTOR_DIMENSION",
    "SIFT_SUPPORT_SIZE",
    "SIFT_CLIP_VALUE",
    "DenseDescriptorSet",
    "image_gradients",
    "dense_sampling_grid",
    "normalize_sift_descriptors",
    "extract_dense_sift",
]

#: Spatial cells per axis.  Lowe 2004, Section 6.1: "a 4x4 array of histograms".
SIFT_SPATIAL_CELLS = 4

#: Orientation bins per cell.  Lowe 2004: "8 orientation bins in each".
SIFT_ORIENTATION_BINS = 8

#: 4 * 4 * 8.  Lowe 2004: "a 4x4x8 = 128 element feature vector for each keypoint".
SIFT_DESCRIPTOR_DIMENSION = SIFT_SPATIAL_CELLS * SIFT_SPATIAL_CELLS * SIFT_ORIENTATION_BINS

#: Side of the sample array in pixels.  Lowe 2004: "computed from a 16x16 sample array".
SIFT_SUPPORT_SIZE = 16

#: Entry cap applied to the unit-length vector.  Lowe 2004: "no larger than 0.2".
SIFT_CLIP_VALUE = 0.2

#: Raw descriptors whose L2 norm falls below this are treated as empty.
#: PROJECT DECISION -- see :func:`normalize_sift_descriptors`.
SIFT_MIN_NORM = 1e-7


@dataclass(frozen=True)
class DenseDescriptorSet:
    """Local descriptors sampled on a dense grid, with their locations.

    Attributes
    ----------
    descriptors : numpy.ndarray
        Shape ``(K, D)``, dtype float32.  ``D`` is 128 for intensity SIFT and
        384 for the three-channel colour variants.
    positions : numpy.ndarray
        Shape ``(K, 2)``, dtype float32, as ``(x, y)`` -- **column first**, and
        the *centre* of each support window.  With an even support size the
        centre falls on a half pixel (``x0 + 7.5`` for a 16-wide window), which
        is why these are floats rather than ints.  Coordinates are **relative to
        the array that was passed in**: for a proposal crop they are
        crop-relative, which is what the Phase 9 spatial pyramid needs; use
        :func:`recognition.color_sift.to_absolute_positions` to lift them back
        into image coordinates.
    descriptor_type : str
        ``"sift"``, ``"opponentsift"`` or ``"rgbsift"``.
    support_size : int
        Side of the square support window in pixels.
    step : int
        Grid spacing in pixels between neighbouring sampling locations.
    sigma : float or None
        The scale metadata of IJCV 2013 (1.2), carried through but not used to
        derive the support -- see the module docstring.
    scales : numpy.ndarray or None
        Shape ``(K,)`` when a multi-scale extractor fills it.  ``None`` here: the
        papers use "a single scale".
    """

    descriptors: np.ndarray
    positions: np.ndarray
    descriptor_type: str
    support_size: int
    step: int
    sigma: float | None = None
    scales: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.descriptors.ndim != 2:
            raise ValueError(f"descriptors must be (K, D), got {self.descriptors.shape}")
        if self.positions.ndim != 2 or self.positions.shape[1] != 2:
            raise ValueError(f"positions must be (K, 2), got {self.positions.shape}")
        if self.descriptors.shape[0] != self.positions.shape[0]:
            raise ValueError(
                f"{self.descriptors.shape[0]} descriptors but "
                f"{self.positions.shape[0]} positions"
            )

    @property
    def num_descriptors(self) -> int:
        """``K``."""
        return int(self.descriptors.shape[0])

    @property
    def dimension(self) -> int:
        """``D``."""
        return int(self.descriptors.shape[1])

    def describe(self) -> str:
        """One-line shape/size summary."""
        return (
            f"{self.descriptor_type}: descriptors={self.descriptors.shape} "
            f"positions={self.positions.shape} support={self.support_size} step={self.step}"
        )


def image_gradients(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradient magnitude and orientation of one image channel.

    Mathematical definition
    -----------------------
    Lowe 2004, Section 5 computes the gradient from pixel differences::

        gx(x, y) = I(x+1, y) - I(x-1, y)
        gy(x, y) = I(x, y+1) - I(x, y-1)
        m        = sqrt(gx^2 + gy^2)
        theta    = atan2(gy, gx)   mapped into [0, 2*pi)

    Orientation convention
    ----------------------
    **Unsigned is wrong here**: SIFT uses the *full* 0..2*pi range -- Lowe's
    orientation histogram has "36 bins covering the 360 degree range of
    orientations", and the descriptor's 8 bins likewise span 360 degrees, so a
    dark-to-light edge and its light-to-dark counterpart land in opposite bins.
    ``x`` increases to the right (columns) and ``y`` downwards (rows), so
    ``theta`` is measured from +x towards +y.

    Parameters
    ----------
    channel : numpy.ndarray
        Shape ``(H, W)``, floating point.

    Returns
    -------
    magnitude : numpy.ndarray
        Shape ``(H, W)``, float32, non-negative.
    orientation : numpy.ndarray
        Shape ``(H, W)``, float32, in ``[0, 2*pi)``.

    Notes
    -----
    IMPLEMENTATION NOTE:
        Central differences are used in the interior; at the border the
        one-sided difference of :func:`numpy.gradient` is used, which is the
        usual way to keep the arrays the same shape.  ``numpy.gradient`` returns
        the derivative per unit index, i.e. half the raw central difference
        Lowe writes; since the descriptor is normalised to unit length, that
        constant factor cancels exactly.
    """
    array = np.asarray(channel, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"channel must be (H, W), got {array.shape}")
    d_dy, d_dx = np.gradient(array)
    magnitude = np.hypot(d_dx, d_dy)
    orientation = np.mod(np.arctan2(d_dy, d_dx), 2.0 * np.pi)
    return magnitude.astype(np.float32), orientation.astype(np.float32)


def dense_sampling_grid(
    height: int,
    width: int,
    support_size: int = SIFT_SUPPORT_SIZE,
    step: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate the dense sampling locations of a ``(height, width)`` array.

    Reference
    ---------
    ICCV 2011, Section 4: "we sample descriptors at each pixel on a single
    scale" -- that is ``step = 1``.  No keypoint detector is involved.

    Border behaviour
    ----------------
    IMPLEMENTATION NOTE:
        Only windows that lie **entirely inside** the array are sampled; the
        image is not padded.  Padding would invent gradients at the border, and
        for a proposal crop it would invent image content that is not part of
        the proposal.  Consequently::

            K_x = floor((width  - support_size) / step) + 1   if width  >= support_size
            K_y = floor((height - support_size) / step) + 1   if height >= support_size
            K   = K_x * K_y                                    (0 if either is 0)

    Parameters
    ----------
    height, width : int
        Array shape.
    support_size : int
        Side of the square support window, in pixels.
    step : int
        Grid spacing in pixels.

    Returns
    -------
    anchors : numpy.ndarray
        Shape ``(K, 2)``, dtype int32, as ``(x0, y0)``: the top-left corner of
        each window, i.e. the window covers ``[y0, y0+support)`` x
        ``[x0, x0+support)``.
    positions : numpy.ndarray
        Shape ``(K, 2)``, dtype float32, as ``(x, y)``: the window *centres*,
        ``anchor + (support_size - 1) / 2``.

    Complexity
    ----------
    ``O(K)``.
    """
    if support_size < 1:
        raise ValueError(f"support_size must be >= 1, got {support_size}")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")
    if height < support_size or width < support_size:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0, 2), dtype=np.float32)

    y0 = np.arange(0, height - support_size + 1, step, dtype=np.int32)
    x0 = np.arange(0, width - support_size + 1, step, dtype=np.int32)
    grid_y, grid_x = np.meshgrid(y0, x0, indexing="ij")
    anchors = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=1).astype(np.int32)
    centre_offset = (support_size - 1) / 2.0
    positions = anchors.astype(np.float32) + np.float32(centre_offset)
    return anchors, positions


def normalize_sift_descriptors(
    descriptors: np.ndarray,
    clip_value: float = SIFT_CLIP_VALUE,
    min_norm: float = SIFT_MIN_NORM,
) -> np.ndarray:
    """Apply Lowe's three-step descriptor normalisation.

    Reference
    ---------
    Lowe 2004, Section 6.1: "the vector is normalized to unit length [...] we
    reduce the influence of large gradient magnitudes by thresholding the values
    in the unit feature vector to each be no larger than 0.2, and then
    renormalizing to unit length.  [...] The value of 0.2 was determined
    experimentally".

    Mathematical definition
    -----------------------
    ::

        v <- v / ||v||_2
        v <- min(v, 0.2)          element-wise
        v <- v / ||v||_2

    Parameters
    ----------
    descriptors : numpy.ndarray
        Shape ``(K, D)``, non-negative (histogram entries).
    clip_value : float
        The cap; Lowe's 0.2.  ``0`` or ``None``-like values are rejected.
    min_norm : float
        Raw rows with an L2 norm below this are returned as zeros.

    Returns
    -------
    numpy.ndarray
        Shape ``(K, D)``, float32.  Every kept row has unit L2 norm; a flat patch
        yields a zero row rather than NaNs or noise.

    Notes
    -----
    IMPLEMENTATION NOTE (``min_norm``):
        Lowe's procedure divides by the norm unconditionally, which is unstable
        for a patch with no gradient at all: a raw descriptor of pure rounding
        noise (norm ~1e-14) would be scaled up into a full-magnitude unit vector
        pointing in an arbitrary direction.  That is not hypothetical -- the O1
        and O2 opponent channels are identically zero on the grey axis.  Rows
        below ``min_norm`` are therefore emitted as zeros.  The threshold is on
        the *raw* norm in units of gradient magnitude, and at 1e-7 it is many
        orders of magnitude below anything an 8-bit image can produce, so no real
        patch is affected and contrast invariance is untouched.

    Complexity
    ----------
    ``O(K * D)``.
    """
    if clip_value <= 0:
        raise ValueError(f"clip_value must be > 0, got {clip_value}")
    array = np.asarray(descriptors, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"descriptors must be (K, D), got {array.shape}")

    def _unit(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0.0, 1.0, norms)

    empty_rows = np.linalg.norm(array, axis=1) < min_norm
    normalized = _unit(array)
    np.minimum(normalized, clip_value, out=normalized)
    normalized = _unit(normalized)
    normalized[empty_rows] = 0.0
    return normalized.astype(np.float32)


def _spatial_bin_weights(support_size: int, cells: int) -> list[list[tuple[int, float]]]:
    """Trilinear spatial weights: per sample offset, the (cell, weight) pairs.

    Lowe's rule "each entry into a bin is multiplied by a weight of ``1 - d``,
    where ``d`` is the distance of the sample from the central value of the bin
    measured in units of the histogram bin spacing" applied along one axis.  Cell
    ``c`` covers ``cell_width`` samples and is centred at
    ``(c + 0.5) * cell_width - 0.5``; a sample contributes to the (at most two)
    cells whose centre lies within one cell width.

    Returns
    -------
    list of list of (int, float)
        Entry ``i`` holds the contributions of sample offset ``i`` along one
        axis.  The same table serves rows and columns, since the window is
        square.
    """
    cell_width = support_size / cells
    centres = [(cell + 0.5) * cell_width - 0.5 for cell in range(cells)]
    table: list[list[tuple[int, float]]] = []
    for offset in range(support_size):
        contributions: list[tuple[int, float]] = []
        for cell, centre in enumerate(centres):
            weight = 1.0 - abs(offset - centre) / cell_width
            if weight > 0.0:
                contributions.append((cell, weight))
        table.append(contributions)
    return table


def _orientation_planes(
    magnitude: np.ndarray, orientation: np.ndarray, bins: int
) -> np.ndarray:
    """Soft-assign every pixel's gradient into ``bins`` orientation planes.

    This is the orientation half of Lowe's trilinear interpolation, done once per
    image instead of once per descriptor: each pixel's magnitude is split between
    the two nearest orientation bin centres with weights ``1 - d``, where bin
    ``b`` is centred at ``b * 2*pi / bins`` and the axis wraps around.

    Returns
    -------
    numpy.ndarray
        Shape ``(H, W, bins)``, float32; ``sum over bins == magnitude``.
    """
    bin_width = 2.0 * np.pi / bins
    scaled = orientation.astype(np.float64) / bin_width
    lower = np.floor(scaled).astype(np.int64)
    fraction = scaled - lower
    lower_bin = np.mod(lower, bins)
    upper_bin = np.mod(lower + 1, bins)

    height, width = magnitude.shape
    planes = np.zeros((height, width, bins), dtype=np.float64)
    rows, columns = np.indices((height, width))
    planes[rows, columns, lower_bin] += magnitude * (1.0 - fraction)
    planes[rows, columns, upper_bin] += magnitude * fraction
    return planes.astype(np.float32)


def extract_dense_sift(
    channel: np.ndarray,
    *,
    step: int = 1,
    support_size: int = SIFT_SUPPORT_SIZE,
    cells: int = SIFT_SPATIAL_CELLS,
    orientation_bins: int = SIFT_ORIENTATION_BINS,
    clip_value: float = SIFT_CLIP_VALUE,
    sigma: float | None = None,
    descriptor_type: str = "sift",
) -> DenseDescriptorSet:
    """Compute upright SIFT descriptors on a dense grid over one channel.

    Reference
    ---------
    Lowe 2004, Section 6.1 for the descriptor; ICCV 2011 Section 4 for the dense
    sampling ("descriptors at each pixel on a single scale").

    Stages
    ------
    ::

        channel (H, W)
          -> gx, gy                       central differences
          -> magnitude, orientation       theta in [0, 2*pi)
          -> orientation planes (H, W, 8) soft assignment, weights 1 - d
          -> sampling grid (K, 2)         windows fully inside the array
          -> per window: 4x4 cells        spatial weights 1 - d, Gaussian window
          -> descriptors (K, 128)         L2 -> clip at 0.2 -> L2

    Parameters
    ----------
    channel : numpy.ndarray
        Shape ``(H, W)``, any numeric dtype; converted to float internally.
    step : int
        Grid spacing.  The papers use 1 ("at each pixel"); larger values are an
        ablation/efficiency knob and change ``K``, not ``D``.
    support_size : int
        Side of the sample array; Lowe's 16.
    cells, orientation_bins : int
        4 and 8 in the paper, giving ``D = cells^2 * orientation_bins = 128``.
    clip_value : float
        Lowe's 0.2.
    sigma : float or None
        Scale metadata to record (IJCV 2013 states 1.2); it does not alter the
        computation -- see the module docstring.
    descriptor_type : str
        Label stored in the result; the colour variants pass their own name.

    Returns
    -------
    DenseDescriptorSet
        ``descriptors`` ``(K, 128)`` float32, ``positions`` ``(K, 2)`` float32
        as ``(x, y)`` window centres relative to the input array.  A channel
        smaller than ``support_size`` in either axis yields ``K = 0`` with
        shapes ``(0, 128)`` and ``(0, 2)`` rather than an error.

    Complexity
    ----------
    ``O(H * W)`` for the gradients and orientation planes -- computed once and
    shared by every descriptor -- then ``O(K * support^2 * cells_per_axis)`` for
    the pooling, i.e. proportional to the number of (sample, cell) contributions.
    The Gaussian window and the spatial weight table are precomputed once.
    Memory is dominated by the ``(K, 128)`` output and the ``(H, W, 8)`` planes.
    """
    array = np.asarray(channel, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"channel must be (H, W), got {array.shape}")
    if cells < 1 or orientation_bins < 1:
        raise ValueError("cells and orientation_bins must be >= 1")

    dimension = cells * cells * orientation_bins
    height, width = array.shape
    anchors, positions = dense_sampling_grid(height, width, support_size, step)
    if anchors.shape[0] == 0:
        return DenseDescriptorSet(
            descriptors=np.zeros((0, dimension), dtype=np.float32),
            positions=positions,
            descriptor_type=descriptor_type,
            support_size=support_size,
            step=step,
            sigma=sigma,
        )

    magnitude, orientation = image_gradients(array)
    planes = _orientation_planes(magnitude, orientation, orientation_bins).astype(np.float64)

    # Gaussian window: Lowe uses sigma = half the descriptor window width,
    # centred on the window.  Precomputed once and reused for every location.
    centre = (support_size - 1) / 2.0
    window_sigma = support_size / 2.0
    offsets = np.arange(support_size, dtype=np.float64)
    gaussian_1d = np.exp(-0.5 * ((offsets - centre) / window_sigma) ** 2)
    gaussian_window = np.outer(gaussian_1d, gaussian_1d)

    weight_table = _spatial_bin_weights(support_size, cells)

    unique_y = np.unique(anchors[:, 1])
    unique_x = np.unique(anchors[:, 0])
    descriptors = np.zeros((unique_y.size, unique_x.size, cells, cells, orientation_bins))

    # One pass per sample offset inside the support window.  For each offset the
    # gathered block covers every sampling location at once, so the interpreted
    # loop is over the 16x16 window (a constant), never over K.
    for row_offset in range(support_size):
        row_contributions = weight_table[row_offset]
        if not row_contributions:
            continue
        rows = unique_y + row_offset
        for column_offset in range(support_size):
            column_contributions = weight_table[column_offset]
            if not column_contributions:
                continue
            columns = unique_x + column_offset
            block = planes[np.ix_(rows, columns)]  # (Ky, Kx, orientation_bins)
            weighted_block = block * gaussian_window[row_offset, column_offset]
            for row_cell, row_weight in row_contributions:
                for column_cell, column_weight in column_contributions:
                    descriptors[:, :, row_cell, column_cell, :] += (
                        row_weight * column_weight
                    ) * weighted_block

    flattened = descriptors.reshape(unique_y.size * unique_x.size, dimension)
    return DenseDescriptorSet(
        descriptors=normalize_sift_descriptors(flattened, clip_value),
        positions=positions,
        descriptor_type=descriptor_type,
        support_size=support_size,
        step=step,
        sigma=sigma,
    )

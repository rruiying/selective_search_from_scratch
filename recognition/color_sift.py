"""Phase 7: the colour SIFT variants -- OpponentSIFT and RGB-SIFT.

Sources
-------
* K. E. A. van de Sande, T. Gevers, C. G. M. Snoek, "Evaluating Color
  Descriptors for Object and Scene Recognition", IEEE TPAMI 32(9):1582-1596,
  2010 -- reference [26] of ICCV 2011 and [32] of IJCV 2013, and the software
  both papers used.
* van de Sande et al., ICCV 2011, Section 4: "We extract SIFT [18] and two
  recommended colour SIFTs from [26], OpponentSIFT and RGB-SIFT.  Software from
  [26] is used."

Opponent colour space, TPAMI 2010 eq. (11)
------------------------------------------
::

    O1 = (R - G) / sqrt(2)
    O2 = (R + G - 2B) / sqrt(6)
    O3 = (R + G + B) / sqrt(3)

"The intensity information is represented by channel O3 and the color
information by O1 and O2.  Due to the subtraction in O1 and O2, the offsets will
cancel out if they are equal for all channels (e.g. a white light source)."

OpponentSIFT, TPAMI 2010 Section III-C
--------------------------------------
    "OpponentSIFT describes all the channels in the opponent color space
     (eq. (11)) using SIFT descriptors.  The information in the O3 channel is
     equal to the intensity information, while the other channels describe the
     color information in the image.  These other channels do contain some
     intensity information, but due to the normalization of the SIFT descriptor
     they are invariant to changes in light intensity."

RGB-SIFT, same section
----------------------
    "For the RGB-SIFT descriptor, SIFT descriptors are computed for every RGB
     channel independently.  An interesting property of this descriptor, is that
     its descriptor values are equal to the transformed color SIFT descriptor.
     [...] as the RGB-SIFT and transformed color SIFT descriptors are equal, we
     will use the RGB-SIFT name throughout this paper."

Dimensionality
--------------
Both are "SIFT per channel, three channels".  The paper states the arithmetic
explicitly for the analogous HSV-SIFT -- "This gives 3x128 dimensions per
descriptor, 128 per channel" -- so with Lowe's 128-d descriptor both
OpponentSIFT and RGB-SIFT are ``3 * 128 = 384`` dimensions.  The 384 is derived
from that per-channel structure rather than printed for these two descriptors.

IMPLEMENTATION NOTE (per-channel normalisation):
    Each channel's 128-d block is normalised on its own with Lowe's
    L2 -> clip(0.2) -> L2 procedure, and the three blocks are then concatenated;
    the 384-d vector is *not* renormalised as a whole.  That is what makes the
    paper's invariance argument work -- "due to the normalization of the SIFT
    descriptor they [the O1/O2 channels] are invariant to changes in light
    intensity" holds only if each channel is normalised separately.

IMPLEMENTATION NOTE (Extended OpponentSIFT):
    IJCV 2013 uses "Extended OpponentSIFT [31]" rather than OpponentSIFT, where
    [31] is K. E. A. van de Sande and T. Gevers, "Illumination-invariant
    descriptors for discriminative visual object categorization", Technical
    report, University of Amsterdam, 2012.  That report is not available here,
    so the extension is **not** implemented and must not be assumed to equal
    OpponentSIFT.  What is implemented is the ICCV 2011 set: SIFT, OpponentSIFT
    and RGB-SIFT, all defined in TPAMI 2010.

Channel alignment
-----------------
All three channels share one sampling grid: the grid depends only on the array
shape, the support size and the step, so the ``K`` locations and their
``positions`` are identical per channel by construction, and block ``c`` of the
concatenated descriptor always belongs to channel ``c``.
"""

from __future__ import annotations

import numpy as np

from recognition.dense_sift import (
    SIFT_CLIP_VALUE,
    SIFT_DESCRIPTOR_DIMENSION,
    SIFT_ORIENTATION_BINS,
    SIFT_SPATIAL_CELLS,
    SIFT_SUPPORT_SIZE,
    DenseDescriptorSet,
    extract_dense_sift,
)
from selective_search.region import BBox

__all__ = [
    "OPPONENT_MATRIX",
    "COLOR_SIFT_DIMENSION",
    "DESCRIPTOR_TYPES",
    "to_opponent",
    "to_intensity",
    "extract_opponent_sift",
    "extract_rgb_sift",
    "extract_descriptors",
    "extract_proposal_descriptors",
    "to_absolute_positions",
]

#: TPAMI 2010 eq. (11) as a matrix: ``[O1, O2, O3]^T = OPPONENT_MATRIX @ [R, G, B]^T``.
OPPONENT_MATRIX = np.array(
    [
        [1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0), 0.0],
        [1.0 / np.sqrt(6.0), 1.0 / np.sqrt(6.0), -2.0 / np.sqrt(6.0)],
        [1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
    ],
    dtype=np.float64,
)

#: ``3 * 128`` -- three channels, one Lowe descriptor each.
COLOR_SIFT_DIMENSION = 3 * SIFT_DESCRIPTOR_DIMENSION

#: The descriptor types of ICCV 2011, Section 4.
DESCRIPTOR_TYPES: tuple[str, ...] = ("sift", "opponentsift", "rgbsift")


def _as_rgb_float(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB image, got shape {array.shape}")
    return array


def to_opponent(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to the opponent colour space of TPAMI 2010 eq. (11).

    Mathematical definition
    -----------------------
    ::

        O1 = (R - G) / sqrt(2)
        O2 = (R + G - 2B) / sqrt(6)
        O3 = (R + G + B) / sqrt(3)

    Parameters
    ----------
    image : numpy.ndarray
        Shape ``(H, W, 3)``, RGB, uint8 or float on the ``[0, 255]`` scale.

    Returns
    -------
    numpy.ndarray
        Shape ``(H, W, 3)``, dtype float32, channels ordered ``(O1, O2, O3)``.
        Values are **not** rescaled into ``[0, 255]``: ``O1`` and ``O2`` are
        signed by construction, and SIFT only uses derivatives of the channel,
        so any affine rescaling would be discarded anyway.

    Notes
    -----
    This is a different use of "opponent" from Phase 3's colour spaces: there the
    converted image is *histogrammed*, so channels are mapped to a fixed 8-bit
    range; here it is only differentiated.
    """
    rgb = _as_rgb_float(image)
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    # IMPLEMENTATION NOTE: written as the three explicit expressions of eq. (11)
    # rather than as a matrix product with OPPONENT_MATRIX. They are algebraically
    # identical, but the matrix product accumulates R*(1/sqrt2) + G*(-1/sqrt2) and
    # leaves ~1e-14 of rounding noise where the algebra gives exactly zero. On the
    # grey axis (R == G == B) O1 and O2 must vanish *exactly*, otherwise the
    # descriptor normalisation would amplify that noise into a full-magnitude
    # unit vector. OPPONENT_MATRIX remains as the documented definition and the
    # tests check the two agree.
    opponent_1 = (red - green) / np.sqrt(2.0)
    opponent_2 = (red + green - 2.0 * blue) / np.sqrt(6.0)
    opponent_3 = (red + green + blue) / np.sqrt(3.0)
    return np.stack([opponent_1, opponent_2, opponent_3], axis=2).astype(np.float32)


def to_intensity(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to the single intensity channel used by plain SIFT.

    IMPLEMENTATION NOTE:
        Neither Selective Search paper states how intensity is obtained.  TPAMI
        2010 notes that "the information in the O3 channel is equal to the
        intensity information", i.e. intensity is proportional to ``R + G + B``.
        Because SIFT normalises its descriptor, any positive scaling of the
        channel leaves the descriptor unchanged -- only the *relative* channel
        weights matter.  For consistency with Phase 3, which already defines an
        ``intensity`` colour space, this uses the same ITU-R BT.601 luma
        ``0.299 R + 0.587 G + 0.114 B``.  Using ``O3`` instead is a one-line
        change and would weight the channels equally.

    Parameters
    ----------
    image : numpy.ndarray
        Shape ``(H, W, 3)`` or ``(H, W)``; a 2-D array is returned unchanged.

    Returns
    -------
    numpy.ndarray
        Shape ``(H, W)``, dtype float32.
    """
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 2:
        return array.astype(np.float32)
    rgb = _as_rgb_float(array)
    return (rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float64)).astype(np.float32)


def _extract_per_channel(
    channels: np.ndarray,
    descriptor_type: str,
    *,
    step: int,
    support_size: int,
    cells: int,
    orientation_bins: int,
    clip_value: float,
    sigma: float | None,
) -> DenseDescriptorSet:
    """Run dense SIFT on every channel and concatenate the per-channel blocks."""
    per_channel: list[DenseDescriptorSet] = [
        extract_dense_sift(
            channels[:, :, index],
            step=step,
            support_size=support_size,
            cells=cells,
            orientation_bins=orientation_bins,
            clip_value=clip_value,
            sigma=sigma,
            descriptor_type=descriptor_type,
        )
        for index in range(channels.shape[2])
    ]
    positions = per_channel[0].positions
    for result in per_channel[1:]:
        # Guaranteed by construction (same shape, support and step); asserted so
        # a future change cannot silently misalign the concatenated blocks.
        if not np.array_equal(result.positions, positions):
            raise RuntimeError("channel sampling grids disagree")
    descriptors = np.concatenate([result.descriptors for result in per_channel], axis=1)
    return DenseDescriptorSet(
        descriptors=descriptors.astype(np.float32, copy=False),
        positions=positions,
        descriptor_type=descriptor_type,
        support_size=support_size,
        step=step,
        sigma=sigma,
    )


def extract_opponent_sift(
    image: np.ndarray,
    *,
    step: int = 1,
    support_size: int = SIFT_SUPPORT_SIZE,
    cells: int = SIFT_SPATIAL_CELLS,
    orientation_bins: int = SIFT_ORIENTATION_BINS,
    clip_value: float = SIFT_CLIP_VALUE,
    sigma: float | None = None,
) -> DenseDescriptorSet:
    """OpponentSIFT: dense SIFT on each of ``O1``, ``O2``, ``O3``, concatenated.

    Reference
    ---------
    TPAMI 2010, Section III-C (quoted in the module docstring); ICCV 2011,
    Section 4 selects it as one of "two recommended colour SIFTs".

    Parameters
    ----------
    image : numpy.ndarray
        Shape ``(H, W, 3)`` RGB.
    step, support_size, cells, orientation_bins, clip_value, sigma
        As for :func:`recognition.dense_sift.extract_dense_sift`.

    Returns
    -------
    DenseDescriptorSet
        ``descriptors`` ``(K, 384)`` float32 -- blocks ``[0:128] = O1``,
        ``[128:256] = O2``, ``[256:384] = O3``, each independently normalised --
        and ``positions`` ``(K, 2)``, shared by all three channels.

    Complexity
    ----------
    Three times the cost of one intensity extraction: ``O(3 * H * W)`` for the
    gradients plus ``O(3 * K * support^2 * cells)`` for the pooling.
    """
    return _extract_per_channel(
        to_opponent(image),
        "opponentsift",
        step=step,
        support_size=support_size,
        cells=cells,
        orientation_bins=orientation_bins,
        clip_value=clip_value,
        sigma=sigma,
    )


def extract_rgb_sift(
    image: np.ndarray,
    *,
    step: int = 1,
    support_size: int = SIFT_SUPPORT_SIZE,
    cells: int = SIFT_SPATIAL_CELLS,
    orientation_bins: int = SIFT_ORIENTATION_BINS,
    clip_value: float = SIFT_CLIP_VALUE,
    sigma: float | None = None,
) -> DenseDescriptorSet:
    """RGB-SIFT: dense SIFT on each of ``R``, ``G``, ``B``, concatenated.

    Reference
    ---------
    TPAMI 2010, Section III-C: "SIFT descriptors are computed for every RGB
    channel independently", and the paper notes this is numerically identical to
    transformed-colour SIFT because SIFT already differentiates (killing the
    offset) and normalises (killing the scale).

    Returns
    -------
    DenseDescriptorSet
        ``descriptors`` ``(K, 384)`` float32 -- blocks ``[0:128] = R``,
        ``[128:256] = G``, ``[256:384] = B`` -- and ``positions`` ``(K, 2)``.
    """
    return _extract_per_channel(
        _as_rgb_float(image).astype(np.float32),
        "rgbsift",
        step=step,
        support_size=support_size,
        cells=cells,
        orientation_bins=orientation_bins,
        clip_value=clip_value,
        sigma=sigma,
    )


def extract_descriptors(
    image: np.ndarray,
    descriptor_type: str = "sift",
    *,
    step: int = 1,
    support_size: int = SIFT_SUPPORT_SIZE,
    cells: int = SIFT_SPATIAL_CELLS,
    orientation_bins: int = SIFT_ORIENTATION_BINS,
    clip_value: float = SIFT_CLIP_VALUE,
    sigma: float | None = None,
) -> DenseDescriptorSet:
    """Extract one of the three ICCV 2011 descriptor types from an RGB image.

    Parameters
    ----------
    image : numpy.ndarray
        Shape ``(H, W, 3)`` RGB (``(H, W)`` is accepted for ``"sift"``).
    descriptor_type : str
        One of :data:`DESCRIPTOR_TYPES`: ``"sift"`` (128-d, intensity),
        ``"opponentsift"`` (384-d) or ``"rgbsift"`` (384-d).

    Returns
    -------
    DenseDescriptorSet
        ``(K, 128)`` or ``(K, 384)`` descriptors with shared ``(K, 2)``
        positions.
    """
    if descriptor_type not in DESCRIPTOR_TYPES:
        raise ValueError(
            f"unknown descriptor_type {descriptor_type!r}; expected one of {DESCRIPTOR_TYPES}"
        )
    if descriptor_type == "sift":
        return extract_dense_sift(
            to_intensity(image),
            step=step,
            support_size=support_size,
            cells=cells,
            orientation_bins=orientation_bins,
            clip_value=clip_value,
            sigma=sigma,
            descriptor_type="sift",
        )
    if descriptor_type == "opponentsift":
        return extract_opponent_sift(
            image,
            step=step,
            support_size=support_size,
            cells=cells,
            orientation_bins=orientation_bins,
            clip_value=clip_value,
            sigma=sigma,
        )
    return extract_rgb_sift(
        image,
        step=step,
        support_size=support_size,
        cells=cells,
        orientation_bins=orientation_bins,
        clip_value=clip_value,
        sigma=sigma,
    )


def extract_proposal_descriptors(
    image: np.ndarray,
    box: BBox | np.ndarray | tuple[int, int, int, int],
    descriptor_type: str = "sift",
    **kwargs: object,
) -> DenseDescriptorSet:
    """Extract descriptors inside one proposal window.

    The crop is ``image[y1:y2, x1:x2]`` -- the internal ``[x1, y1, x2, y2)``
    convention needs no conversion, which is the point of using one half-open
    convention throughout.

    Coordinate convention
    ---------------------
    Returned ``positions`` are **crop-relative**: ``(0, 0)`` is the top-left of
    the proposal, not of the image.  That is what the Phase 9 spatial pyramid
    needs, since it divides the *proposal* into 1x1, 2x2, 3x3 and 4x4 cells.  Use
    :func:`to_absolute_positions` to convert to image coordinates.

    Small proposals
    ---------------
    A crop smaller than ``support_size`` along either axis yields ``K = 0`` --
    ``descriptors`` of shape ``(0, D)`` and ``positions`` of shape ``(0, 2)`` --
    rather than an error, because no full support window fits and padding would
    invent content outside the proposal.  Callers must therefore be prepared for
    empty descriptor sets; the paper's own protocol drops boxes narrower than 20
    pixels before this stage (see ``detection.bbox.filter_boxes_by_min_size``).

    Parameters
    ----------
    image : numpy.ndarray
        Shape ``(H, W, 3)``.
    box : BBox, ndarray of shape (4,), or tuple
        ``[x1, y1, x2, y2)``.
    descriptor_type : str
        See :func:`extract_descriptors`.
    **kwargs
        Forwarded to :func:`extract_descriptors`.

    Returns
    -------
    DenseDescriptorSet
    """
    if isinstance(box, BBox):
        x1, y1, x2, y2 = box.as_tuple()
    else:
        coordinates = np.asarray(box).reshape(-1)
        if coordinates.size != 4:
            raise ValueError(f"box must have 4 coordinates, got {coordinates.size}")
        x1, y1, x2, y2 = (int(value) for value in coordinates)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"box [{x1}, {y1}, {x2}, {y2}) is empty or inverted")

    array = np.asarray(image)
    crop = array[y1:y2, x1:x2]
    return extract_descriptors(crop, descriptor_type, **kwargs)  # type: ignore[arg-type]


def to_absolute_positions(
    positions: np.ndarray, box: BBox | np.ndarray | tuple[int, int, int, int]
) -> np.ndarray:
    """Shift crop-relative ``(x, y)`` positions into whole-image coordinates.

    Parameters
    ----------
    positions : numpy.ndarray
        Shape ``(K, 2)``, crop-relative, as returned by
        :func:`extract_proposal_descriptors`.
    box : BBox, ndarray or tuple
        The proposal the crop came from, ``[x1, y1, x2, y2)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(K, 2)``, float32, in image coordinates.
    """
    if isinstance(box, BBox):
        x1, y1 = box.x1, box.y1
    else:
        coordinates = np.asarray(box).reshape(-1)
        x1, y1 = int(coordinates[0]), int(coordinates[1])
    array = np.asarray(positions, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"positions must be (K, 2), got {array.shape}")
    return array + np.asarray([x1, y1], dtype=np.float32)

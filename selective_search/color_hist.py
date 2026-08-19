"""Phase 3: the regional **colour** histogram used by Selective Search grouping.

Reference
---------
J. R. R. Uijlings, K. E. A. van de Sande, T. Gevers, A. W. M. Smeulders,
"Selective Search for Object Recognition", IJCV 2013, Section 3.2:

    "s_colour(r_i, r_j) measures colour similarity.  Specifically, for each
     region we obtain one-dimensional colour histograms for each colour channel
     using 25 bins, which we found to work well.  This leads to a colour
     histogram C_i = {c_i^1, ..., c_i^n} for each region r_i with dimensionality
     n = 75 when three colour channels are used.  The colour histograms are
     normalised using the L1 norm."

The similarity itself (eq. (1), histogram intersection) is Phase 4 and is not
implemented here; propagation through the hierarchy (eq. (2)) lives in
:func:`selective_search.histogram.merge_histograms`.

Which paper defines this
------------------------
IMPLEMENTATION NOTE:
    The colour histogram is an **IJCV 2013 feature only**.  The earlier
    formulation, van de Sande et al., ICCV 2011, Section 3.1, uses no colour
    histogram at all: there "S(a, b) = S_size(a, b) + S_texture(a, b)", so colour
    enters only through the choice of colour *space*.  This module therefore
    reproduces IJCV 2013; the ICCV 2011 grouping can be obtained later by
    disabling the colour term, not by changing this descriptor.

Descriptor layout
-----------------
``D_color = C * bins`` -- 75 for a 3-channel space with the paper's 25 bins, 25
for the single-channel ``intensity`` / ``hue`` spaces.  Channel-major::

    index(channel c, bin b) = c * bins + b

Binning
-------
IMPLEMENTATION NOTE:
    The paper fixes the bin *count* (25) but not the bin *edges*.  Bins here span
    the fixed 8-bit range ``[0, 256)`` of the colour-space image produced by
    :mod:`selective_search.color_space`, so every region of every image is binned
    identically.  Image- or region-dependent edges would make the histogram
    intersection of eq. (1) and the merge rule of eq. (2) compare incompatible
    bins.  The reference pipeline is 8-bit ranged too: its colour-space image is
    handed to ``mexFelzenSegmentIndex``, which accepts ``uint8`` only.
"""

from __future__ import annotations

import numpy as np

from selective_search.histogram import (
    accumulate_region_histograms,
    l1_normalize_rows,
    region_code_map,
)
from selective_search.region import Region

__all__ = [
    "COLOR_HISTOGRAM_BINS",
    "color_histogram_dimension",
    "compute_color_histograms",
    "attach_color_histograms",
]

#: Bins per channel.  Paper-defined: IJCV 2013, Section 3.2 ("using 25 bins").
COLOR_HISTOGRAM_BINS = 25

#: Upper end of the fixed binning range (8-bit levels are ``0 .. 255``).
_VALUE_RANGE = 256.0


def color_histogram_dimension(num_channels: int, bins: int = COLOR_HISTOGRAM_BINS) -> int:
    """Return ``D_color = C * bins`` (75 for 3 channels with the paper's 25 bins)."""
    return num_channels * bins


def compute_color_histograms(
    color_image: np.ndarray,
    label_map: np.ndarray,
    *,
    bins: int = COLOR_HISTOGRAM_BINS,
) -> dict[int, np.ndarray]:
    """Compute one L1-normalised colour histogram per region.

    Reference
    ---------
    Uijlings et al., IJCV 2013, Section 3.2 (quoted in the module docstring).

    Mathematical definition
    -----------------------
    For region ``r``, channel ``c`` and bin ``b``::

        n_r[c, b] = #{ p in r : floor(I_c(p) * bins / 256) == b }
        C_r       = concat_c n_r[c, :] / sum(n_r)          (L1 norm, eq. (1) input)

    Every pixel contributes exactly ``C`` counts (one per channel), so
    ``sum(n_r) = C * |r|`` -- the property that makes eq. (2) exact.

    Parameters
    ----------
    color_image : numpy.ndarray
        Shape ``(H, W, C)`` on the ``[0, 255]`` scale, already converted to the
        active colour space by
        :func:`selective_search.color_space.convert_color_space`.  A ``(H, W)``
        array is accepted and treated as ``C = 1``.
    label_map : numpy.ndarray
        Shape ``(H, W)``, integer, non-negative; the Phase 1 output.
    bins : int
        Bins per channel; defaults to the paper's 25.

    Returns
    -------
    dict[int, numpy.ndarray]
        Region id -> ``(C * bins,)`` float32 histogram summing to 1.  Keys are the
        distinct labels of ``label_map``, in increasing order.

    Shape notes
    -----------
    ``(H, W, C)`` + ``(H, W)`` -> ``R`` vectors of length ``D_color``.
    Conceptually this is an ``(R, D_color)`` matrix; it is returned as a dict
    because Phase 5 adds and retires region ids as it merges.

    Complexity
    ----------
    ``O(H * W * C)`` -- one quantisation pass and a single ``bincount`` over all
    ``H*W*C`` contributions, plus ``O(H W log H W)`` for the region-code map.
    Memory ``O(H*W*C)`` temporaries and ``O(R * D_color)`` output.  No per-region
    image scan ever happens.
    """
    if bins <= 0:
        raise ValueError(f"bins must be positive, got {bins}")
    image = np.asarray(color_image, dtype=np.float32)
    if image.ndim == 2:
        image = image[:, :, np.newaxis]
    if image.ndim != 3:
        raise ValueError(f"color_image must be (H, W) or (H, W, C), got {image.shape}")
    labels = np.asarray(label_map)
    if labels.shape != image.shape[:2]:
        raise ValueError(
            f"label_map {labels.shape} does not match image {image.shape[:2]}"
        )

    height, width, num_channels = image.shape
    codes, ids = region_code_map(labels)
    num_regions = int(ids.size)
    dimension = color_histogram_dimension(num_channels, bins)

    # Quantise every channel into [0, bins) and fold the channel offset into the
    # bin index, so all C * H * W contributions can go through one bincount.
    quantised = np.floor(image * (bins / _VALUE_RANGE)).astype(np.int64)
    np.clip(quantised, 0, bins - 1, out=quantised)
    channel_offsets = np.arange(num_channels, dtype=np.int64) * bins
    bin_indices = (quantised + channel_offsets).reshape(-1)  # (H*W*C,)
    pixel_codes = np.repeat(codes.reshape(-1), num_channels)  # matching order

    counts = accumulate_region_histograms(pixel_codes, bin_indices, num_regions, dimension)
    histograms = l1_normalize_rows(counts)
    return {int(region_id): histograms[code] for code, region_id in enumerate(ids.tolist())}


def attach_color_histograms(
    regions: dict[int, Region],
    color_image: np.ndarray,
    label_map: np.ndarray,
    *,
    bins: int = COLOR_HISTOGRAM_BINS,
) -> dict[int, Region]:
    """Fill in ``Region.color_hist`` for every region, in place.

    The mutation is deliberate and explicit -- ``Region`` was declared mutable in
    Phase 2 exactly so Phase 3 could populate its two descriptor slots -- but it
    is confined to this function; :func:`compute_color_histograms` stays pure.

    Parameters
    ----------
    regions : dict[int, Region]
        From :func:`selective_search.region.build_regions`.  Its key set must
        equal the label set of ``label_map``.
    color_image, label_map, bins
        As for :func:`compute_color_histograms`.

    Returns
    -------
    dict[int, Region]
        The same dict, for chaining.  Region geometry (``id``, ``size``,
        ``bbox``) is never touched.
    """
    histograms = compute_color_histograms(color_image, label_map, bins=bins)
    if set(histograms) != set(regions):
        raise ValueError(
            "regions and label_map disagree: "
            f"{len(set(regions) - set(histograms))} region ids are absent from the "
            f"label map and {len(set(histograms) - set(regions))} labels have no region"
        )
    for region_id, histogram in histograms.items():
        regions[region_id].color_hist = histogram
    return regions

"""Shared histogram primitives for the Phase 3 regional descriptors.

Both regional descriptors of Selective Search -- the colour histogram and the
texture histogram -- are built the same way: quantise a per-pixel quantity into
bins, accumulate one count per pixel into the histogram of the region that owns
the pixel, then L1-normalise.  Only the *quantity* differs (channel value vs.
oriented Gaussian-derivative response), so the machinery lives here and the two
paper-specific definitions live in :mod:`selective_search.color_hist` and
:mod:`selective_search.texture_hist`.

Reference
---------
J. R. R. Uijlings, K. E. A. van de Sande, T. Gevers, A. W. M. Smeulders,
"Selective Search for Object Recognition", IJCV 2013, Section 3.2:

* "The colour histograms are normalised using the L1 norm." (likewise for the
  texture histograms)
* eq. (2), the propagation rule used when regions r_i and r_j merge into r_t::

      C_t = (size(r_i) * C_i + size(r_j) * C_j) / (size(r_i) + size(r_j))

  and "Texture histograms are efficiently propagated through the hierarchy in
  the same way as the colour histograms."

Shape notes
-----------
Histograms are ``(D,)`` float32 vectors, one per region, held in a
``dict[int, np.ndarray]`` keyed by region id.  Internally the accumulation works
on a dense ``(R, D)`` matrix because that is what ``numpy.bincount`` produces;
the dict is the public form because Phase 5 adds and retires region ids.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "l1_normalize_rows",
    "region_code_map",
    "accumulate_region_histograms",
    "merge_histograms",
]


def region_code_map(label_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map arbitrary region labels onto dense row indices ``0 .. R-1``.

    The descriptor accumulation needs a *dense* row index per pixel, while region
    ids may be any non-negative integers (Phase 2 never remaps them).

    Parameters
    ----------
    label_map : numpy.ndarray
        Shape ``(H, W)``, integer labels.

    Returns
    -------
    codes : numpy.ndarray
        Shape ``(H, W)``, dtype int64, values in ``[0, R)``.
    ids : numpy.ndarray
        Shape ``(R,)``, the distinct labels in increasing order; ``ids[c]`` is the
        region id of code ``c``.

    Complexity
    ----------
    ``O(H W log(H W))`` (one ``numpy.unique``), ``O(H W)`` memory.
    """
    ids, inverse = np.unique(label_map, return_inverse=True)
    return inverse.reshape(label_map.shape).astype(np.int64, copy=False), ids


def l1_normalize_rows(histograms: np.ndarray) -> np.ndarray:
    """L1-normalise each row so it sums to one.

    Mathematical definition
    -----------------------
    ``h <- h / sum(h)`` for every row, i.e. ``||h||_1 = 1`` (all entries are
    non-negative counts, so the L1 norm is just the sum).

    Zero-mass rows -- possible only for a degenerate empty region -- are left as
    all-zeros rather than becoming NaN.  No epsilon is added to non-zero rows, so
    a normalised histogram sums to exactly 1 up to float32 rounding.

    Parameters
    ----------
    histograms : numpy.ndarray
        Shape ``(R, D)``, non-negative.

    Returns
    -------
    numpy.ndarray
        Shape ``(R, D)``, dtype float32.

    Notes
    -----
    The *whole* descriptor is normalised, not each per-channel block separately.
    That is what makes the histogram intersection of IJCV 2013 eqs. (1) and (3)
    land in ``[0, 1]``, so it can be summed with the size and fill similarities
    of eqs. (4) and (5) without weights (eq. (6)).  It is also what makes the
    merge rule of eq. (2) exact -- see :func:`merge_histograms`.
    """
    totals = histograms.sum(axis=1, keepdims=True)
    # Guard only the zero rows; every other row is divided by its exact mass.
    safe_totals = np.where(totals == 0, 1.0, totals)
    return (histograms / safe_totals).astype(np.float32, copy=False)


def accumulate_region_histograms(
    region_codes: np.ndarray,
    bin_indices: np.ndarray,
    num_regions: int,
    num_bins: int,
) -> np.ndarray:
    """Accumulate one count per pixel into the histogram of its own region.

    Purpose
    -------
    This is the "one pass over the pixels" that replaces the naive
    ``for region: image[label_map == region.id]`` loop, which would rescan the
    whole image once per region.

    Mathematical definition
    -----------------------
    ``out[r, b] = #{ p : region_codes[p] == r and bin_indices[p] == b }``

    Parameters
    ----------
    region_codes : numpy.ndarray
        Shape ``(P,)``, integer, values in ``[0, num_regions)``.  The row each
        pixel contributes to.  ``P`` is ``H*W`` per contribution plane, and the
        caller passes the same codes tiled once per plane (channel, or
        channel x orientation).
    bin_indices : numpy.ndarray
        Shape ``(P,)``, integer, values in ``[0, num_bins)``.  Which column each
        pixel contributes to.  The caller is responsible for having already
        folded any channel/orientation offset into this index.
    num_regions : int
        ``R``, the number of rows of the output.
    num_bins : int
        ``D``, the number of columns of the output.

    Returns
    -------
    numpy.ndarray
        Shape ``(R, D)``, dtype float64 (raw, un-normalised counts).

    Complexity
    ----------
    ``O(P)`` time and ``O(R * D)`` memory: a single ``bincount`` over the flat
    index ``region_codes * D + bin_indices``.

    IMPLEMENTATION NOTE:
        ``bincount`` on a folded 1-D index is used instead of ``np.add.at`` on a
        2-D array because it is roughly an order of magnitude faster -- the
        unbuffered ``ufunc.at`` path is notoriously slow.
    """
    if region_codes.shape != bin_indices.shape:
        raise ValueError(
            f"region_codes {region_codes.shape} and bin_indices {bin_indices.shape} "
            "must have the same shape"
        )
    flat_index = region_codes.astype(np.int64, copy=False) * num_bins + bin_indices
    counts = np.bincount(flat_index, minlength=num_regions * num_bins)
    return counts.reshape(num_regions, num_bins).astype(np.float64, copy=False)


def merge_histograms(
    histogram_a: np.ndarray,
    size_a: int,
    histogram_b: np.ndarray,
    size_b: int,
) -> np.ndarray:
    """Propagate a normalised histogram through a merge, without touching pixels.

    Reference
    ---------
    Uijlings et al., IJCV 2013, Section 3.2, eq. (2)::

        C_t = (size(r_i) * C_i + size(r_j) * C_j) / (size(r_i) + size(r_j))

    stated there for colour and extended verbatim to texture ("propagated
    through the hierarchy in the same way").

    Why it is exact
    ---------------
    Let ``n_a`` be the raw count vector of region ``a``.  Every pixel of a region
    contributes the *same* number of counts ``m`` to the descriptor -- ``m = C``
    for the colour histogram (one count per channel) and ``m = C * O`` for the
    texture histogram (one count per channel and orientation) -- so the total
    mass of ``n_a`` is exactly ``m * |a|`` and ``h_a = n_a / (m |a|)``.  Regions
    are disjoint, so the merged region's counts are ``n_a + n_b`` and::

        h_t = (n_a + n_b) / (m (|a| + |b|))
            = (|a| h_a + |b| h_b) / (|a| + |b|)

    which is eq. (2).  The identity depends on the descriptor being normalised as
    a whole and on every pixel contributing equal mass -- both true here -- so it
    reproduces the from-pixels histogram exactly (up to float rounding), which
    ``tests/test_color_hist.py`` and ``tests/test_texture_hist.py`` check.

    Parameters
    ----------
    histogram_a, histogram_b : numpy.ndarray
        Shape ``(D,)``, L1-normalised.
    size_a, size_b : int
        Region sizes in pixels; must be positive.

    Returns
    -------
    numpy.ndarray
        Shape ``(D,)``, dtype float32, again L1-normalised (its mass is the
        weighted average of two unit masses).

    Complexity
    ----------
    ``O(D)`` -- no image access at all, which is the whole point of eq. (2) and
    what keeps Phase 5's grouping loop affordable.
    """
    if histogram_a.shape != histogram_b.shape:
        raise ValueError(
            f"histogram shapes disagree: {histogram_a.shape} vs {histogram_b.shape}"
        )
    if size_a <= 0 or size_b <= 0:
        raise ValueError(f"region sizes must be positive, got {size_a} and {size_b}")
    total = size_a + size_b
    merged = (size_a * histogram_a.astype(np.float64) + size_b * histogram_b.astype(np.float64))
    return (merged / total).astype(np.float32, copy=False)

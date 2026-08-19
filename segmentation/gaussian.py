"""Separable Gaussian pre-smoothing, implemented from scratch with NumPy.

Reference
---------
P. F. Felzenszwalb and D. P. Huttenlocher, "Efficient Graph-Based Image
Segmentation", IJCV 59(2):167-181, 2004, Section 5:

    "In general we use a Gaussian filter to smooth the image slightly before
     computing the edge weights, in order to compensate for digitization
     artifacts.  We always use a Gaussian with sigma = 0.8, which does not
     produce any visible change to the image but helps remove artifacts."

Mathematical definition
-----------------------
The 2-D isotropic Gaussian is separable::

    G_sigma(x, y) = (1 / (2 pi sigma^2)) exp(-(x^2 + y^2) / (2 sigma^2))
                  = g_sigma(x) * g_sigma(y)

so a 2-D convolution is performed as two 1-D convolutions (rows, then columns),
costing ``O(H * W * C * 2 * (2r+1))`` instead of ``O(H * W * C * (2r+1)^2)``.

IMPLEMENTATION NOTE:
    The paper only fixes ``sigma = 0.8``; it does not specify the kernel
    truncation radius or the border handling.  Those two choices were taken from
    the authors' released implementation (``segment.zip`` v1.0, GPL, from
    http://cs.brown.edu/people/pfelzens/segment/), which this module reproduces:

    * ``filter.h`` builds the half-kernel with ``len = ceil(sigma * WIDTH) + 1``
      and ``WIDTH 4.0``, i.e. a radius of ``ceil(4 * sigma)`` -- our
      ``truncate = 4.0`` default;
    * ``filter.h::normalize`` divides by ``mask[0] + 2 * sum(mask[1:])``, i.e.
      the *full* symmetric kernel integrates to one -- our renormalisation, which
      also guarantees a constant image is preserved exactly;
    * ``convolve.h::convolve_even`` clamps the sample index with
      ``max(x-i, 0)`` / ``min(x+i, width-1)``, i.e. replicated borders -- our
      ``border_mode = "edge"`` default.

    All three are parameters here rather than hard-coded constants.  With
    ``border_mode="edge"`` the whole Phase 1 pipeline reproduces the reference
    implementation's segmentation exactly (verified pixel-wise; see the README).

Shape notes
-----------
``(H, W)`` -> ``(H, W)`` and ``(H, W, C)`` -> ``(H, W, C)``; smoothing never
changes the array shape, only its values.  The output is floating point.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np

__all__ = ["gaussian_kernel_1d", "gaussian_blur", "BORDER_MODES"]

logger = logging.getLogger(__name__)

#: The ``numpy.pad`` modes this module is allowed to use.  Spelled as a
#: ``Literal`` so that the mode reaching ``numpy.pad`` is statically checked.
PadMode = Literal["reflect", "symmetric", "edge"]

#: Supported border-handling modes, mapped to the corresponding ``numpy.pad``
#: mode.
#:
#: * ``"reflect"``  -> ``d c b | a b c d`` (edge sample not repeated)
#: * ``"symmetric"``-> ``c b a | a b c d`` (edge sample repeated)
#: * ``"edge"``     -> ``a a a | a b c d`` (replicate / clamp)
BORDER_MODES: dict[str, PadMode] = {
    "reflect": "reflect",
    "symmetric": "symmetric",
    "edge": "edge",
}


def gaussian_kernel_1d(sigma: float, truncate: float = 4.0) -> np.ndarray:
    """Build a normalised, truncated 1-D Gaussian kernel.

    Mathematical definition
    -----------------------
    For ``i in {-r, ..., r}`` with ``r = ceil(truncate * sigma)``::

        g[i] = exp(-0.5 * (i / sigma)^2)      then      g <- g / sum(g)

    Renormalising after truncation guarantees ``sum(g) == 1``, i.e. the filter
    has unit DC gain and leaves constant images unchanged.

    Parameters
    ----------
    sigma : float
        Standard deviation in pixels; must be > 0.
    truncate : float
        Kernel is truncated at ``truncate`` standard deviations.

    Returns
    -------
    numpy.ndarray
        Shape ``(2r + 1,)``, dtype float64, symmetric, summing to 1.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if truncate <= 0:
        raise ValueError(f"truncate must be > 0, got {truncate}")
    radius = int(np.ceil(truncate * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    return kernel / kernel.sum()


def _convolve_1d(array: np.ndarray, kernel: np.ndarray, axis: int, border_mode: str) -> np.ndarray:
    """Convolve ``array`` with a 1-D ``kernel`` along ``axis``.

    Parameters
    ----------
    array : numpy.ndarray
        Any float array.
    kernel : numpy.ndarray
        Shape ``(2r + 1,)``, symmetric (so correlation == convolution).
    axis : int
        Axis along which to filter.
    border_mode : str
        Key of :data:`BORDER_MODES`.

    Returns
    -------
    numpy.ndarray
        Same shape as ``array``, dtype float64.

    Notes
    -----
    IMPLEMENTATION NOTE:
        The convolution is a sum of ``2r+1`` shifted slices of the padded array.
        This is ~15 vectorised adds for sigma = 0.8, which is far faster than a
        per-pixel Python loop and keeps the code dependency-free (we deliberately
        do not call ``scipy.ndimage.gaussian_filter``, since smoothing is part of
        the method being reproduced).
    """
    radius = kernel.shape[0] // 2
    if radius == 0:
        return array.astype(np.float64, copy=True)

    mode: PadMode = BORDER_MODES[border_mode]
    length = array.shape[axis]
    if mode == "reflect" and length < 2:
        # numpy's 'reflect' is undefined for a length-1 axis; replicating the
        # single sample is the only sensible interpretation.
        mode = "edge"

    pad_width = [(0, 0)] * array.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(array, pad_width, mode=mode)

    result = np.zeros(array.shape, dtype=np.float64)
    selector: list[slice] = [slice(None)] * array.ndim
    for offset, coefficient in enumerate(kernel):
        selector[axis] = slice(offset, offset + length)
        result += coefficient * padded[tuple(selector)]
    return result


def gaussian_blur(
    image: np.ndarray,
    sigma: float,
    *,
    truncate: float = 4.0,
    border_mode: str = "edge",
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Smooth an image with an isotropic Gaussian (separable implementation).

    Reference
    ---------
    Felzenszwalb & Huttenlocher, IJCV 2004, Section 5 (``sigma = 0.8``).

    Parameters
    ----------
    image : numpy.ndarray
        Shape ``(H, W)`` or ``(H, W, C)``.  Any numeric dtype; values are *not*
        rescaled, so an image passed in on the ``[0, 255]`` scale comes back on
        the ``[0, 255]`` scale.
    sigma : float
        Standard deviation in pixels.  ``sigma <= 0`` disables smoothing and
        returns a float copy of the input (useful for exact synthetic tests).
    truncate : float
        Kernel truncation radius in standard deviations.
    border_mode : str
        One of :data:`BORDER_MODES`.  The default ``"edge"`` (replicate)
        matches the reference implementation's clamped sample indexing.
    dtype : numpy dtype
        Output dtype (default float32; accumulation is always float64).

    Returns
    -------
    numpy.ndarray
        Same shape as ``image``, dtype ``dtype``.

    Shape notes
    -----------
    ``(H, W, 3)`` -> ``(H, W, 3)``.  Channels are filtered independently: the
    kernel is applied along axis 0 (rows) and axis 1 (columns) only.
    """
    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise ValueError(f"image must have shape (H, W) or (H, W, C), got {array.shape}")
    if border_mode not in BORDER_MODES:
        raise ValueError(f"border_mode must be one of {sorted(BORDER_MODES)}, got {border_mode!r}")

    if sigma <= 0:
        logger.debug("[smoothing] sigma=%s <= 0, smoothing skipped", sigma)
        return array.astype(dtype, copy=True)

    kernel = gaussian_kernel_1d(sigma, truncate=truncate)
    as_float64 = array.astype(np.float64, copy=False)
    smoothed = _convolve_1d(as_float64, kernel, axis=0, border_mode=border_mode)
    smoothed = _convolve_1d(smoothed, kernel, axis=1, border_mode=border_mode)
    logger.debug(
        "[smoothing] sigma=%.3f kernel=(%d,) border=%s  %s -> %s",
        sigma,
        kernel.shape[0],
        border_mode,
        array.shape,
        smoothed.shape,
    )
    return smoothed.astype(dtype, copy=False)

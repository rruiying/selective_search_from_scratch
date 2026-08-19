"""Phase 3: the regional **texture** histogram used by Selective Search grouping.

Reference
---------
J. R. R. Uijlings, K. E. A. van de Sande, T. Gevers, A. W. M. Smeulders,
"Selective Search for Object Recognition", IJCV 2013, Section 3.2:

    "s_texture(r_i, r_j) measures texture similarity.  We represent texture using
     fast SIFT-like measurements as SIFT itself works well for material
     recognition [20].  We take Gaussian derivatives in eight orientations using
     sigma = 1 for each colour channel.  For each orientation for each colour
     channel we extract a histogram using a bin size of 10.  This leads to a
     texture histogram T_i = {t_i^1, ..., t_i^n} for each region r_i with
     dimensionality n = 240 when three colour channels are used.  Texture
     histograms are normalised using the L1 norm."

``8 orientations * 10 bins * 3 channels = 240`` confirms that "a bin size of 10"
means ten bins per (channel, orientation) pair.

What this descriptor is NOT
---------------------------
* It is **not** HOG.  There is no single gradient whose *orientation* is binned:
  the eight orientations are eight separate oriented Gaussian-derivative
  **filters**, and what gets binned (into 10 bins) is the *response value* of
  each filter.  So the histogram axis is response magnitude, not angle, and
  "eight orientations" means eight response images per channel -- not eight bins
  of one histogram and not eight independent spatial derivatives.
* It is **not** the SIFT / OpponentSIFT / RGB-SIFT used later for recognition
  (IJCV 2013, Section 4).  Those are Phase 7 descriptors over proposal windows;
  this one is a region-level grouping feature.

ICCV 2011 differs -- documented, not implemented here
-----------------------------------------------------
IMPLEMENTATION NOTE:
    van de Sande et al., ICCV 2011, Section 3.1 defines texture differently:
    "we aggregate the gradient magnitude in 8 directions over a region, just like
     in a single subregion of SIFT with no Gaussian weighting.  As we use colour,
     we follow [26] and do texture measurements in each colour channel separately
     and concatenate the results."
    That is **one accumulated magnitude per direction per channel**, i.e. 8 * 3 =
    24 dimensions, with no 10-bin sub-histogram.  This module implements the
    later IJCV 2013 definition (240-d).  The two must not be conflated: a 24-d
    "8 bins per channel" descriptor is the ICCV 2011 formulation, not the IJCV
    2013 one.

Data flow
---------
    colour-space image     (H, W, C)      float32, [0, 255]
      -> Gaussian derivatives             Ix, Iy : (H, W, C)   sigma = 1
      -> steered oriented responses       (H, W, C, O)         O = 8
      -> per-(channel, orientation) binning of the response values into 10 bins
      -> per-region accumulation          (R, C * O * bins)    = (R, 240)
      -> L1 normalisation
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
    "TEXTURE_ORIENTATIONS",
    "TEXTURE_BINS_PER_ORIENTATION",
    "TEXTURE_SIGMA",
    "texture_histogram_dimension",
    "gaussian_derivative_kernels",
    "oriented_gaussian_derivatives",
    "compute_texture_histograms",
    "attach_texture_histograms",
]

#: Number of oriented Gaussian-derivative filters per channel.
#: Paper-defined: IJCV 2013, Section 3.2 ("eight orientations").
TEXTURE_ORIENTATIONS = 8

#: Bins per (channel, orientation).  Paper-defined: "a histogram using a bin size
#: of 10", cross-checked by the stated total dimensionality 8 * 10 * 3 = 240.
TEXTURE_BINS_PER_ORIENTATION = 10

#: Standard deviation of the Gaussian derivative.  Paper-defined: "using sigma = 1".
TEXTURE_SIGMA = 1.0

#: Angular span of the orientation set, in degrees.
#: PROJECT DECISION (see :func:`oriented_gaussian_derivatives`).
TEXTURE_ORIENTATION_SPAN_DEGREES = 360.0

#: Kernel truncation radius in standard deviations (matches Phase 1's Gaussian).
_TRUNCATE = 4.0


def texture_histogram_dimension(
    num_channels: int,
    orientations: int = TEXTURE_ORIENTATIONS,
    bins: int = TEXTURE_BINS_PER_ORIENTATION,
) -> int:
    """Return ``D_texture = C * orientations * bins`` (240 for 3 channels)."""
    return num_channels * orientations * bins


def gaussian_derivative_kernels(
    sigma: float = TEXTURE_SIGMA, truncate: float = _TRUNCATE
) -> tuple[np.ndarray, np.ndarray]:
    """Build the 1-D smoothing and first-derivative Gaussian kernels.

    Mathematical definition
    -----------------------
    With ``r = ceil(truncate * sigma)`` and ``u in {-r, ..., r}``::

        g(u)  = exp(-u^2 / (2 sigma^2)),  normalised so sum(g) = 1
        d(u)  = (u / sigma^2) * g(u)

    ``d`` is the derivative of the Gaussian up to sign.  The sign is chosen for
    *correlation*: this module applies kernels by correlation (as Phase 1 does),
    and correlating with ``+u/sigma^2 * g(u)`` yields ``+dI/dx``, whereas the
    textbook convolution kernel ``-x/sigma^2 * g(x)`` would be needed to get the
    same sign under convolution.  The normalisation follows from
    ``sum(u^2 g(u)) = sigma^2``, which makes the response to a ramp of slope
    ``a`` equal to ``a`` (checked in the tests).

    Returns
    -------
    smoothing : numpy.ndarray
        Shape ``(2r+1,)``, float64, sums to 1.
    derivative : numpy.ndarray
        Shape ``(2r+1,)``, float64, antisymmetric, sums to 0.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    radius = int(np.ceil(truncate * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    smoothing = np.exp(-0.5 * (offsets / sigma) ** 2)
    smoothing /= smoothing.sum()
    derivative = offsets / (sigma**2) * smoothing
    return smoothing, derivative


def _correlate_1d(array: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Correlate ``array`` with a 1-D ``kernel`` along ``axis``, replicating borders.

    IMPLEMENTATION NOTE:
        This is the same shifted-slice accumulation as
        ``segmentation.gaussian._convolve_1d``.  It is written out again rather
        than importing that private helper because Phase 1 is frozen and because
        this version must handle *antisymmetric* kernels, where correlation and
        convolution differ by a sign.  Border handling is ``edge`` (replication),
        matching the reference implementation's clamped indexing.
    """
    radius = kernel.shape[0] // 2
    if radius == 0:
        return array.astype(np.float64, copy=True)
    pad_width = [(0, 0)] * array.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(array, pad_width, mode="edge")

    length = array.shape[axis]
    result = np.zeros(array.shape, dtype=np.float64)
    selector: list[slice] = [slice(None)] * array.ndim
    for offset, coefficient in enumerate(kernel):
        selector[axis] = slice(offset, offset + length)
        result += coefficient * padded[tuple(selector)]
    return result


def oriented_gaussian_derivatives(
    color_image: np.ndarray,
    *,
    sigma: float = TEXTURE_SIGMA,
    orientations: int = TEXTURE_ORIENTATIONS,
    span_degrees: float = TEXTURE_ORIENTATION_SPAN_DEGREES,
) -> np.ndarray:
    """Compute the oriented Gaussian-derivative responses of every channel.

    Reference
    ---------
    IJCV 2013, Section 3.2: "We take Gaussian derivatives in eight orientations
    using sigma = 1 for each colour channel."  The reference implementation
    performs this with the anisotropic Gaussian filter of Geusebroek et al.
    (``Dependencies/anigaussm``), whose documented signature is
    ``anigauss(in, sigma_v, sigma_u, phi, derivative_order_v, derivative_order_u)``
    with "phi = orientation angle in degrees".

    Mathematical definition
    -----------------------
    ``R_phi = cos(phi) * (dG_sigma/dx * I) + sin(phi) * (dG_sigma/dy * I)``

    IMPLEMENTATION NOTE:
        Two filterings suffice for all eight orientations.  First-order Gaussian
        derivatives are *steerable* (Freeman & Adelson, "The design and use of
        steerable filters", IEEE TPAMI 1991): a Gaussian derivative rotated by
        ``phi`` is exactly ``cos(phi) G_x + sin(phi) G_y``.  Since the paper uses
        a single ``sigma`` -- an isotropic Gaussian -- rotating it is exact, so
        this is not an approximation of the reference's ``anigauss`` calls but an
        algebraically equal (and much cheaper) way to evaluate them.  The tests
        check this against explicitly rotated 2-D kernels.

    IMPLEMENTATION NOTE (project decision):
        The paper says "eight orientations" without giving the angles.  We use
        ``phi_k = k * 360/8 = k * 45`` degrees, the natural reading of an
        ``anigauss`` ``phi`` that is documented in degrees over a full circle.
        Because a first derivative is odd, ``R_{phi+180} = -R_phi``, so the
        second four orientations carry the mirrored responses of the first four;
        binning is done on *signed* responses, so those mirrored histograms are
        not duplicates.  ``span_degrees=180`` is available as an ablation.

    Parameters
    ----------
    color_image : numpy.ndarray
        Shape ``(H, W, C)`` (or ``(H, W)``), float on the ``[0, 255]`` scale.
    sigma : float
        Gaussian standard deviation; paper value 1.0.
    orientations : int
        Number of oriented filters; paper value 8.
    span_degrees : float
        Total angular span the orientations are spread over.

    Returns
    -------
    numpy.ndarray
        Shape ``(H, W, C, orientations)``, dtype float32.  Signed responses.

    Shape notes
    -----------
    ``(H, W, C)`` -> ``(H, W, C, O)``; the intermediate per-pixel derivative
    fields are ``Ix, Iy : (H, W, C)``.

    Complexity
    ----------
    ``O(H W C r)`` for the four separable passes (``r = ceil(4 sigma)``) plus
    ``O(H W C O)`` for the steering, i.e. linear in the pixels.
    """
    if orientations <= 0:
        raise ValueError(f"orientations must be positive, got {orientations}")
    image = np.asarray(color_image, dtype=np.float64)
    if image.ndim == 2:
        image = image[:, :, np.newaxis]
    if image.ndim != 3:
        raise ValueError(f"color_image must be (H, W) or (H, W, C), got {image.shape}")

    smoothing, derivative = gaussian_derivative_kernels(sigma)
    # Axis 0 is y (rows), axis 1 is x (columns); each derivative differentiates
    # along one axis and smooths along the other -- the separable form of the
    # 2-D Gaussian derivative.
    d_dx = _correlate_1d(_correlate_1d(image, smoothing, axis=0), derivative, axis=1)
    d_dy = _correlate_1d(_correlate_1d(image, derivative, axis=0), smoothing, axis=1)

    angles = np.deg2rad(np.arange(orientations) * (span_degrees / orientations))
    responses = (
        d_dx[:, :, :, np.newaxis] * np.cos(angles)
        + d_dy[:, :, :, np.newaxis] * np.sin(angles)
    )
    return responses.astype(np.float32, copy=False)


def compute_texture_histograms(
    color_image: np.ndarray,
    label_map: np.ndarray,
    *,
    sigma: float = TEXTURE_SIGMA,
    orientations: int = TEXTURE_ORIENTATIONS,
    bins: int = TEXTURE_BINS_PER_ORIENTATION,
    span_degrees: float = TEXTURE_ORIENTATION_SPAN_DEGREES,
) -> dict[int, np.ndarray]:
    """Compute one L1-normalised texture histogram per region.

    Reference
    ---------
    Uijlings et al., IJCV 2013, Section 3.2 (quoted in the module docstring).

    Mathematical definition
    -----------------------
    For region ``r``, channel ``c``, orientation ``o`` and bin ``b``::

        n_r[c, o, b] = #{ p in r : bin(R_{c,o}(p)) == b }
        T_r          = flatten(n_r) / sum(n_r)              (L1 norm)

    Every pixel contributes exactly ``C * O`` counts, so ``sum(n_r) = C O |r|``
    and the propagation rule of eq. (2) is exact.

    IMPLEMENTATION NOTE (binning range):
        The paper fixes ten bins per (channel, orientation) but not their edges,
        and the reference code that would settle it is shipped as an obfuscated
        MATLAB P-file (``BlobStructTextureHist.p``).  Here each response image is
        binned over its own ``[min, max]`` across the **whole image**, i.e. ten
        uniform bins after the min-max mapping that the reference's
        ``Dependencies/NormalizeArray.m`` performs (that helper is present in the
        release, though its use inside the P-file cannot be confirmed).  Crucial
        detail: the range is per (channel, orientation) *image*, never per region
        -- region-dependent edges would make different regions' histograms
        incomparable and would break eqs. (2) and (3).  A response image that is
        exactly constant (e.g. a flat image) has no range; all its pixels are put
        in bin 0, which keeps the histogram well defined and NaN-free.

    Parameters
    ----------
    color_image : numpy.ndarray
        Shape ``(H, W, C)`` in the active colour space, ``[0, 255]`` scale.
    label_map : numpy.ndarray
        Shape ``(H, W)``, integer, non-negative.
    sigma, orientations, bins, span_degrees
        See :data:`TEXTURE_SIGMA`, :data:`TEXTURE_ORIENTATIONS`,
        :data:`TEXTURE_BINS_PER_ORIENTATION` and
        :func:`oriented_gaussian_derivatives`.

    Returns
    -------
    dict[int, numpy.ndarray]
        Region id -> ``(C * O * bins,)`` float32 histogram summing to 1; 240
        entries for a 3-channel space with the paper's parameters.  Index layout
        is ``((c * O) + o) * bins + b``.

    Shape notes
    -----------
    ``(H, W, C)`` + ``(H, W)`` -> ``R`` vectors of length ``D_texture``;
    conceptually an ``(R, D_texture)`` matrix, returned as a dict for the same
    reason as the colour histograms.

    Complexity
    ----------
    ``O(H W C (r + O))`` for the responses and ``O(H W C O)`` for the single
    ``bincount`` over all contributions.  Peak memory is dominated by the
    ``(H, W, C, O)`` response array.
    """
    if bins <= 0:
        raise ValueError(f"bins must be positive, got {bins}")
    labels = np.asarray(label_map)
    responses = oriented_gaussian_derivatives(
        color_image, sigma=sigma, orientations=orientations, span_degrees=span_degrees
    )
    height, width, num_channels, num_orientations = responses.shape
    if labels.shape != (height, width):
        raise ValueError(f"label_map {labels.shape} does not match image ({height}, {width})")

    codes, ids = region_code_map(labels)
    num_regions = int(ids.size)
    dimension = texture_histogram_dimension(num_channels, num_orientations, bins)

    # Per (channel, orientation) min-max mapping to [0, 1), then uniform bins.
    flat_responses = responses.reshape(height * width, num_channels * num_orientations)
    minima = flat_responses.min(axis=0)
    maxima = flat_responses.max(axis=0)
    spans = maxima - minima
    constant = spans <= 0.0
    safe_spans = np.where(constant, 1.0, spans)
    scaled = (flat_responses - minima) / safe_spans
    scaled[:, constant] = 0.0  # constant response image -> everything in bin 0

    quantised = np.floor(scaled * bins).astype(np.int64)
    np.clip(quantised, 0, bins - 1, out=quantised)
    plane_offsets = np.arange(num_channels * num_orientations, dtype=np.int64) * bins
    bin_indices = (quantised + plane_offsets).reshape(-1)
    pixel_codes = np.repeat(codes.reshape(-1), num_channels * num_orientations)

    counts = accumulate_region_histograms(pixel_codes, bin_indices, num_regions, dimension)
    histograms = l1_normalize_rows(counts)
    return {int(region_id): histograms[code] for code, region_id in enumerate(ids.tolist())}


def attach_texture_histograms(
    regions: dict[int, Region],
    color_image: np.ndarray,
    label_map: np.ndarray,
    *,
    sigma: float = TEXTURE_SIGMA,
    orientations: int = TEXTURE_ORIENTATIONS,
    bins: int = TEXTURE_BINS_PER_ORIENTATION,
    span_degrees: float = TEXTURE_ORIENTATION_SPAN_DEGREES,
) -> dict[int, Region]:
    """Fill in ``Region.texture_hist`` for every region, in place.

    Mirrors :func:`selective_search.color_hist.attach_color_histograms`: the pure
    computation stays in :func:`compute_texture_histograms`, and this is the one
    place that writes to ``Region``.  Region geometry is never touched.

    Parameters
    ----------
    regions : dict[int, Region]
        Key set must equal the label set of ``label_map``.
    color_image, label_map, sigma, orientations, bins, span_degrees
        As for :func:`compute_texture_histograms`.

    Returns
    -------
    dict[int, Region]
        The same dict, for chaining.
    """
    histograms = compute_texture_histograms(
        color_image,
        label_map,
        sigma=sigma,
        orientations=orientations,
        bins=bins,
        span_degrees=span_degrees,
    )
    if set(histograms) != set(regions):
        raise ValueError(
            "regions and label_map disagree: "
            f"{len(set(regions) - set(histograms))} region ids are absent from the "
            f"label map and {len(set(histograms) - set(regions))} labels have no region"
        )
    for region_id, histogram in histograms.items():
        regions[region_id].texture_hist = histogram
    return regions
